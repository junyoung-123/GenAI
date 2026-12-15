"""Bake the (fine-tuned) Gaussian appearance into a PBR mesh for renderers that relight (Isaac RTX, sensors):
UV atlas (xatlas) on the fitted mesh, then ONE albedo texture optimised so the textured mesh reproduces all Gaussian renders
(gs_render_views.py) at once (nvdiffrast, Charbonnier loss inside the render alpha, small smoothness). Roughness from the
appearance: dark glossy regions (screens, glass; luma < --dark) 0.3, the rest --rough; metallic 0.
Each pixel counts by how squarely its view sees the surface (--grazing): a face seen edge-on is squeezed into a few pixels
that mix in what lies next to it (the support's contact shadow, the table) and would smear dark blotches onto it; the views
that see it squarely give its colour.
Photos differ by exposure / white balance (phone auto-exposure) and by reflections: each view gets its own colour gain, fitted
with the texture (mean gain 1), and after a first pass the loss turns robust (Geman-McClure on the residual), so a texel takes the
colour most views agree on, not the mean with the views that saw a reflection or a shadow on it (blotches on plain surfaces).
Usage: gs_bake_pbr.py <mesh.glb> <gs views dir> <out.glb> [--tex 2048] [--iters 3000] [--batch 8]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import argparse, numpy as np, torch, cv2, trimesh, xatlas, glob
import nvdiffrast.torch as dr
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('views'); ap.add_argument('out'); ap.add_argument('--tex', type=int, default=2048)
ap.add_argument('--iters', type=int, default=3000); ap.add_argument('--batch', type=int, default=8); ap.add_argument('--denoise', type=float, default=0.1, help='edge-preserving smoothing of the texture: colour difference (0-1) still smoothed'); ap.add_argument('--seen-min', type=float, default=0.05, help='texels with less view weight than this were not seen'); ap.add_argument('--dark', type=float, default=0.18); ap.add_argument('--rough', type=float, default=0.75); ap.add_argument('--sure', type=float, default=0.5, help='view weight (fraction of the median texel) from which a texel keeps its own fitted colour'); ap.add_argument('--sure-iters', type=int, default=40); ap.add_argument('--grazing', type=float, default=0.25, help='cos(angle between surface normal and view) below which a pixel does not count; full weight from 0.75'); ap.add_argument('--robust', type=float, default=0.08, help='residual scale (0-1 colour) of the robust loss after the first third of the iterations (0 = Charbonnier throughout)'); ap.add_argument('--gs-weak', type=int, default=0, help='1: use --gs for weakly seen texels (tested on the laptop: no better than the fade, brown specks on thin rims; off)'); ap.add_argument('--gs', default=None, help='(only with --gs-weak 1) Gaussians of the object (gs_clean.ply, same frame): surfaces the photos saw weakly (rims, grazing) take the colour of the Gaussians on them (trained on every frame, close-ups too) instead of a colour spread from around them; never seen surfaces are filled from their seen border either way'); ap.add_argument('--gain', type=int, default=1, help='per-view colour gain (exposure / white balance)'); a = ap.parse_args(); dev = 'cuda'
m = trimesh.load(a.mesh, force='mesh', process=True)
def unfold(m, iters=10):                                                            # triangles folded over by the fit (their normal against their neighbours') are drawn
    V_ = m.vertices.copy(); nb = m.vertex_neighbors; done = 0                       # from the back and culled: holes in a viewer. Their corners are moved to
    for _ in range(iters):                                                          # their neighbours' mean until none is left
        mm = trimesh.Trimesh(V_, m.faces, process=False); fn = mm.face_normals; adj = mm.face_adjacency
        avg = np.zeros_like(fn); np.add.at(avg, adj[:, 0], fn[adj[:, 1]]); np.add.at(avg, adj[:, 1], fn[adj[:, 0]])
        bad = np.nonzero((fn * avg).sum(1) < 0)[0]
        if not len(bad): break
        vs = np.unique(m.faces[bad]); done = max(done, len(bad))
        for _r in range(3): V_[vs] = np.array([V_[nb[v]].mean(0) if len(nb[v]) else V_[v] for v in vs])
    m.vertices = V_; return done
nf = unfold(m); trimesh.repair.fill_holes(m); print(f'[bake] {nf} folded triangles unfolded, small holes filled', flush=True)
vmap, Fi, UV = xatlas.parametrize(m.vertices.astype(np.float32), m.faces.astype(np.uint32))
V = torch.tensor(m.vertices[vmap], device=dev, dtype=torch.float32); NV = torch.tensor(m.vertex_normals[vmap], device=dev, dtype=torch.float32); F = torch.tensor(Fi.astype(np.int32), device=dev); UVt = torch.tensor(UV, device=dev, dtype=torch.float32)
C = np.load(f'{a.views}/cams.npz'); W, H = int(C['W']), int(C['H']); imgs = sorted(glob.glob(f'{a.views}/[0-9]*.png'))
I = torch.tensor(np.stack([cv2.cvtColor(cv2.imread(p, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA) for p in imgs]), device=dev).float() / 255
glctx = dr.RasterizeCudaContext(); VM = torch.tensor(C['viewmat'], device=dev, dtype=torch.float32); K = torch.tensor(C['K'], device=dev, dtype=torch.float32)
def rast(idx):
    q = torch.einsum('vij,nj->vni', VM[idx, :3, :3], V) + VM[idx, None, :3, 3]; z = q[..., 2:3]
    x = (q[..., :1] * K[idx, None, 0, 0:1] / z + K[idx, None, 0, 2:3]) / W * 2 - 1; y = (q[..., 1:2] * K[idx, None, 1, 1:2] / z + K[idx, None, 1, 2:3]) / H * 2 - 1
    clip = torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1).contiguous(); r, _ = dr.rasterize(glctx, clip, F, (H, W)); uv, _ = dr.interpolate(UVt[None], r, F)
    nrm, _ = dr.interpolate(NV[None].expand(len(idx), -1, -1).contiguous(), r, F); pos, _ = dr.interpolate(V[None].expand(len(idx), -1, -1).contiguous(), r, F)
    cc = -torch.einsum('bji,bj->bi', VM[idx, :3, :3], VM[idx, :3, 3])                 # camera centres
    vd = cc[:, None, None] - pos; cs = (torch.nn.functional.normalize(nrm, dim=-1) * torch.nn.functional.normalize(vd, dim=-1)).sum(-1, keepdim=True).abs()   # the visible surface faces the camera (abs: normal orientation does not matter)
    wa = ((cs - a.grazing) / (0.75 - a.grazing)).clamp(0, 1) ** 2; return r, uv, wa
tex = torch.full((1, a.tex, a.tex, 3), 0.7, device=dev, requires_grad=True); opt = torch.optim.Adam([tex], lr=0.02)
lg = torch.zeros(len(imgs), 3, device=dev, requires_grad=True); gopt = torch.optim.Adam([lg], lr=0.005)   # per-view log colour gain
for it in range(a.iters):
    for g_ in opt.param_groups: g_['lr'] = 0.02 * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * it / a.iters)))   # step size shrinks to 2 %: texels seen rarely do not keep jittering (grain)
    idx = torch.randint(0, len(imgs), (a.batch,), device=dev); r, uv, wa = rast(idx); cov = (r[..., 3:] > 0).float() * wa
    pred = dr.texture(tex.expand(len(idx), -1, -1, -1).contiguous(), uv.contiguous(), filter_mode='linear'); tgt = I[idx]; w_ = cov * (tgt[..., 3:] > 0.9).float()
    if a.gain and it > a.iters // 10: pred = pred * torch.exp(lg[idx])[:, None, None]      # gains once the texture roughly holds the colours
    r2 = ((pred - tgt[..., :3]) ** 2).sum(-1, keepdim=True)
    rho = r2 / (r2 + a.robust ** 2) if (a.robust > 0 and it >= a.iters // 3) else torch.sqrt(r2 + 1e-4)   # robust: views that disagree (reflection, shadow) stop pulling
    loss = (rho * w_).sum() / (w_.sum() + 1) + 0.02 * ((tex[:, 1:] - tex[:, :-1]) ** 2).mean() + 0.02 * ((tex[:, :, 1:] - tex[:, :, :-1]) ** 2).mean()
    opt.zero_grad(); gopt.zero_grad(); loss.backward(); opt.step(); gopt.step()
    with torch.no_grad(): tex.clamp_(0, 1); lg -= lg.mean(0, keepdim=True); lg.clamp_(-0.7, 0.7)
    if it % 500 == 0: print(f'[bake] it {it} loss {loss.item():.4f}', flush=True)
T_ = tex[0].detach().cpu().numpy()
if a.gain: g_ = torch.exp(lg).detach().cpu().numpy(); print(f'[bake] per-view colour gain: median {np.median(g_):.2f}, 5-95% {np.percentile(g_, 5):.2f}-{np.percentile(g_, 95):.2f}', flush=True)
# surfaces no view saw (inside a fist, under a part) keep the starting grey: they take the colour of the seen surface around
# them instead, spread over the mesh (not over the UV atlas, whose islands are cut apart): seen weight per texel from all
# views, vertex colours where seen, the rest filled by neighbour averaging along the mesh edges, painted back into the texture
with torch.no_grad():
    seen = torch.zeros(a.tex * a.tex, device=dev)
    for i0 in range(0, len(imgs), a.batch):
        idx = torch.arange(i0, min(i0 + a.batch, len(imgs)), device=dev); r, uv, wa = rast(idx); ok = (r[..., 3] > 0) & (I[idx][..., 3] > 0.9)
        t_ = (uv[ok].clamp(0, 1 - 1e-6) * a.tex).long(); seen.index_add_(0, t_[:, 1] * a.tex + t_[:, 0], wa[ok][:, 0])
    seen = cv2.dilate(seen.view(a.tex, a.tex).cpu().numpy(), np.ones((3, 3), np.uint8))
tv = np.clip((UV * a.tex).astype(int), 0, a.tex - 1); vs = seen[tv[:, 1], tv[:, 0]] > a.seen_min; vc = T_[tv[:, 1], tv[:, 0]]
nv0 = len(m.vertices); col = np.zeros((nv0, 3)); cnt = np.zeros(nv0); np.add.at(col, vmap[vs], vc[vs]); np.add.at(cnt, vmap[vs], 1)
known = cnt > 0; col[known] /= cnt[known][:, None]; E0 = trimesh.Trimesh(m.vertices, vmap[Fi], process=False).edges_unique
from scipy.sparse import coo_matrix
A = coo_matrix((np.ones(2 * len(E0)), (np.r_[E0[:, 0], E0[:, 1]], np.r_[E0[:, 1], E0[:, 0]])), shape=(nv0, nv0)).tocsr(); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
if known.any():                                                                     # unseen vertices: harmonic fill (each = mean of its neighbours) solved exactly, so the
    from scipy.sparse import identity                                                  # seen colour at the border reaches across (a few hundred averaging passes left the
    from scipy.sparse.linalg import splu                                               # middle of a large unseen face, e.g. the underside, at the object's mean colour: grey blotches)
    u = np.where(~known)[0]; Lu = (coo_matrix((deg, (np.arange(nv0), np.arange(nv0))), shape=(nv0, nv0)).tocsr() - A)[u][:, u] + 1e-6 * identity(len(u))
    rhs = A[u][:, known] @ col[known] + 1e-6 * col[known].mean(0)                       # (pieces with no seen vertex at all fall to the mean colour)
    if len(u): col[u] = splu(Lu.tocsc()).solve(rhs)
print(f'[bake] {(~known).mean():.0%} of the surface never seen: filled from the seen colour around it', flush=True)
with torch.no_grad():
    uvc = torch.tensor(np.c_[UV * 2 - 1, np.zeros(len(UV)), np.ones(len(UV))], device=dev, dtype=torch.float32)[None]
    ru, _ = dr.rasterize(glctx, uvc.contiguous(), F, (a.tex, a.tex)); cf, _ = dr.interpolate(torch.tensor(col[vmap], device=dev, dtype=torch.float32)[None], ru, F)
    cf = cf[0].cpu().numpy(); inside = ru[0, ..., 3].cpu().numpy() > 0
unseen = inside & (seen <= a.seen_min)
gcol = None
if a.gs and a.gs_weak:                                                                              # colour of the Gaussians at each texel's surface point (opacity / distance weighted)
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    gv = PlyData.read(a.gs)['vertex'].data; Gp = np.c_[gv['x'], gv['y'], gv['z']].astype(float); gop = 1 / (1 + np.exp(-gv['opacity'].astype(float))); kk = gop > 0.1
    Gc = np.clip(0.5 + 0.28209479 * np.c_[gv['f_dc_0'], gv['f_dc_1'], gv['f_dc_2']].astype(float), 0, 1)[kk]; Gp, gop = Gp[kk], gop[kk]
    with torch.no_grad(): pt, _ = dr.interpolate(V[None], ru, F); pt = pt[0].cpu().numpy()
    gcol = np.zeros_like(T_); dd, nn = cKDTree(Gp).query(pt[inside], k=8, workers=-1); w_ = gop[nn] / (dd + 5e-4) ** 2
    gcol[inside] = (Gc[nn] * w_[..., None]).sum(1) / w_.sum(1, keepdims=True)
    far = np.zeros(inside.shape, bool); far[inside] = dd[:, 0] > 0.004                      # no Gaussian within 4 mm (never seen by any frame): spread colour as before
    print(f'[bake] Gaussian colours for weakly seen texels: {len(Gp)} Gaussians, median distance {np.median(dd[:, 0]) * 1000:.2f} mm, {far[inside].mean():.0%} of texels farther than 4 mm', flush=True)
T_[unseen] = cf[unseen]                                                               # never seen by a photo: the Gaussians there were never seen either (noise, background)
# surfaces seen only by a few views or at grazing angles (rims, thin edges, corners) are fitted to a handful of pixels that mix in
# the table, the background or the far side: black and white blotches. Below --sure (fraction of the typical view weight) the texel
# fades to the colour of the surface around it that was seen surely, averaged along the mesh (squarely seen texture untouched)
ref = np.median(seen[inside & (seen > a.seen_min)]); conf = np.clip(seen / (a.sure * ref), 0, 1)[..., None]
wv = np.zeros(nv0); np.maximum.at(wv, vmap, np.clip(seen[tv[:, 1], tv[:, 0]] / (a.sure * ref), 0, 1)); wv = wv ** 2 + 1e-4   # the surroundings count by how surely they were seen
cs_, ws_ = col * wv[:, None], wv.copy()
for _ in range(a.sure_iters): cs_ = 0.5 * cs_ + 0.5 * (A @ cs_ / deg[:, None]); ws_ = 0.5 * ws_ + 0.5 * (A @ ws_ / deg)
cs_ = cs_ / ws_[:, None]
with torch.no_grad(): cfs, _ = dr.interpolate(torch.tensor(cs_[vmap], device=dev, dtype=torch.float32)[None], ru, F); cfs = cfs[0].cpu().numpy()
fill = cfs if gcol is None else np.where(far[..., None], cfs, gcol)
T_ = np.where(inside[..., None] & ~unseen[..., None], conf * T_ + (1 - conf) * fill, T_)
print(f'[bake] {((conf[..., 0] < 1) & inside).mean():.0%} of the texture seen weakly (rims, grazing): faded to ' + ('the Gaussian colour there' if gcol is not None else 'the surely seen colour around it'), flush=True)
luma = T_ @ [0.299, 0.587, 0.114]
rough = np.where(cv2.GaussianBlur(luma, (0, 0), 3) < a.dark, 0.3, a.rough); mr = np.dstack([np.zeros_like(rough), rough, np.zeros_like(rough)])   # glTF: G = roughness, B = metallic
# dilate texels into the gutter so mip-mapping does not pull in the background
cov = inside.copy(); T2 = T_.copy()                                                # texels the triangles cover (as rasterised, the same texels the unseen / weak
                                                                                   # fill painted); the rest (gutter, island border texels the fill missed) takes its
                                                                                   # neighbours' colour: no untouched fitted grey or specks along island edges
for _ in range(16):
    acc = cv2.blur(T2 * cov[..., None], (3, 3)); w_ = cv2.blur(cov.astype(np.float32), (3, 3)); grow = (~cov) & (w_ > 0)
    T2[grow] = acc[grow] / w_[grow][:, None]; cov = cov | grow
T2 = cv2.bilateralFilter(cv2.medianBlur(T2.astype(np.float32), 5), 9, a.denoise, 3)   # grain: the texture is finer than the photos, so each texel is fitted to
                                                                                   # a few noisy pixels (salt-and-pepper): a median removes the specks, an edge-preserving
                                                                                   # filter smooths flat areas; edges (legends, borders) stay. After the gutter fill: no grey seams
filled = (np.clip(T2, 0, 1) * 255).astype(np.uint8)
mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(np.flipud(filled)), metallicRoughnessTexture=Image.fromarray(np.flipud((mr * 255).astype(np.uint8))), metallicFactor=1.0, roughnessFactor=1.0)
out = trimesh.Trimesh(m.vertices[vmap], Fi, visual=trimesh.visual.TextureVisuals(uv=UV, material=mat), process=False); out.export(a.out)
print(f'[bake] {len(Fi)} faces, texture {a.tex}^2, glossy-dark texels {(rough < 0.5).mean() * 100:.1f}% -> {a.out}')
