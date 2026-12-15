"""Place a generated (canonical, y-up) mesh into the metric AR frame from the object masks alone, for any object:
  1. visual hull of the masks (voxels kept if inside the mask in >= --keep of the views that see them)
  2. hull -> centre, floor height, horizontal principal axes and extents (AR world: y up)
  3. mesh: per-axis scale to the hull extents, or its own proportions (thin parts can be missing from the hull), yaw searched
     every 15 deg (both axis pairings), best silhouette IoU
  4. similarity + per-axis scale refinement on the silhouettes
Writes <out>/mesh_ar.glb (AR metres), place.json {M (3x3: canonical -> AR incl. scale), b, iou}, hull.ply, overlay.jpg
Usage: place_init.py <ingest dir> <cams.npz> <masks dir> <canonical mesh.glb> <out_dir> [--side 1.2] [--res 96]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, json, argparse, numpy as np, cv2, torch, trimesh
import nvdiffrast.torch as dr
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('cams'); ap.add_argument('masks'); ap.add_argument('mesh'); ap.add_argument('out')
ap.add_argument('--side', type=float, default=1.2, help='edge of the search cube around the object centre (m)'); ap.add_argument('--res', type=int, default=96)
ap.add_argument('--max-out', type=int, default=1, help='a voxel is carved when it falls outside the mask in more than this many views'); ap.add_argument('--faces', type=int, default=60000); ap.add_argument('--iters', type=int, default=400); ap.add_argument('--w-pose', type=float, default=5.0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = 'cuda'
log = lambda *s: print('[place]', *s, flush=True)
info = json.load(open(f'{a.cap}/capture.json')); v2f = info['video_frame_to_full']; W0, H0 = info['image_size']; sel = json.load(open(f'{a.cap}/frame_select.json'))
C = np.load(a.cams); fidx = list(C['full_idx']); K, VM = C['K'], C['viewmat']
near = {v2f[k] for k in sel['near']}
def whole(f):                                                                   # object fully inside the frame
    if not os.path.exists(f'{a.masks}/{f:06d}.png'): return False
    m_ = cv2.imread(f'{a.masks}/{f:06d}.png', 0) > 127; return m_.mean() > 0.005 and not (m_[:4].any() or m_[-4:].any() or m_[:, :4].any() or m_[:, -4:].any())
views = [f for f in fidx if whole(f)]
Hh, Ww = 270, 480; s_ = Hh / H0
MK = np.stack([cv2.resize(cv2.imread(f'{a.masks}/{f:06d}.png', 0), (Ww, Hh), interpolation=cv2.INTER_AREA) > 127 for f in views])
J = [fidx.index(f) for f in views]; Ks = K[J] * np.array([[s_], [s_], [1]]); Rs, ts = VM[J][:, :3, :3], VM[J][:, :3, 3]
def hull(c, side, n):
    g = (np.arange(n) + 0.5) / n - 0.5; X = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3) * side + c
    inside = np.zeros(len(X)); seen = np.zeros(len(X))
    for v in range(len(J)):
        P = X @ Rs[v].T + ts[v]; z = P[:, 2]; u = (P[:, 0] / z * Ks[v][0, 0] + Ks[v][0, 2]).astype(int); w = (P[:, 1] / z * Ks[v][1, 1] + Ks[v][1, 2]).astype(int)
        ok = (z > 0.05) & (u >= 0) & (u < Ww) & (w >= 0) & (w < Hh); seen += ok; inside[ok] += MK[v][w[ok], u[ok]]
    return X[(seen >= 0.6 * len(J)) & (seen - inside <= a.max_out)], side / n
c0 = np.array(sel['centre']); Xh, vox = hull(c0, a.side, a.res)
lo, hi = np.percentile(Xh, 1, 0), np.percentile(Xh, 99, 0); c1 = (lo + hi) / 2; Xh, vox = hull(c1, float((hi - lo).max()) * 1.3, a.res)  # second pass, tight box
trimesh.PointCloud(Xh).export(f'{a.out}/hull.ply'); up = np.array([0, 1., 0])
y0, y1 = np.percentile(Xh[:, 1], 1), np.percentile(Xh[:, 1], 99); Q = Xh[:, [0, 2]] - Xh[:, [0, 2]].mean(0); _, _, vt = np.linalg.svd(Q, full_matrices=False)
e1 = np.array([vt[0, 0], 0, vt[0, 1]]); e2 = np.cross(e1, up); ext = lambda X_, e: np.percentile(X_ @ e, 99) - np.percentile(X_ @ e, 1)
hx, hz, hy = ext(Xh, e1), ext(Xh, e2), y1 - y0; hc = np.array([(Xh @ e1).mean(), 0, (Xh @ e2).mean()])
log(f'visual hull: {len(Xh)} voxels ({vox * 1000:.1f} mm), extents {hx * 1000:.0f} x {hz * 1000:.0f} x {hy * 1000:.0f} mm (h)')
m = trimesh.load(a.mesh, force='mesh')
if len(m.faces) > a.faces:                                                      # generated meshes can have millions of faces
    import open3d as o3d; om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces)).simplify_quadric_decimation(a.faces)
    m = trimesh.Trimesh(np.asarray(om.vertices), np.asarray(om.triangles), process=True); m.export(f'{a.out}/shape_dec.glb'); log(f'decimated to {len(m.faces)} faces')
V = np.asarray(m.vertices, np.float64); F = torch.tensor(np.asarray(m.faces).astype(np.int32), device=dev)
glctx = dr.RasterizeCudaContext(); T = lambda x: torch.tensor(np.asarray(x), device=dev, dtype=torch.float32)
Mt = T(MK.astype(np.float32)); Rt, tt, Kt = T(Rs), T(ts), T(Ks)
def render(Vw):
    q = torch.einsum('vij,nj->vni', Rt, Vw) + tt[:, None]; z = q[..., 2:3]
    x = (q[..., :1] * Kt[:, None, 0, 0:1] / z + Kt[:, None, 0, 2:3]) / Ww * 2 - 1; y = (q[..., 1:2] * Kt[:, None, 1, 1:2] / z + Kt[:, None, 1, 2:3]) / Hh * 2 - 1
    clip = torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1).contiguous(); r, _ = dr.rasterize(glctx, clip, F, (Hh, Ww))
    return dr.antialias((r[..., 3:] > 0).float(), r, clip, F)[..., 0]
iou = lambda S: float((((S > 0.5) & (Mt > 0.5)).sum((1, 2)) / ((S > 0.5) | (Mt > 0.5)).sum((1, 2)).clamp(min=1)).mean())
Vc = V - (V.min(0) + V.max(0)) / 2; mx, my, mz = np.ptp(Vc, 0)
best = None
# thin parts (tripod legs, cables) are carved out of the hull by small camera errors: scaling the shape per axis to the hull
# can squash it (a tripod to the height of its camera body). So the shape is also tried with its own proportions, one scale
# from the hull's widest horizontal extent (x 0.85 / 1 / 1.15 / 1.3: thin ends are carved too), standing on, centred in or hanging from the hull; the
# silhouettes of all views decide
s_h = max(hx, hz) / max(mx, mz); inits = [(None, 'hull')] + [(s_h * f, at) for f in (0.85, 1.0, 1.15, 1.3) for at in ('mid', 'top', 'bottom')]
for swap in (0, 1):
    sx, sz = ((hx / mx, hz / mz) if not swap else (hz / mx, hx / mz))
    for s_u, at in inits:
        if s_u is not None and swap: continue                                     # with one scale, the swap is only a 90 deg yaw
        S3 = np.diag([sx, hy / my, sz]) if s_u is None else np.eye(3) * s_u; hh = S3[1, 1] * my / 2
        yc = {'hull': (y0 + y1) / 2, 'mid': (y0 + y1) / 2, 'top': y1 - hh, 'bottom': y0 + hh}[at]
        for yaw in range(0, 360, 15):
            th = np.radians(yaw); Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
            Bw = np.stack([e1, up, e2], 1)                                        # canonical (x, y, z) -> hull axes
            Mm = Bw @ Ry @ S3 if not swap else Bw @ Ry @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]) @ S3
            b = hc[0] * e1 + hc[2] * e2 + up * yc
            with torch.no_grad(): sc = iou(render(T(Vc @ Mm.T + b)))
            if best is None or sc > best[0]: best = (sc, Mm, b, yaw, swap, at if s_u is None else f'{at}, own proportions x{s_u / s_h:.2f}')
log(f'yaw search: IoU {best[0]:.3f} at {best[3]} deg (swap {best[4]}, {best[5]})')
Mm, b = T(best[1]), T(best[2]); Vt = T(Vc)
lr_ = torch.zeros(3, device=dev, requires_grad=True); rv = torch.zeros(3, device=dev, requires_grad=True); tr = torch.zeros(3, device=dev, requires_grad=True)
def rotm(v):
    th = v.norm() + 1e-12; k = v / th; z = torch.zeros((), device=dev)
    Kx = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])]); return torch.eye(3, device=dev) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx
place = lambda: (Vt * torch.exp(lr_)) @ Mm.T @ rotm(rv).T + b + tr
opt = torch.optim.Adam([lr_, rv, tr], lr=3e-3)
for k in range(a.iters):
    S = render(place()); loss = ((S - Mt) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): S = render(place()); pv = (((S > 0.5) & (Mt > 0.5)).sum((1, 2)) / ((S > 0.5) | (Mt > 0.5)).sum((1, 2)).clamp(min=1)).cpu().numpy()
i_rigid = float(pv.mean())
# broken cameras (e.g. a tracking jump): their silhouette disagrees far more than every other view's after the rigid fit
med = np.median(pv); mad = np.median(np.abs(pv - med)); bad = pv < med - max(0.25, 6 * mad); keep = torch.tensor(~bad, device=dev)
log(f'rigid IoU {i_rigid:.3f}; broken cameras: {[int(views[i]) for i in np.nonzero(bad)[0]]}')
# camera drift: one small rigid correction per frame (about the object centre), penalised, fitted with the placement
nv = len(views); pr = torch.zeros(nv, 3, device=dev, requires_grad=True); pt = torch.zeros(nv, 3, device=dev, requires_grad=True)
def rotb(v):
    th = v.norm(dim=-1, keepdim=True) + 1e-12; k = v / th; z = torch.zeros_like(k[..., 0])
    K_ = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1), torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
    return torch.eye(3, device=dev) + torch.sin(th)[..., None] * K_ + (1 - torch.cos(th))[..., None] * K_ @ K_
def render_c(Vw):
    c = Vw.mean(0); Vb = torch.einsum('bij,vj->bvi', rotb(pr), Vw - c) + c + pt[:, None]
    q = torch.einsum('bij,bvj->bvi', Rt, Vb) + tt[:, None]; z = q[..., 2:3]
    x = (q[..., :1] * Kt[:, None, 0, 0:1] / z + Kt[:, None, 0, 2:3]) / Ww * 2 - 1; y = (q[..., 1:2] * Kt[:, None, 1, 1:2] / z + Kt[:, None, 1, 2:3]) / Hh * 2 - 1
    clip = torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1).contiguous(); r, _ = dr.rasterize(glctx, clip, F, (Hh, Ww))
    return dr.antialias((r[..., 3:] > 0).float(), r, clip, F)[..., 0]
opt = torch.optim.Adam([{'params': [lr_, rv, tr], 'lr': 1e-3}, {'params': [pr, pt], 'lr': 5e-4}])
for k in range(a.iters * 2):
    S = render_c(place()); loss = ((S - Mt) ** 2)[keep].mean() + a.w_pose * ((pt ** 2).sum(1).mean() + 0.1 * (pr ** 2).sum(1).mean()); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    Vf = place(); S = render_c(Vf); pv2 = (((S > 0.5) & (Mt > 0.5)).sum((1, 2)) / ((S > 0.5) | (Mt > 0.5)).sum((1, 2)).clamp(min=1)).cpu().numpy()
i1 = float(pv2[~bad].mean()); shift = pt.detach().norm(dim=1).cpu().numpy() * 1000
Mfin = (rotm(rv) @ Mm @ torch.diag(torch.exp(lr_))).detach().cpu().numpy(); assert np.linalg.det(Mfin) > 0, 'placement would mirror the mesh'; bfin = (b + tr).detach().cpu().numpy()
bfin = bfin - Mfin @ ((V.min(0) + V.max(0)) / 2)                                # so that x_AR = Mfin @ x_canonical + bfin
out = trimesh.Trimesh(V @ Mfin.T + bfin, m.faces, process=False); out.export(f'{a.out}/mesh_ar.glb')
json.dump(dict(M=Mfin.tolist(), b=bfin.tolist(), iou_search=best[0], iou=i1, iou_rigid=i_rigid, per_view=dict(frames=[int(f) for f in views], iou_rigid=[round(float(x), 4) for x in pv]), bad_camera_frames=[int(views[i]) for i in np.nonzero(bad)[0]],
               camera_shift_mm=dict(p50=round(float(np.median(shift)), 1), max=round(float(shift.max()), 1)), hull_mm=[hx * 1000, hz * 1000, hy * 1000]), open(f'{a.out}/place.json', 'w'), indent=1)
log(f'IoU rigid {i_rigid:.3f} -> with camera correction, broken cameras left out {i1:.3f} (shift p50 {np.median(shift):.1f} mm) -> {a.out}/mesh_ar.glb')
S = S.cpu().numpy(); views_ok = [i for i in range(nv) if not bad[i]]
tiles = []
for v in [views_ok[i] for i in np.linspace(0, len(views_ok) - 1, 6).astype(int)]:
    img = cv2.resize(cv2.imread(f'{a.cap}/frames_full/{views[v]:06d}.jpg'), (Ww, Hh))
    for msk, col in ((MK[v], (0, 255, 0)), (S[v] > 0.5, (0, 0, 255))):
        cn, _ = cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cn, -1, col, 2)
    tiles.append(img)
cv2.imwrite(f'{a.out}/overlay.jpg', np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
