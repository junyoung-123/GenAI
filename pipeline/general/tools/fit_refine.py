"""Fine silhouette fit after fit_object.py, for any object: the shape model there (plates + hinge, or scale + lattice) leaves
~1-2 % of the outline unexplained, and every frame keeps a few px of camera error. Uses the frames that show the WHOLE
object and, with --near N, up to N close-up frames (object cut by the image border): there a mm of shape is several px, so
small details the generator invented (a bump, a lip) are corrected by observation, for any object. Close-up frames are first
registered alone (shape fixed); those that still disagree (IoU < --near-min) are not used. In the cut-off frames the render is
clipped by the same image border, so the partial mask is compared like a whole one.
  - every vertex may move along its normal (smooth: graph-Laplacian penalty, small: L2 penalty)
  - every frame gets its own small object-pose correction (rotation + translation, penalised)
coarse (960x540) then full resolution. Mesh topology is kept (vertex order unchanged), so per-vertex data stays valid.
Outputs into <out>: mesh_fit.glb, cameras_corrected.npz (corrected for the used frames, unchanged for the others), fit.json
(IoU before / after, per-frame), overlay.jpg
Usage: fit_refine.py <ingest dir> <cameras_corrected.npz> <masks dir> <mesh_fit.glb> <out_dir> [--iters 1500] [--max-mm 3]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, json, argparse, numpy as np, cv2, torch, trimesh
import nvdiffrast.torch as dr
from scipy.sparse import coo_matrix
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('cap', 'cams', 'masks', 'mesh', 'out')]
ap.add_argument('--iters', type=int, default=1500); ap.add_argument('--w-lap', type=float, default=300.0); ap.add_argument('--w-pose', type=float, default=50.0); ap.add_argument('--lr-shape', type=float, default=5e-4); ap.add_argument('--w-l2', type=float, default=10.0); ap.add_argument('--depth', default='', help='depth_da3.py dir: also match the relative depth inside the silhouette (concave parts)'); ap.add_argument('--w-depth', type=float, default=0.3); ap.add_argument('--depth-min-corr', type=float, default=0.9); ap.add_argument('--rbf-mm', type=float, default=6.0, help='deformation is smooth at this scale (control points + Gaussian weights); 0 = per vertex')
ap.add_argument('--w-smooth', type=float, default=3e5, help='control points move like their neighbours where no outline ever falls (no dents in e.g. the middle of a flat lid)')
ap.add_argument('--w-smooth-rim', type=float, default=1e3, help='the same, weaker, for control points on the outline in some views (there the photos decide, e.g. a bump the generator invented)')
ap.add_argument('--w-free', type=float, default=0.0, help='(off by default since the frames are registered first, --tight: the silhouette term alone fits tighter, and this term bent thin parts, e.g. tripod legs, and roughened the hand) free space: a surface point seen OUTSIDE the object mask in a whole-object view is outside the object (visual hull), pulled in whatever the smoothness says'); ap.add_argument('--free-px', type=float, default=3.0, help='mask tolerance (full-res px); a vertex counts as outside at twice this'); ap.add_argument('--free-views', type=int, default=3, help='a vertex is pulled in only if this many trusted frames see it outside their masks'); ap.add_argument('--free-iou', type=float, default=0.9, help='frames trusted for free space: IoU at the start')
ap.add_argument('--polish-iou', type=float, default=0.95, help='after the fit, frames below this get their camera re-registered with more freedom (shape fixed); still below -> left out, short final fit')
ap.add_argument('--near', type=int, default=0, help='close-up frames to add (0 = whole-object frames only)'); ap.add_argument('--near-min', type=float, default=0.85)
ap.add_argument('--exclude', default='', help='frames to leave out (e.g. dropped broken cameras), comma separated')
ap.add_argument('--recover', type=float, default=0.03, help='excluded whole-object frames are first registered alone against the input shape (pose only, coarse to fine); '
                'those that then match as well as the kept frames (IoU >= their median - this) come back. A camera that drifted by a few cm in one part of the '
                'orbit is not broken, and those views are often the only ones that see a part against the background (0 = off)')
ap.add_argument('--tight', type=int, default=1, help='every whole-object frame is first registered alone against the input shape (pose only), the '
                'free-space witnesses are judged with those cameras, the fit keeps each frame near its REGISTERED pose (not the original one), and all frames are '
                're-registered once more at the end: a frame a few px off no longer pulls the shape or hides free space (0 = old behaviour)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = 'cuda'; T = lambda x: torch.tensor(np.asarray(x), device=dev, dtype=torch.float32); log = lambda *s: print('[refine]', *s, flush=True)
C = np.load(a.cams); fidx = [int(f) for f in C['full_idx']]; Kall, Vall = C['K'], C['viewmat'].copy(); excl = {int(x) for x in a.exclude.split(',') if x}
def whole_mask(f):
    p_ = f'{a.masks}/{f:06d}.png'
    if not os.path.exists(p_): return None
    m_ = cv2.imread(p_, 0) > 127
    return None if m_.mean() < 0.005 or m_[:4].any() or m_[-4:].any() or m_[:, :4].any() or m_[:, -4:].any() else m_
if a.recover > 0 and excl:
    m0 = trimesh.load(a.mesh, force='mesh', process=False); Vr = T(m0.vertices); Fr = torch.tensor(np.asarray(m0.faces).astype(np.int32), device=dev); gl = dr.RasterizeCudaContext(); cR = Vr.mean(0)
    def rodr(v):
        th = v.norm() + 1e-12; k = v / th; z = torch.zeros((), device=dev)
        K_ = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])]); return torch.eye(3, device=dev) + torch.sin(th) * K_ + (1 - torch.cos(th)) * K_ @ K_
    def sil(R, t, K_, H_, W_, sc):
        q = (Vr - cR) @ R.T + t; z = q[:, 2:3]; x = (q[:, :1] * K_[0, 0] * sc / z + K_[0, 2] * sc) / W_ * 2 - 1; y = (q[:, 1:2] * K_[1, 1] * sc / z + K_[1, 2] * sc) / H_ * 2 - 1
        clip = torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1)[None].contiguous(); r_, _ = dr.rasterize(gl, clip, Fr, (H_, W_)); return dr.antialias((r_[..., 3:] > 0).float(), r_, clip, Fr)[0, ..., 0]
    def iou_of(f, VM_, m_):
        H_, W_ = m_.shape[0] // 2, m_.shape[1] // 2; mm = cv2.resize(m_.astype(np.uint8), (W_, H_), interpolation=cv2.INTER_NEAREST) > 0
        with torch.no_grad(): S = sil(T(VM_[:3, :3]), T(VM_[:3, :3]) @ cR + T(VM_[:3, 3]), T(Kall[fidx.index(f)]), H_, W_, 0.5).cpu().numpy() > 0.5
        return (S & mm).sum() / max((S | mm).sum(), 1)
    ref = [iou_of(f, Vall[fidx.index(f)], m_) for f in fidx if f not in excl for m_ in [whole_mask(f)] if m_ is not None]; thr = float(np.median(ref)) - a.recover; back = []
    for f in sorted(excl):
        m_ = whole_mask(f) if f in fidx else None
        if m_ is None: continue
        j = fidx.index(f); K_ = T(Kall[j]); R0 = T(Vall[j][:3, :3]); t0 = R0 @ cR + T(Vall[j][:3, 3]); wr = torch.zeros(3, device=dev, requires_grad=True); wt = torch.zeros(3, device=dev, requires_grad=True)
        before = iou_of(f, Vall[j], m_)
        for sc, its in ((1 / 8, 200), (1 / 4, 150), (1 / 2, 100)):                    # coarse to fine; blurred target first so a shift of tens of px still has a gradient
            H_, W_ = int(m_.shape[0] * sc), int(m_.shape[1] * sc); tg = cv2.resize(m_.astype(np.float32), (W_, H_), interpolation=cv2.INTER_AREA)
            if sc < 0.2: tg = cv2.GaussianBlur(tg, (0, 0), 3)
            tg = T(tg); opt = torch.optim.Adam([{'params': [wr], 'lr': 3e-3}, {'params': [wt], 'lr': 1.5e-3}])
            for _ in range(its):
                S = sil(rodr(wr) @ R0, t0 + wt, K_, H_, W_, sc); S = S if sc >= 0.2 else torch.nn.functional.conv2d(S[None, None], T(cv2.getGaussianKernel(19, 3) @ cv2.getGaussianKernel(19, 3).T)[None, None], padding=9)[0, 0]
                loss = ((S - tg) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): R1 = rodr(wr) @ R0; t1 = t0 + wt
        VM1 = np.eye(4); VM1[:3, :3] = R1.cpu().numpy(); VM1[:3, 3] = (t1 - R1 @ cR).cpu().numpy(); after = iou_of(f, VM1, m_)
        if after >= thr: Vall[j] = VM1; excl.discard(f); back.append((f, round(float(before), 3), round(float(after), 3)))
    log(f'left-out frames registered alone against the input shape: {len(back)} come back (IoU >= {thr:.3f}, the kept frames\' median - {a.recover}) (frame, before, after): {back}')
    del m0, Vr, Fr, gl
used, Ms = [], []
for f in fidx:
    m_ = None if f in excl else whole_mask(f)
    if m_ is None: continue
    used.append(f); Ms.append(m_)
nw = len(used); cut = []
if a.near > 0:                                                                     # close-ups: object partly outside the image, but a large part in view
    for f in fidx:
        p_ = f'{a.masks}/{f:06d}.png'
        if f in excl or f in used or not os.path.exists(p_): continue
        m_ = cv2.imread(p_, 0) > 127
        if m_.mean() > 0.05: cut.append(f)
    for f in [cut[i] for i in np.unique(np.linspace(0, len(cut) - 1, min(a.near, len(cut))).astype(int))] if cut else []:
        used.append(f); Ms.append(cv2.imread(f'{a.masks}/{f:06d}.png', 0) > 127)
isnear = np.arange(len(used)) >= nw
H0, W0 = Ms[0].shape; log(f'{nw} whole-object frames + {int(isnear.sum())} close-up frames')
mesh = trimesh.load(a.mesh, force='mesh', process=False); V0 = np.asarray(mesh.vertices); Fa = np.asarray(mesh.faces)
N0 = trimesh.Trimesh(V0, Fa, process=False).vertex_normals; E = trimesh.Trimesh(V0, Fa, process=False).edges_unique
L = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V0), len(V0))).tocsr(); deg = np.asarray(L.sum(1)).ravel()
Li = torch.sparse_coo_tensor(T(np.vstack(L.nonzero())).long(), T(np.ones(L.nnz)), (len(V0), len(V0))).coalesce(); degt = T(deg)
Vt, Nt, F = T(V0), T(N0), torch.tensor(Fa.astype(np.int32), device=dev); glctx = dr.RasterizeCudaContext()
J = [fidx.index(f) for f in used]; Rs, ts, Ks = T(Vall[J][:, :3, :3]), T(Vall[J][:, :3, 3]), T(Kall[J]); n = len(used); cO = Vt.mean(0)
_cd = np.stack([-Vall[k][:3, :3].T @ Vall[k][:3, 3] for k in J]) - V0.mean(0); _cd /= np.linalg.norm(_cd, axis=1, keepdims=True)   # each viewpoint weighs the same:
VW = T(1.0 / (np.degrees(np.arccos(np.clip(_cd @ _cd.T, -1, 1))) < 15).sum(1))                  # a frame's weight = 1 / frames within 15 deg of its view direction
def pick(act_, B_):                                                                 # (the capture lingers at some angles; those must not outvote the rest)
    return act_[torch.multinomial(VW[act_], min(B_, len(act_)), replacement=False)]
def rotv(v):                                                                       # batched Rodrigues
    th = v.norm(dim=-1, keepdim=True) + 1e-12; k = v / th; z = torch.zeros_like(k[..., 0])
    K_ = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1), torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]; return torch.eye(3, device=dev) + s * K_ + (1 - c) * K_ @ K_
d = torch.zeros(len(V0), device=dev, requires_grad=True); pr = torch.zeros(n, 3, device=dev, requires_grad=True); pt = torch.zeros(n, 3, device=dev, requires_grad=True)
if a.rbf_mm > 0:                                                                   # smooth deformation: 3-D offsets at control points, blended over --rbf-mm
    from scipy.spatial import cKDTree
    sig = a.rbf_mm / 1000; ctrl = [0]; dmin = np.linalg.norm(V0 - V0[0], axis=1)
    while dmin.max() > sig and len(ctrl) < 6000: j = int(np.argmax(dmin)); ctrl.append(j); dmin = np.minimum(dmin, np.linalg.norm(V0 - V0[j], axis=1))
    dist, nn = cKDTree(V0[ctrl]).query(V0, k=8); w = np.exp(-dist ** 2 / (2 * sig ** 2)); w /= w.sum(1, keepdims=True)
    Wn, Wi = T(w), torch.tensor(nn, device=dev); z3 = torch.zeros(len(ctrl), 3, device=dev, requires_grad=True); log(f'{len(ctrl)} control points, {a.rbf_mm} mm')
    shape = lambda: Vt + (Wn[..., None] * z3[Wi]).sum(1)
    CN = torch.tensor(cKDTree(V0[ctrl]).query(V0[ctrl], k=9)[1][:, 1:], device=dev)   # control-point neighbours
    d = z3
else: shape = lambda: Vt + d[:, None] * Nt
def render(V, idx, H_, W_):
    Rf = rotv(pr[idx]); Vb = torch.einsum('bij,vj->bvi', Rf, V - cO) + cO + pt[idx][:, None]
    q = torch.einsum('bij,bvj->bvi', Rs[idx], Vb) + ts[idx][:, None]; z = q[..., 2:3]; s_ = H_ / H0; Kb = Ks[idx]
    x = (q[..., :1] * Kb[:, None, 0, 0:1] * s_ / z + Kb[:, None, 0, 2:3] * s_) / W_ * 2 - 1; y = (q[..., 1:2] * Kb[:, None, 1, 1:2] * s_ / z + Kb[:, None, 1, 2:3] * s_) / H_ * 2 - 1
    clip = torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1).contiguous(); r_, _ = dr.rasterize(glctx, clip, F, (H_, W_))
    S = dr.antialias((r_[..., 3:] > 0).float(), r_, clip, F)[..., 0]
    if want_depth: Z_, _ = dr.interpolate(z.contiguous(), r_, F); return S, Z_[..., 0]
    return S
want_depth = False
def project(V, idx, H_, W_):                                                        # vertices -> [-1, 1] image coords per frame (as render())
    Rf = rotv(pr[idx]); Vb = torch.einsum('bij,vj->bvi', Rf, V - cO) + cO + pt[idx][:, None]
    q = torch.einsum('bij,bvj->bvi', Rs[idx], Vb) + ts[idx][:, None]; z = q[..., 2:3].clamp(min=1e-3); s_ = H_ / H0; Kb = Ks[idx]
    x = (q[..., :1] * Kb[:, None, 0, 0:1] * s_ / z + Kb[:, None, 0, 2:3] * s_) / W_ * 2 - 1; y = (q[..., 1:2] * Kb[:, None, 1, 1:2] * s_ / z + Kb[:, None, 1, 2:3] * s_) / H_ * 2 - 1
    return torch.cat([x, y], -1)
FREE_OK = None; FREE_V = None                                                       # frames trusted for free space (agree with the shape at the start), vertices it applies to
def free_loss(V, idx, DO_, H_):                                                     # distance outside the mask at each vertex (whole-object views only: their masks hold the whole object)
    idx = idx[FREE_OK[idx]]
    if not len(idx) or FREE_V is None or not FREE_V.any(): return torch.zeros((), device=dev)
    g = project(V[FREE_V], idx, DO_.shape[1], DO_.shape[2])[:, None]; dd = torch.nn.functional.grid_sample(DO_[idx][:, None], g, align_corners=False, padding_mode='border')[:, 0, 0]
    r = torch.relu(dd - a.free_px / H0); return (r ** 2).sum() / (r > 0).sum().clamp(min=1)
def masks(H_, W_): return T(np.stack([cv2.resize(m.astype(np.float32), (W_, H_), interpolation=cv2.INTER_AREA) for m in Ms]))
def ious(H_, W_, Mt):
    out = []
    with torch.no_grad():
        V = shape()
        for i in range(0, n, 8):
            idx = torch.arange(i, min(i + 8, n), device=dev); S = render(V, idx, H_, W_) > 0.5; M_ = Mt[idx] > 0.5
            out.append(((S & M_).sum((1, 2)) / (S | M_).sum((1, 2)).clamp(min=1)).cpu().numpy())
    return np.concatenate(out)
DH, DW = 540, 960; Dd, Dv = None, None
if a.depth:                                                                         # DA3 depth (relative) at 960x540, NaN where not available
    Dl, Vl = [], []
    for f in used:
        D_ = np.full((H0, W0), np.nan, np.float32); p_ = f'{a.depth}/{f:06d}.npz'
        if os.path.exists(p_): z_ = np.load(p_); x0, y0, x1, y1 = z_['box']; D_[y0:y1, x0:x1] = cv2.resize(z_['depth'].astype(np.float32), (x1 - x0, y1 - y0))
        D_ = cv2.resize(D_, (DW, DH), interpolation=cv2.INTER_NEAREST); Vl.append(np.isfinite(D_)); Dl.append(np.nan_to_num(D_))
    Dd, Dv = T(np.stack(Dl)), T(np.stack(Vl)); log(f'depth for {int((Dv.flatten(1).sum(1) > 0).sum())} frames')
def depth_loss(idx):
    global want_depth
    want_depth = True; S_, Z_ = render(shape(), idx, DH, DW); want_depth = False
    Mk = (S_.detach() > 0.99) & (Mdep[idx] > 0.5) & (Dv[idx] > 0) & (Z_.detach() > 0); tot = 0.0; cnt = 0
    for b in range(len(idx)):
        m_ = Mk[b]
        if m_.sum() < 200: continue
        x_, y_ = Dd[idx[b]][m_], Z_[b][m_]
        with torch.no_grad(): cc = torch.corrcoef(torch.stack([x_, y_.detach()]))[0, 1]
        if not torch.isfinite(cc) or cc < a.depth_min_corr: continue                # this frame's predicted depth disagrees with the shape as a whole: not a witness
        A_ = torch.stack([x_, torch.ones_like(x_)], 1); sol = torch.linalg.lstsq(A_, y_.detach()[:, None]).solution[:, 0]   # per-frame scale + offset (DA3 is relative)
        r_ = (A_ @ sol - y_) / y_.detach(); r_ = r_ - r_.median(); tot = tot + torch.nn.functional.huber_loss(r_, torch.zeros_like(r_), delta=0.01); cnt += 1
    return tot / max(cnt, 1)
Mf = T(np.stack([m.astype(np.float32) for m in Ms])); Mdep = masks(DH, DW); i_before = ious(H0, W0, Mf); log(f'IoU before (full res, whole-object frames): mean {i_before[:nw].mean():.4f}, min {i_before[:nw].min():.4f}')
active = torch.ones(n, dtype=torch.bool, device=dev)
if isnear.any():                                                                    # register the close-ups first (their cameras were not corrected by fit_object)
    nid = torch.tensor(np.nonzero(isnear)[0], device=dev); M5 = masks(540, 960)
    DO5 = T(np.stack([cv2.distanceTransform((m < 0.5).astype(np.uint8), cv2.DIST_L2, 5) for m in M5.cpu().numpy()])) / 540
    opt0 = torch.optim.Adam([pr, pt], lr=5e-4); V_ = shape().detach()
    for it in range(800):
        idx = nid[torch.randperm(len(nid), device=dev)[:16]]; S = render(V_, idx, 540, 960)
        loss = ((S - M5[idx]) ** 2).mean() + 2.0 * (S * DO5[idx]).mean() + a.w_pose * ((pt[idx] ** 2).sum(1).mean() + 0.1 * (pr[idx] ** 2).sum(1).mean())
        opt0.zero_grad(); loss.backward(); opt0.step()
    del M5, DO5; i_reg = ious(H0, W0, Mf); bad_n = isnear & (i_reg < a.near_min); active = torch.tensor(~bad_n, device=dev)
    log(f'close-ups registered: IoU {i_reg[isnear].mean():.4f}; {int(bad_n.sum())} left out (< {a.near_min})')
pt_a = torch.zeros(n, 3, device=dev); pr_a = torch.zeros(n, 3, device=dev)              # pose anchors: the fit keeps each frame near these
def register(ids, its=(600, 150), w=0.02):                                          # pose-only registration (shape fixed), 540p then full res
    if not len(ids): return
    lid = torch.tensor(ids, device=dev); V_ = shape().detach()
    for (H_, W_), it_n in zip(((540, 960), (H0, W0)), its):
        Mt_ = masks(H_, W_) if H_ != H0 else Mf; DO_ = T(np.stack([cv2.distanceTransform((Mt_[i].cpu().numpy() < 0.5).astype(np.uint8), cv2.DIST_L2, 5) for i in range(n)])) / H_
        opt0 = torch.optim.Adam([pr, pt], lr=3e-4 if H_ == 540 else 1e-4)
        for it in range(it_n):
            idx = lid[torch.randperm(len(lid), device=dev)[:16 if H_ == 540 else 6]]; S = render(V_, idx, H_, W_)
            loss = ((S - Mt_[idx]) ** 2).mean() + 2.0 * (S * DO_[idx]).mean() + w * a.w_pose * (((pt[idx] - pt_a[idx]) ** 2).sum(1).mean() + 0.1 * ((pr[idx] - pr_a[idx]) ** 2).sum(1).mean())
            opt0.zero_grad(); loss.backward(); opt0.step()
        del Mt_, DO_
    with torch.no_grad(): pt_a.copy_(pt.detach()); pr_a.copy_(pr.detach())
if a.tight:
    register(list(np.nonzero(~isnear)[0])); i_reg0 = ious(H0, W0, Mf)
    log(f'every whole-object frame registered alone against the input shape: IoU mean {i_before[~isnear].mean():.4f} -> {i_reg0[~isnear].mean():.4f}, '
        f'>= {a.free_iou}: {int((i_before[~isnear] >= a.free_iou).sum())} -> {int((i_reg0[~isnear] >= a.free_iou).sum())} of {int((~isnear).sum())}')
    i_before = i_reg0
W_s = None
FREE_OK = torch.tensor((~isnear) & (i_before >= a.free_iou), device=dev)            # a frame that disagrees with the shape at the start (camera off, object moved) is no witness of free space
if a.rbf_mm > 0:                                                                    # which control points draw an outline pixel in some views (front-most surface on the silhouette edge)
    rim = np.zeros(len(ctrl)); near_c = Wi[:, 0].cpu().numpy(); Fn = Fa
    with torch.no_grad():
        for i in range(n):
            Rf_ = rotv(pr[i:i + 1]); q = torch.einsum('bij,vj->bvi', Rf_, Vt - cO) + cO + pt[i]; q = torch.einsum('ij,bvj->bvi', Rs[i], q) + ts[i]; z = q[..., 2:3]; s_ = 540 / H0
            x = (q[..., :1] * Ks[i][0, 0] * s_ / z + Ks[i][0, 2] * s_) / 960 * 2 - 1; y = (q[..., 1:2] * Ks[i][1, 1] * s_ / z + Ks[i][1, 2] * s_) / 540 * 2 - 1
            r_, _ = dr.rasterize(glctx, torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1).contiguous(), F, (540, 960)); tid = r_[0, ..., 3].long().cpu().numpy()
            S = tid > 0; edge = S & (cv2.erode(S.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
            vs = Fn[tid[edge] - 1].ravel(); rim[np.unique(near_c[vs])] += 1
    rim = torch.tensor(rim, device=dev)
    DOf = T(np.stack([cv2.distanceTransform((cv2.resize(m.astype(np.uint8), (960, 540), interpolation=cv2.INTER_NEAREST) == 0).astype(np.uint8), cv2.DIST_L2, 5) for m in Ms])) / 540
    out_v = torch.zeros(len(V0), device=dev)
    with torch.no_grad():
        for i in range(0, n, 8):
            idx = torch.arange(i, min(i + 8, n), device=dev); idx = idx[FREE_OK[idx]]
            if not len(idx): continue
            g = project(Vt, idx, 540, 960)[:, None]; dd = torch.nn.functional.grid_sample(DOf[idx][:, None], g, align_corners=False, padding_mode='border')[:, 0, 0]
            out_v += (dd > 2 * a.free_px / H0).float().sum(0)
    del DOf; FREE_V = out_v >= a.free_views; viol = np.zeros(len(ctrl)); np.add.at(viol, near_c, FREE_V.cpu().numpy().astype(float)); viol = torch.tensor(viol > 0, device=dev)
    log(f'free space: {int(FREE_OK.sum())} of {n} frames trusted (IoU >= {a.free_iou} at the start); {int(FREE_V.sum())} vertices outside their masks by > {2 * a.free_px:.0f} px in >= {a.free_views} of them, {int(viol.sum())} control points (weaker smoothness there too)')
    isrim = (rim >= max(3, 0.03 * n)) | viol; W_s = torch.where(isrim, torch.tensor(a.w_smooth_rim, device=dev), torch.tensor(a.w_smooth, device=dev))
    log(f'{int(isrim.sum())} of {len(ctrl)} control points draw the outline in >= 3 % of the views (weaker smoothness there)')
opt = torch.optim.Adam([{'params': [d], 'lr': a.lr_shape}, {'params': [pr], 'lr': 2e-4}, {'params': [pt], 'lr': 2e-4}])
act = torch.nonzero(active)[:, 0]
lr0 = [g['lr'] for g in opt.param_groups]; it_all = 0                       # step size shrinks to 2 % by the end: no leftover jitter of the control points
for stage, (H_, W_, it_n, B) in enumerate(((540, 960, a.iters // 2, 16), (H0, W0, a.iters - a.iters // 2, 6))):
    Mt = Mf if H_ == H0 else masks(H_, W_)
    DO = T(np.stack([cv2.distanceTransform((m < 0.5).astype(np.uint8), cv2.DIST_L2, 5) for m in Mt.cpu().numpy()])) / H_
    for it in range(it_n):
        idx = pick(act, B); S = render(shape(), idx, H_, W_)
        loss = ((S - Mt[idx]) ** 2).mean() + 2.0 * (S * DO[idx]).mean()
        if a.w_free > 0: loss = loss + a.w_free * free_loss(shape(), idx, DO, H_)
        if Dd is not None and it % 2 == 0: loss = loss + a.w_depth * depth_loss(idx[:6])
        lap = (degt * d - torch.sparse.mm(Li, d[:, None])[:, 0]) if a.rbf_mm <= 0 else torch.zeros(1, device=dev); lap_c = (W_s * ((z3 - z3[CN].mean(1)) ** 2).sum(1)).mean() if a.rbf_mm > 0 else 0; loss = loss + lap_c + a.w_lap * (lap ** 2).mean() + a.w_l2 * (d ** 2).mean() + a.w_pose * (((pt - pt_a) ** 2).sum(1).mean() + 0.1 * ((pr - pr_a) ** 2).sum(1).mean())
        fr = it_all / a.iters; it_all += 1
        for g, l0 in zip(opt.param_groups, lr0): g['lr'] = l0 * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * fr)))
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 250 == 0: log(f'stage {stage} it {it} loss {loss.item():.6f}')
polished = []
if a.polish_iou > 0:                                                                # frames the fit still misses: camera error, not shape -> re-register them alone with more freedom
    i_mid = ious(H0, W0, Mf); low = np.nonzero((i_mid < a.polish_iou) & ~isnear & active.cpu().numpy())[0]
    if len(low):
        lid = torch.tensor(low, device=dev); M5 = masks(540, 960); DO5 = T(np.stack([cv2.distanceTransform((m < 0.5).astype(np.uint8), cv2.DIST_L2, 5) for m in M5.cpu().numpy()])) / 540
        opt0 = torch.optim.Adam([pr, pt], lr=5e-4); V_ = shape().detach()
        for it in range(800):
            idx = lid[torch.randperm(len(lid), device=dev)[:16]]; S = render(V_, idx, 540, 960)
            loss = ((S - M5[idx]) ** 2).mean() + 2.0 * (S * DO5[idx]).mean() + 0.1 * a.w_pose * (((pt[idx] - pt_a[idx]) ** 2).sum(1).mean() + 0.1 * ((pr[idx] - pr_a[idx]) ** 2).sum(1).mean())
            opt0.zero_grad(); loss.backward(); opt0.step()
        del M5, DO5
        if a.tight:
            with torch.no_grad(): pt_a[lid] = pt[lid].detach(); pr_a[lid] = pr[lid].detach()   # the final fit keeps them at the re-registered pose
        i_pol = ious(H0, W0, Mf); still = low[i_pol[low] < a.polish_iou - 0.02]
        polished = [(int(used[i]), round(float(i_mid[i]), 3), round(float(i_pol[i]), 3)) for i in low]
        log(f'{len(low)} frames below {a.polish_iou}: cameras re-registered (frame, IoU before, after): {polished}; {len(still)} still far off -> left out')
        if len(still): active[torch.tensor(still, device=dev)] = False
        act = torch.nonzero(active)[:, 0]; DO = T(np.stack([cv2.distanceTransform((m < 0.5).astype(np.uint8), cv2.DIST_L2, 5) for m in Mf.cpu().numpy()])) / H0
        for g, l0 in zip(opt.param_groups, lr0): g['lr'] = 0.2 * l0
        for it in range(a.iters // 5):                                              # short final fit at full resolution with the re-registered frames
            idx = pick(act, 6); S = render(shape(), idx, H0, W0)
            loss = ((S - Mf[idx]) ** 2).mean() + 2.0 * (S * DO[idx]).mean() + (a.w_free * free_loss(shape(), idx, DO, H0) if a.w_free > 0 else 0)
            loss = loss + ((W_s * ((z3 - z3[CN].mean(1)) ** 2).sum(1)).mean() if a.rbf_mm > 0 else 0) + a.w_l2 * (d ** 2).mean() + a.w_pose * (((pt - pt_a) ** 2).sum(1).mean() + 0.1 * ((pr - pr_a) ** 2).sum(1).mean())
            opt.zero_grad(); loss.backward(); opt.step()
        del DO
if a.tight: register([i for i in torch.nonzero(active)[:, 0].cpu().numpy() if not isnear[i]], its=(300, 150))   # final cameras for the final shape
i_after = ious(H0, W0, Mf); wh = ~isnear; nr = isnear & active.cpu().numpy()
log(f'IoU after (full res, whole-object frames): mean {i_after[wh].mean():.4f}, median {np.median(i_after[wh]):.4f}, min {i_after[wh].min():.4f}' + (f'; close-ups {i_after[nr].mean():.4f} ({int(nr.sum())})' if nr.any() else ''))
with torch.no_grad():
    Vn = shape().cpu().numpy(); Rf = rotv(pr).cpu().numpy(); tf = pt.cpu().numpy(); cOn = cO.cpu().numpy()
out = trimesh.Trimesh(Vn, Fa, process=False); out.visual = mesh.visual; out.export(f'{a.out}/mesh_fit.glb')
VM = Vall.copy()
for i, f in enumerate(used):
    if isnear[i] and not nr[i]: continue                                            # close-up that did not register: camera unchanged                                                       # fold the per-frame object correction into that frame's camera
    Tk = np.eye(4); Tk[:3, :3] = Rf[i]; Tk[:3, 3] = cOn - Rf[i] @ cOn + tf[i]; VM[fidx.index(f)] = Vall[fidx.index(f)] @ Tk
np.savez(f'{a.out}/cameras_corrected.npz', full_idx=np.array(fidx), K=Kall, viewmat=VM)
def rough(Vx):                                                                    # mean angle between neighbouring face normals
    mm = trimesh.Trimesh(Vx, Fa, process=False); return round(float(np.degrees(mm.face_adjacency_angles).mean()), 2)
dd = np.linalg.norm((shape() - Vt).detach().cpu().numpy(), axis=1) * 1000; sh = np.linalg.norm(tf, axis=1) * 1000
rep = dict(frames_used=nw, closeups_used=int(nr.sum()), iou_before=round(float(i_before[wh].mean()), 4), iou=round(float(i_after[wh].mean()), 4), iou_median=round(float(np.median(i_after[wh])), 4), iou_min=round(float(i_after[wh].min()), 4), iou_closeups=round(float(i_after[nr].mean()), 4) if nr.any() else None,
           roughness_deg=dict(before=rough(V0), after=rough(Vn)), vertex_move_mm=dict(p50=round(float(np.median(dd)), 2), p99=round(float(np.percentile(dd, 99)), 2)), frame_shift_mm=dict(p50=round(float(np.median(sh)), 2), max=round(float(sh.max()), 2)), polished=polished, left_out=[int(used[i]) for i in range(n) if not bool(active[i]) and not isnear[i]])
json.dump(rep, open(f'{a.out}/fit_refine.json', 'w'), indent=1); json.dump(dict(bad_camera_frames=sorted(int(f) for f in excl) + [int(f) for f in rep.get('left_out', [])]), open(f'{a.out}/bad_frames.json', 'w')); np.save(f'{a.out}/iou_refine_per_view.npy', np.c_[used, i_before, i_after]); log(rep)
tiles = []
with torch.no_grad():
    for i in (list(np.linspace(0, nw - 1, 2).astype(int)) + list(np.nonzero(nr)[0][np.linspace(0, nr.sum() - 1, 2).astype(int)]) if nr.any() else np.linspace(0, n - 1, 4).astype(int)):
        img = cv2.imread(f'{a.cap}/frames_full/{used[i]:06d}.jpg'); S = (render(shape(), torch.tensor([i], device=dev), H0, W0)[0] > 0.5).cpu().numpy().astype(np.uint8)
        cn, _ = cv2.findContours(Ms[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cn, -1, (0, 255, 0), 2)
        cn, _ = cv2.findContours(S, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cn, -1, (0, 0, 255), 2)
        cv2.putText(img, f'{used[i]} IoU {i_after[i]:.3f}', (20, 60), 0, 2, (0, 0, 255), 4); tiles.append(cv2.resize(img, (960, 540)))
cv2.imwrite(f'{a.out}/overlay.jpg', np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
