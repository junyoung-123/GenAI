"""Unified observation fit of a placed generated mesh (place_init.py) to the object masks, for any object.
Shape model, chosen automatically:
  parts : two large flat parts meeting at an angle (laptop base + lid, fridge body + door ...): hinge = intersection of the two
          planes; base pose + per-axis scale (length, depth, THICKNESS), lid opening angle + per-axis scale, smooth blend at the hinge
  rigid : anything else: pose + per-axis scale in the mesh's principal frame + a smooth free-form lattice
Camera drift (ARCore odometry slowly slides over a capture): a continuous object-pose correction over time, linear between
--knots knots placed at quantiles of the used frames (first knot fixed); frames outside the range (e.g. close-ups at the end)
take the nearest knot. Only frames that show the WHOLE object are fitted (cut-off frames are not masked or used).
Loss: silhouette MSE + distance-weighted boundary term (wrong thickness / outline costs in proportion to how far it is off).
Outputs: <out>/mesh_fit.glb, cameras_corrected.npz (per frame world->cam for the fitted mesh, ALL frames), fit.json, overlay.jpg
Usage: fit_object.py <ingest dir> <cams.npz> <masks dir> <placed mesh.glb> <out_dir> [--mode auto|parts|rigid] [--knots 0=auto]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, json, argparse, numpy as np, cv2, torch, trimesh
from collections import deque
import nvdiffrast.torch as dr
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('cams'); ap.add_argument('masks'); ap.add_argument('mesh'); ap.add_argument('out')
ap.add_argument('--mode', default='auto'); ap.add_argument('--knots', type=int, default=-1, help='-1 = one per used frame (smoothness-regularised), 0 = auto few, N = N knots'); ap.add_argument('--w-smooth', type=float, default=30.0); ap.add_argument('--min-iou', type=float, default=0.6, help='frames still below this after the first pass have a broken camera (tracking jump) and are dropped'); ap.add_argument('--iters', type=int, default=900); ap.add_argument('--w-dt', type=float, default=2.0)
ap.add_argument('--blend-mm', type=float, default=8); ap.add_argument('--ffd', type=int, default=4); ap.add_argument('--ref-mm', default=None); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = 'cuda'; log = lambda *s: print('[fit]', *s, flush=True); T = lambda x: torch.tensor(np.asarray(x), device=dev, dtype=torch.float32)
info = json.load(open(f'{a.cap}/capture.json')); W0, H0 = info['image_size']
C = np.load(a.cams); fidx = [int(f) for f in C['full_idx']]; Kall, Vall = C['K'], C['viewmat']
def whole(f):
    p_ = f'{a.masks}/{f:06d}.png'
    if not os.path.exists(p_): return None
    m_ = cv2.imread(p_, 0) > 127
    return m_ if m_.mean() > 0.005 and not (m_[:4].any() or m_[-4:].any() or m_[:, :4].any() or m_[:, -4:].any()) else None
Hh, Ww = 540, 960; s_ = Hh / H0; used, Ms, Dout, Din = [], [], [], []
for f in fidx:
    m_ = whole(f)
    if m_ is None: continue
    m8 = cv2.resize(m_.astype(np.uint8), (Ww, Hh), interpolation=cv2.INTER_AREA); used.append(f); Ms.append(m8.astype(np.float32))
    Dout.append(cv2.distanceTransform((1 - m8).astype(np.uint8), cv2.DIST_L2, 5)); Din.append(cv2.distanceTransform(m8.astype(np.uint8), cv2.DIST_L2, 5))
log(f'{len(used)} frames show the whole object (used), {len(fidx) - len(used)} cut-off / missing frames not fitted')
M, DO, DI = T(np.stack(Ms)), T(np.stack(Dout)) / Hh, T(np.stack(Din)) / Hh
J = [fidx.index(f) for f in used]; Rs, ts = T(Vall[J][:, :3, :3]), T(Vall[J][:, :3, 3]); Ks = T(Kall[J] * np.array([[s_], [s_], [1]]))
# ---- drift knots over time
if a.knots < 0: kt = np.array(used, float); nk = len(kt)                         # one correction per frame, tied together over time
else: nk = a.knots or int(np.clip(len(used) // 12, 2, 10)); kt = np.quantile(used, np.linspace(0, 1, nk))
def knot_w(f):                                                                  # linear interpolation weights over the knots (clamped)
    w = np.zeros(nk); x = np.clip(f, kt[0], kt[-1]); i = min(np.searchsorted(kt, x, 'right') - 1, nk - 2); u = (x - kt[i]) / max(kt[i + 1] - kt[i], 1e-9); w[i], w[i + 1] = 1 - u, u; return w
KW = T(np.stack([knot_w(f) for f in used])); log(f'drift: {nk} knots ({"per frame" if a.knots < 0 else np.round(kt).astype(int).tolist()})')
mesh = trimesh.load(a.mesh, force='mesh', process=False); V0 = np.asarray(mesh.vertices, np.float64); Fa = np.asarray(mesh.faces)
F = torch.tensor(Fa.astype(np.int32), device=dev); glctx = dr.RasterizeCudaContext(); Vt = T(V0); up = np.array([0, 1., 0])
def rotv(v):
    th = v.norm() + 1e-12; k = v / th; z = torch.zeros((), device=dev)
    K_ = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])]); return torch.eye(3, device=dev) + torch.sin(th) * K_ + (1 - torch.cos(th)) * K_ @ K_
# ---- shape model
wm = trimesh.Trimesh(V0, Fa, process=False); fn, fa, fc = wm.face_normals, wm.area_faces, wm.triangles_center
nb_ = [[] for _ in range(len(Fa))]
for x_, y_ in wm.face_adjacency: nb_[x_].append(y_); nb_[y_].append(x_)
lab = -np.ones(len(Fa), int); regs = []
for seed in np.argsort(-fa):
    if lab[seed] >= 0: continue
    rid = len(regs); lab[seed] = rid; q = deque([seed]); ns = fn[seed] * fa[seed]; mem = [seed]
    while q:
        f = q.popleft(); mean = ns / (np.linalg.norm(ns) + 1e-12)
        for g in nb_[f]:
            if lab[g] < 0 and fn[g] @ mean > np.cos(np.radians(12)): lab[g] = rid; q.append(g); mem.append(g); ns = ns + fn[g] * fa[g]
    regs.append(np.array(mem))
def plane(mem):
    w_ = fa[mem]; P = fc[mem]; c = (P * w_[:, None]).sum(0) / w_.sum(); _, _, vt = np.linalg.svd((P - c) * np.sqrt(w_)[:, None], full_matrices=False)
    n = vt[2] * np.sign(vt[2] @ (fn[mem] * w_[:, None]).sum(0)); return c, n, w_.sum()
cand = sorted([plane(m_) for m_ in regs if fa[m_].sum() > 0.08 * fa.sum()], key=lambda x: -x[2])
mode = a.mode; pair = None
if mode in ('auto', 'parts') and len(cand) >= 2:
    hz = [c for c in cand if abs(c[1] @ up) > 0.9]; other = [c for c in cand if abs(c[1] @ up) < 0.8]
    if hz and other:
        ang_ = np.degrees(np.arccos(np.clip(abs(hz[0][1] @ other[0][1]), 0, 1)))
        if 20 < ang_ < 160: pair = (hz[0], other[0])
mode = 'parts' if pair is not None and mode != 'rigid' else 'rigid'; log(f'shape model: {mode}')
p = {'rb': torch.zeros(3, device=dev, requires_grad=True), 'tb': torch.zeros(3, device=dev, requires_grad=True)}
if mode == 'parts':
    (base_c, nb), (lid_c, nl) = pair[0][:2], pair[1][:2]; nb = nb * np.sign(nb @ up)
    h = np.cross(nb, nl); h /= np.linalg.norm(h); hp = np.linalg.solve(np.stack([nb, nl, h]), np.array([nb @ base_c, nl @ lid_c, h @ V0.mean(0)]))
    dl = np.cross(h, nl); dl *= np.sign(dl @ (lid_c - hp)); db = np.cross(nb, h); db *= np.sign(db @ (base_c - hp))
    rel = V0 - hp; wl = 1 / (1 + np.exp(-((rel @ dl) - (rel @ db)) / (a.blend_mm / 1000 / 4)))
    Bb, Bl, hp_t, h_t, wl_t = T(np.stack([h, db, nb])), T(np.stack([h, dl, nl])), T(hp), T(h), T(wl)[:, None]
    for k, n in (('sb', 3), ('ang', 1), ('sl', 3)): p[k] = torch.zeros(n, device=dev, requires_grad=True)
    def shape():
        r = Vt - hp_t; base = ((r @ Bb.T) * torch.exp(p['sb'])) @ Bb; lid = ((r @ Bl.T) * torch.exp(p['sl'])) @ Bl
        lid = lid @ rotv(h_t * p['ang'][0]).T; return wl_t * lid + (1 - wl_t) * base + hp_t
    log(f'parts: base {int((wl < 0.5).sum())} / lid {int((wl >= 0.5).sum())} vertices, opening {np.degrees(np.arccos(np.clip(-nb @ nl, -1, 1))):.1f} deg')
else:
    c0 = V0.mean(0); _, _, Bm = np.linalg.svd(V0 - c0, full_matrices=False); Bt, c0t = T(Bm), T(c0); p['s'] = torch.zeros(3, device=dev, requires_grad=True)
    n_ = a.ffd; lo_, hi_ = V0.min(0) - 0.01, V0.max(0) + 0.01; u_ = (V0 - lo_) / (hi_ - lo_) * (n_ - 1); i0_ = T(np.clip(np.floor(u_), 0, n_ - 2)).long(); fr_ = T(u_) - i0_
    p['D'] = torch.zeros(n_, n_, n_, 3, device=dev, requires_grad=True)
    def shape():
        X = (((Vt - c0t) @ Bt.T) * torch.exp(p['s'])) @ Bt + c0t
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w_ = (fr_[:, 0] if dx else 1 - fr_[:, 0]) * (fr_[:, 1] if dy else 1 - fr_[:, 1]) * (fr_[:, 2] if dz else 1 - fr_[:, 2])
                    X = X + w_[:, None] * p['D'][i0_[:, 0] + dx, i0_[:, 1] + dy, i0_[:, 2] + dz]
        return X
p['kr'] = torch.zeros(nk - 1, 3, device=dev, requires_grad=True); p['kt'] = torch.zeros(nk - 1, 3, device=dev, requires_grad=True)
cO = T(V0.mean(0))
def obj():
    return (shape() - cO) @ rotv(p['rb']).T + cO + p['tb']
def render(V, idx, H_=Hh, W_=Ww, Rs_=None, ts_=None, Ks_=None):
    Rs_, ts_, Ks_ = (Rs[idx], ts[idx], Ks[idx]) if Rs_ is None else (Rs_, ts_, Ks_)
    if idx is not None and KWs is not None:                                     # per-frame drift correction of the object
        kr = torch.cat([torch.zeros(1, 3, device=dev), p['kr']]); kt_ = torch.cat([torch.zeros(1, 3, device=dev), p['kt']]); w_ = KWs[idx]
        rv_ = w_ @ kr; tv_ = w_ @ kt_; c_ = V.mean(0)
        Vb = torch.stack([(V - c_) @ rotv(rv_[i]).T + c_ + tv_[i] for i in range(len(rv_))])
    else: Vb = V[None].expand(len(Rs_), -1, -1)
    q = torch.einsum('vij,vnj->vni', Rs_, Vb) + ts_[:, None]; z = q[..., 2:3]
    x = (q[..., :1] * Ks_[:, None, 0, 0:1] / z + Ks_[:, None, 0, 2:3]) / W_ * 2 - 1; y = (q[..., 1:2] * Ks_[:, None, 1, 1:2] / z + Ks_[:, None, 1, 2:3]) / H_ * 2 - 1
    clip = torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1).contiguous(); r_, _ = dr.rasterize(glctx, clip, F, (H_, W_))
    return dr.antialias((r_[..., 3:] > 0).float(), r_, clip, F)[..., 0]
KWs = KW; allv = torch.arange(len(used), device=dev); DT = T(np.maximum(np.diff(kt), 1.0) / 30.0)   # knot spacing in seconds (30 fps)
iouv = lambda S: (((S > 0.5) & (M > 0.5)).sum((1, 2)) / ((S > 0.5) | (M > 0.5)).sum((1, 2)).clamp(min=1)).cpu().numpy()
with torch.no_grad(): i0 = np.concatenate([(lambda S_, M_: ((S_ & M_).sum((1, 2)) / (S_ | M_).sum((1, 2)).clamp(min=1)).cpu().numpy())(render(obj(), allv[i:i + 32]) > 0.5, M[i:i + 32] > 0.5) for i in range(0, len(used), 32)])
geo = [v for k, v in p.items() if k in ('sb', 'sl', 's', 'ang')]; groups = [{'params': [p['rb'], p['kr']], 'lr': 2e-3}, {'params': [p['tb'], p['kt']], 'lr': 1e-3}, {'params': geo, 'lr': 3e-3}]
if 'D' in p: groups.append({'params': [p['D']], 'lr': 5e-4})
opt = torch.optim.Adam(groups); B_ = 24; active = allv.clone(); dropped = []
for it in range(a.iters):
    if it == a.iters // 2:                                                      # drop frames whose camera is broken (tracking jumps)
        with torch.no_grad():
            Vc_ = obj(); iu = []
            for i in range(0, len(used), 32):
                S_ = render(Vc_, allv[i:i + 32]) > 0.5; M_ = M[i:i + 32] > 0.5; iu.append(((S_ & M_).sum((1, 2)) / (S_ | M_).sum((1, 2)).clamp(min=1)).cpu().numpy())
            iu = np.concatenate(iu); bad = np.nonzero(iu < a.min_iou)[0]; dropped = [int(used[i]) for i in bad]
            active = torch.tensor([i for i in range(len(used)) if i not in set(bad.tolist())], device=dev); log(f'dropped {len(bad)} frames with a broken camera: {dropped}')
    idx = active[torch.randperm(len(active), device=dev)[:B_]]; S = render(obj(), idx)
    m_ = M[idx] if it > a.iters // 3 else torch.nn.functional.avg_pool2d(M[idx][:, None], 9, 1, 4)[:, 0]
    loss = ((S - m_) ** 2).mean() + a.w_dt * ((S * DO[idx]).mean() + ((1 - S) * M[idx] * DI[idx]).mean())
    loss = loss + 1e-3 * sum((v ** 2).sum() for v in geo)
    if 'D' in p: loss = loss + 2.0 * sum(((p['D'].diff(dim=d)) ** 2).mean() for d in range(3))
    kr_ = torch.cat([torch.zeros(1, 3, device=dev), p['kr']]); kt2 = torch.cat([torch.zeros(1, 3, device=dev), p['kt']])
    loss = loss + a.w_smooth * (((kt2.diff(dim=0) ** 2).sum(1) / DT).sum() + 0.01 * ((kr_.diff(dim=0) ** 2).sum(1) / DT).sum())   # drift changes slowly over time
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 300 == 0: log(f'it {it} loss {loss.item():.5f}')
with torch.no_grad():
    Vf = obj(); i1 = []
    for i in range(0, len(used), 32):
        S_ = render(Vf, allv[i:i + 32]) > 0.5; M_ = M[i:i + 32] > 0.5
        i1.append(((S_ & M_).sum((1, 2)) / (S_ | M_).sum((1, 2)).clamp(min=1)).cpu().numpy())
    i1 = np.concatenate(i1)
Vn = Vf.cpu().numpy(); out = trimesh.Trimesh(Vn, Fa, process=False); out.visual = mesh.visual; out.export(f'{a.out}/mesh_fit.glb')
# per-frame corrected cameras for ALL frames (close-ups take the clamped knot pose)
kr = torch.cat([torch.zeros(1, 3, device=dev), p['kr']]).detach(); kt_ = torch.cat([torch.zeros(1, 3, device=dev), p['kt']]).detach(); cV = Vf.mean(0)
fview, shifts = [], []
for j, f in enumerate(fidx):
    w_ = T(knot_w(f)); Rk = rotv(w_ @ kr).cpu().numpy(); tk = (w_ @ kt_).cpu().numpy(); c_ = cV.cpu().numpy()
    Tk = np.eye(4); Tk[:3, :3] = Rk; Tk[:3, 3] = c_ - Rk @ c_ + tk; fview.append(Vall[j] @ Tk); shifts.append(float(np.linalg.norm(tk)) * 1000)
np.savez(f'{a.out}/cameras_corrected.npz', full_idx=np.array(fidx), K=Kall, viewmat=np.array(fview))
def thick(X, n_, inplane):                                                      # thickness along n_ over the central part of the plate
    a1, a2 = X @ inplane[0], X @ inplane[1]; c = (a1 > np.percentile(a1, 25)) & (a1 < np.percentile(a1, 75)) & (a2 > np.percentile(a2, 25)) & (a2 < np.percentile(a2, 75))
    v = X[c] @ n_; return float(np.percentile(v, 99) - np.percentile(v, 1)) * 1000
ext = lambda X, d: float(np.percentile(X @ d, 99.5) - np.percentile(X @ d, 0.5)) * 1000
keep_ = np.array([f not in set(dropped) for f in used]); i1_all = i1; i1 = i1[keep_]
rep = dict(mode=mode, frames_used=int(keep_.sum()), frames_dropped=dropped, iou_start=round(float(i0.mean()), 4), iou=round(float(i1.mean()), 4), iou_min=round(float(i1.min()), 4),
           drift_knots=len(kt), drift_shift_mm_by_time=[round(x, 1) for x in np.array(shifts)[np.linspace(0, len(fidx) - 1, 10).astype(int)]])
if mode == 'parts':
    R_ = rotv(p['rb']).detach().cpu().numpy(); Ra = rotv(h_t * p['ang'][0]).detach().cpu().numpy(); Bbn, Bln = Bb.cpu().numpy() @ R_.T, (Bl.cpu().numpy() @ Ra.T) @ R_.T
    bp, lp = Vn[wl < 0.2], Vn[wl > 0.8]
    rep['base_mm'] = dict(width=round(ext(bp, Bbn[0]), 1), depth=round(ext(bp, Bbn[1]), 1), thickness=round(thick(bp, Bbn[2], Bbn[:2]), 1))
    rep['lid_mm'] = dict(width=round(ext(lp, Bln[0]), 1), length=round(ext(lp, Bln[1]), 1), thickness=round(thick(lp, Bln[2], Bln[:2]), 1))
    rep['opening_deg'] = round(float(np.degrees(np.arccos(np.clip(-nb @ nl, -1, 1))) + np.degrees(float(p['ang'][0]))), 1)
    if a.ref_mm: rw, rd = map(float, a.ref_mm.split('x')); rep['base_err_pct'] = [round(100 * (rep['base_mm']['width'] / rw - 1), 1), round(100 * (rep['base_mm']['depth'] / rd - 1), 1)]
else: rep['size_mm'] = [round(float(x), 1) for x in np.ptp(Vn, 0) * 1000]
log(rep); json.dump(rep, open(f'{a.out}/fit.json', 'w'), indent=1); np.save(f'{a.out}/iou_per_view.npy', np.c_[used, i1_all]); json.dump(dict(bad_camera_frames=dropped), open(f'{a.out}/bad_frames.json', 'w'))
# overlay: 4 fitted frames (green mask, red mesh) + 2 cut-off close-ups (red only, corrected camera)
cl = [f for f in fidx if f not in used]; pick = [used[j] for j in np.linspace(0, len(used) - 1, 4).astype(int)] + ([cl[j] for j in np.linspace(0, len(cl) - 1, 2).astype(int)] if cl else [])
wm2 = trimesh.Trimesh(Vn, Fa, process=True); tiles = []
for f in pick:
    j = fidx.index(f); img = cv2.imread(f'{a.cap}/frames_full/{f:06d}.jpg'); Vc = fview[j]; Kc = Kall[j]
    with torch.no_grad():
        KWs_b = KWs; KWs = None; sil = render(Vf, None, H0, W0, T(Vc[None, :3, :3]), T(Vc[None, :3, 3]), T(Kc[None]))[0].cpu().numpy(); KWs = KWs_b
    if f in used:
        cn, _ = cv2.findContours((cv2.imread(f'{a.masks}/{f:06d}.png', 0) > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cn, -1, (0, 255, 0), 3)
    cn, _ = cv2.findContours((sil > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cn, -1, (0, 0, 255), 3)
    cv2.putText(img, str(f), (20, 60), 0, 2, (0, 0, 255), 4); tiles.append(cv2.resize(img, (960, 540)))
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(f'{a.out}/overlay.jpg', np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
