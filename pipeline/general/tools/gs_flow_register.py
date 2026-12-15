"""Camera check and fix by optical flow, for any object: each frame's photo against the trained Gaussians seen from its camera.
The training's own registration compares blurred colours: on a plain object (white on white, a mirror-like screen) a camera
tens of px off still looks right, and such frames were trained in (doubled edges, blur). Here the misregistration is measured
in px (DIS flow photo -> render, textured pixels inside the mask), and a frame off by more than --fix px gets its camera
solved again from the flow (render depth -> 3D points, PnP RANSAC), a few rounds; a frame still off by more than --drop px
is marked so the training leaves it out.
  gs_flow_register.py <gs.ply> <views dir in> <views dir out> [--fix 1.5] [--drop 3.0]
writes <out>/views.npz (cameras fixed, 'flow_px' per frame, 'flow_bad' = leave out), images/masks linked; prints a summary.
Exit code 0; <out>/changed.txt says 1 if any camera moved or any frame is marked (then the Gaussians are trained again)."""
import sys, os, argparse, numpy as np, cv2, torch, torch.nn.functional as Fn
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument('gs'); ap.add_argument('vin'); ap.add_argument('vout')
ap.add_argument('--fix', type=float, default=1.5); ap.add_argument('--drop', type=float, default=3.0); ap.add_argument('--rounds', type=int, default=4); a = ap.parse_args()
dev = 'cuda'
raw = open(a.gs, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(nm)); c = {n: i for i, n in enumerate(nm)}; g = lambda k: torch.tensor(X[:, [c[x] for x in k]].copy(), device=dev)
nr = len([n for n in nm if n.startswith('f_rest')]) // 3; deg = int(np.sqrt(nr + 1)) - 1
means = g(['x', 'y', 'z']); sc = torch.exp(g(['scale_0', 'scale_1', 'scale_2'])); q = Fn.normalize(g(['rot_0', 'rot_1', 'rot_2', 'rot_3']), dim=-1); op = torch.sigmoid(g(['opacity'])[:, 0])
dc = g(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]; rest = g([f'f_rest_{j}' for j in range(3 * nr)]).view(-1, 3, nr).transpose(1, 2); col = torch.cat([dc, rest], 1)
Vz = dict(np.load(f'{a.vin}/views.npz')); VM, K, fids = Vz['viewmat'].copy(), Vz['K'], Vz['full_idx']; H, W = int(Vz['H']), int(Vz['W'])
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def render(vm, k):
    with torch.no_grad():
        out, al, _ = rasterization(means, q, sc, op, col, torch.tensor(vm, device=dev, dtype=torch.float32)[None], torch.tensor(k, device=dev, dtype=torch.float32)[None], W, H, sh_degree=deg, render_mode='RGB+ED')
    rgb = (out[0, ..., :3] + (1 - al[0])).clamp(0, 1).cpu().numpy(); return (rgb[..., ::-1] * 255).astype(np.uint8), out[0, ..., 3].cpu().numpy(), al[0, ..., 0].cpu().numpy()
def flow(im, m, vm, k):                                                          # photo -> render flow on textured pixels inside the mask
    r, d, al = render(vm, k); ga, gb = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    s_ = ga[m].mean() / max(gb[m].mean(), 1); gb = np.clip(gb * s_, 0, 255).astype(np.uint8)
    fl = dis.calc(ga, gb, None); tex = cv2.Laplacian(cv2.GaussianBlur(ga, (0, 0), 1.5), cv2.CV_32F); tm = m & (np.abs(tex) > 2)
    return fl, tm, d, al
def err(fl, tm): return float(np.median(np.linalg.norm(fl[tm], axis=1))) if tm.sum() >= 500 else np.nan
def pnp(fl, tm, d, al, vm, k):                                                   # photo pixel x <-> render pixel x + flow (3D from the render depth)
    yy, xx = np.nonzero(tm); f_ = fl[yy, xx]; xr, yr = np.round(xx + f_[:, 0]).astype(int), np.round(yy + f_[:, 1]).astype(int)
    ok = (xr >= 0) & (xr < W) & (yr >= 0) & (yr < H); xx, yy, xr, yr = xx[ok], yy[ok], xr[ok], yr[ok]
    ok = al[yr, xr] > 0.95; xx, yy, xr, yr = xx[ok], yy[ok], xr[ok], yr[ok]
    if len(xx) < 200: return None
    sel = np.random.default_rng(0).choice(len(xx), min(len(xx), 20000), replace=False); xx, yy, xr, yr = xx[sel], yy[sel], xr[sel], yr[sel]
    z = d[yr, xr] / al[yr, xr]; Pc = np.linalg.inv(k) @ np.stack([xr + 0.5, yr + 0.5, np.ones_like(xr)]).astype(float) * z
    Pw = (np.linalg.inv(vm) @ np.vstack([Pc, np.ones(len(z))]))[:3].T
    rv, _ = cv2.Rodrigues(vm[:3, :3]); tv = vm[:3, 3].reshape(3, 1).copy()
    ok, rv, tv, inl = cv2.solvePnPRansac(Pw, np.stack([xx + 0.5, yy + 0.5], 1).astype(float), k, None, rv, tv, useExtrinsicGuess=True, reprojectionError=2.0, iterationsCount=200, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inl is None or len(inl) < 100: return None
    v2 = np.eye(4); v2[:3, :3] = cv2.Rodrigues(rv)[0]; v2[:3, 3] = tv[:, 0]; return v2
sift = cv2.SIFT_create(4000); IM, MK, E0 = {}, {}, np.full(len(fids), np.nan)
def load(j):
    if j not in IM:
        f = fids[j]; im = cv2.imread(f'{a.vin}/images/{f:06d}.jpg'); mk = cv2.imread(f'{a.vin}/masks/{f:06d}.png', 0)
        IM[j], MK[j] = im, (None if mk is None else mk > 127)
    return IM[j], MK[j]
for j in range(len(fids)):                                                       # 1) how far off is each frame now
    im, mk = load(j)
    if im is None or mk is None: continue
    m = cv2.erode(mk.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0; fl, tm, _, _ = flow(im, m, VM[j].astype(float), K[j].astype(float)); E0[j] = err(fl, tm)
good = np.nonzero(E0 <= a.fix + 0.5)[0]; ctr = np.array([np.linalg.inv(v)[:3, 3] for v in VM]); fwd = np.array([v[2, :3] for v in VM])
def feat(j):                                                                     # whole photo: the table and the room carry texture a plain object lacks
    im, _ = load(j); return sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
FT = {}; bf = cv2.BFMatcher()
def rel_rot(i, j):                                                               # rotation of frame j relative to frame i from the photos (essential matrix)
    for x in (i, j):
        if x not in FT: FT[x] = feat(x)
    (ki, di), (kj, dj) = FT[i], FT[j]
    if di is None or dj is None: return None
    mt = [m_[0] for m_ in bf.knnMatch(di, dj, k=2) if len(m_) == 2 and m_[0].distance < 0.75 * m_[1].distance]
    if len(mt) < 80: return None
    na = cv2.undistortPoints(np.float64([ki[m_.queryIdx].pt for m_ in mt])[:, None], K[i].astype(float), None)[:, 0]; nb = cv2.undistortPoints(np.float64([kj[m_.trainIdx].pt for m_ in mt])[:, None], K[j].astype(float), None)[:, 0]
    E, inl = cv2.findEssentialMat(na, nb, np.eye(3), cv2.RANSAC, 0.999, 1e-3)
    if E is None or E.shape != (3, 3) or inl.sum() < 60: return None
    n_, R, t, _ = cv2.recoverPose(E, na, nb, np.eye(3), mask=inl)
    return (R, int(n_)) if n_ >= 60 else None
def sift_pnp(j):                                                                 # 2) a frame far off: its rotation from well-registered neighbours (photo to photo), centre kept
    near = sorted([i for i in good if i != j], key=lambda i: -fwd[i] @ fwd[j])[:3]; Rs = []
    for i in near:
        r_ = rel_rot(i, j)
        if r_ is not None: Rs.append((r_[0] @ VM[i][:3, :3].astype(float), r_[1]))
    if not Rs: return None
    q_ = np.array([cv2.Rodrigues(R)[0][:, 0] for R, _ in Rs]); w_ = np.array([n for _, n in Rs], float)
    if len(q_) > 1 and np.max(np.linalg.norm(q_ - np.median(q_, 0), axis=1)) > np.radians(1.0): q_, w_ = q_[np.argsort(np.linalg.norm(q_ - np.median(q_, 0), axis=1))[:max(1, len(q_) // 2 + 1)]], None
    R = cv2.Rodrigues((q_ * (w_[:, None] if w_ is not None else 1)).sum(0) / (w_.sum() if w_ is not None else len(q_)))[0]   # neighbours agreeing (rotation vectors average fine within a few degrees)
    cj = np.linalg.inv(VM[j].astype(float))[:3, 3]; v2 = np.eye(4); v2[:3, :3] = R; v2[:3, 3] = -R @ cj; return v2
E1, moved, how = E0.copy(), np.zeros(len(fids)), np.zeros(len(fids), int)
for j in range(len(fids)):
    if not E0[j] > a.fix: continue
    im, mk = load(j); m = cv2.erode(mk.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0; vm = VM[j].astype(float); k = K[j].astype(float); best = (E0[j], vm, 0)
    v2 = sift_pnp(j) if E0[j] > a.drop else None
    if v2 is not None:
        e2 = err(*flow(im, m, v2, k)[:2])
        if e2 < best[0]: best = (e2, v2, 1)
    fl, tm, d, al = flow(im, m, best[1], k)
    for _ in range(a.rounds):                                                    # 3) the last px: dense flow -> PnP
        if best[0] <= a.fix: break
        v3 = pnp(fl, tm, d, al, best[1], k)
        if v3 is None: break
        fl3, tm3, d3, al3 = flow(im, m, v3, k); e3 = err(fl3, tm3)
        if not e3 < best[0] - 0.05: break
        best = (e3, v3, best[2] | 2); fl, tm, d, al = fl3, tm3, d3, al3
    E1[j] = best[0]; how[j] = best[2]; moved[j] = np.linalg.norm(np.linalg.inv(best[1])[:3, 3] - np.linalg.inv(vm)[:3, 3]) * 1000; VM[j] = best[1]
bad = ~(E1 <= a.drop) & ~Vz['holdout'].astype(bool)                              # nan (too little texture to tell) is kept
os.makedirs(a.vout, exist_ok=True); Vz['viewmat'] = VM.astype(Vz['viewmat'].dtype); Vz['flow_px'] = E1; Vz['flow_bad'] = bad; np.savez(f'{a.vout}/views.npz', **Vz)
for d_ in ('images', 'masks'):
    if not os.path.exists(f'{a.vout}/{d_}'): os.symlink(os.path.realpath(f'{a.vin}/{d_}'), f'{a.vout}/{d_}')
tr = ~Vz['holdout'].astype(bool); fx = (moved > 0) & tr
print(f'[flow-reg] {len(good)} frames within {a.fix + 0.5} px as reference; SIFT {int((how & 1).sum())}, flow {int((how & 2).sum())} cameras solved again', flush=True)
print(f'[flow-reg] training frames: misregistration median {np.nanmedian(E0[tr]):.2f} -> {np.nanmedian(E1[tr]):.2f} px, over {a.drop} px {int((E0[tr] > a.drop).sum())} -> {int((E1[tr] > a.drop).sum())} '
      f'(left out); {int(fx.sum())} cameras solved again (move mm median {np.median(moved[fx]) if fx.any() else 0:.1f}); hold-out {np.nanmedian(E0[~tr]):.2f} -> {np.nanmedian(E1[~tr]):.2f} px', flush=True)
if bad.any(): print(f'[flow-reg] left out: {[int(f) for f in fids[bad]]}', flush=True)
open(f'{a.vout}/changed.txt', 'w').write('1' if (fx.any() or bad.any()) else '0')
