"""Appearance layer for any object: 3D Gaussian Splatting of the object only (frames inside the object mask, random
background each step so everything outside the mask stays empty), initialised from the scene Gaussians, cameras = the
refined reconstruction cameras. Hold-out views (frame_select.json) are never trained on and are scored (masked PSNR,
per-view gain like tex_eval) so the splat can be compared with the textured mesh. Output: standard 3DGS .ply in the scene
frame + metres transform (pose_scale.json) for placing it on the simulated object.
Usage: object_gs.py <scene> [--steps 15000] [--res 0.5] [--sh 3]     (env da3: gsplat)"""
import os, json, argparse, math, time, numpy as np, torch, torch.nn.functional as Fn, cv2
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('--steps', type=int, default=15000); ap.add_argument('--target-psnr', type=float, default=0, help='train on past --steps until the hold-out PSNR reaches this (0 = fixed --steps)'); ap.add_argument('--max-steps', type=int, default=60000); ap.add_argument('--extend', type=int, default=5000); ap.add_argument('--min-gain', type=float, default=0.1); ap.add_argument('--res', type=float, default=0.5)
ap.add_argument('--sh', type=int, default=3); ap.add_argument('--views', default=None, help='views dir from make_views.py (unified cameras, far + close frames); replaces the reconstruction cameras'); ap.add_argument('--densify', type=int, default=1); ap.add_argument('--lr-geo', type=float, default=1.0); ap.add_argument('--init-ply', default=None, help='start from an existing 3DGS ply (scene frame), e.g. a generated asset'); ap.add_argument('--init-mesh', default=None, help='textured mesh (scene frame): init from surface samples'); ap.add_argument('--n-init', type=int, default=200000); ap.add_argument('--pose-opt', type=int, default=1); ap.add_argument('--plain', type=int, default=0); ap.add_argument('--mcmc', type=int, default=0); ap.add_argument('--cap', type=int, default=1000000); ap.add_argument('--expo', type=int, default=1); ap.add_argument('--grow', type=float, default=0.0008); ap.add_argument('--min-iou', type=float, default=0.85); ap.add_argument('--out', default=None); ap.add_argument('--band-px', type=int, default=0, help='ignore a band of this many px (at full res) inside the mask edge: background/shadow leaking into the silhouette is not baked onto the object'); ap.add_argument('--aniso-max', type=float, default=0, help='penalise Gaussians whose longest/middle axis ratio exceeds this (needles, streaks); 0 = off'); ap.add_argument('--w-aniso', type=float, default=0.05); ap.add_argument('--ssim', type=float, default=0.0, help='SSIM weight with --plain'); ap.add_argument('--ho-refine', type=int, default=0, help='after training, refine the hold-out cameras for this many steps with the Gaussians frozen (needs --pose-opt 1)'); ap.add_argument('--whole-first', type=int, default=0, help='train this many steps on whole-object frames only, then register the cut-off frames (close-ups) photometrically with the Gaussians frozen, then train on all'); ap.add_argument('--reg-steps', type=int, default=1500); ap.add_argument('--anchor', default=None, help='fitted mesh (same frame): Gaussians are kept on its surface (no floaters, nothing inside or in front of faces)'); ap.add_argument('--anchor-mm', type=float, default=1.0); ap.add_argument('--save-views', default=None, help='write a views dir (as make_views.py) with the refined cameras of all views')
ap.add_argument('--reg-at', default='', help='also re-register every training frame (Gaussians frozen, one frame at a time) at these iterations, e.g. 15000')
ap.add_argument('--reg-view-steps', type=int, default=200, help='steps per frame of a registration round (own optimiser, decaying step, coarse to fine)'); ap.add_argument('--reg-res', type=float, default=0.5)
ap.add_argument('--drop-k', type=float, default=3.0, help='after a registration round, frames whose error stays above median + k MAD are left out of training (wrong mask, blur); 0 = keep all')
ap.add_argument('--sharp', type=float, default=0.0, help='weight training frames by their sharpness against the frames shot from near the same place (a shaken / motion-blurred frame pulls every Gaussian it sees towards blur): sampled in proportion to (sharpness / neighbours median)^2, left out below this ratio (0 = off)')
ap.add_argument('--reg-tol', type=float, default=0.0, help='at each --reg-at iteration, repeat the registration round until the median camera move is below this (mm); 0 = one round')
ap.add_argument('--reg-max', type=int, default=4, help='most registration rounds at one --reg-at iteration (with --reg-tol)')
ap.add_argument('--split-px', type=float, default=0.0, help='a Gaussian whose longest axis exceeds this many pixels of the sharpest frames (10%% finest pixel footprint at the object) is split, not cloned, when its gradient is high: the size limit follows the capture resolution, not the object size (0 = gsplat default, 1%% of the scene scale)')
ap.add_argument('--edge-cap', type=int, default=1, help='no splat reaches (2 sigma) onto what the frame\'s mask surely calls background (no band past the outline)'); ap.add_argument('--edge-cap-px', type=int, default=4, help='mask edge band not judged (px at training resolution)'); ap.add_argument('--pose-lr-end', type=float, default=0.01, help='camera step at the end of training, relative to the start (decays exponentially)'); a = ap.parse_args(); dev = 'cuda'
log = lambda *s: print('[objgs]', *s, flush=True); REC = f'{a.scene}/s8c_recon/iter_0'; torch.manual_seed(0)
if a.views:                                                                   # unified metric cameras, far + close frames, mesh-silhouette masks
    Vz = np.load(f'{a.views}/views.npz'); VM = Vz['viewmat']; fids = Vz['full_idx']; h, w = int(Vz['H']), int(Vz['W']); Kd = Vz['K']
    paths = [f'{a.views}/images/{f:06d}.jpg' for f in fids]; mpaths = [f'{a.views}/masks/{f:06d}.png' for f in fids]
    use = np.ones(len(paths), bool); is_ho = Vz['holdout'].astype(bool); is_whole = Vz['whole'].astype(bool) if 'whole' in Vz else np.ones(len(paths), bool)
else:
    G = np.load(f'{REC}/gaussians_final_mp.npz'); VM, Kd, (h, w) = G['viewmats'], G['Kda'], G['da_hw']; paths = [str(p) for p in G['paths']]; mpaths = [f'{REC}/masks_dense/{i:04d}.png' for i in range(len(paths))]
    use = G['view_iou'] >= a.min_iou if 'view_iou' in G.files else np.ones(len(paths), bool)
    sel = f'{a.scene}/frame_select.json'; hold = {f'frame_{k + 1:04d}.png' for k in json.load(open(sel))['holdout']} if os.path.exists(sel) else set()
    is_ho = np.array([os.path.basename(p) in hold for p in paths]) if hold else (np.arange(len(paths)) % 4 == 0)
is_whole = is_whole if 'is_whole' in dir() else np.ones(len(paths), bool)
tr = np.nonzero(use & ~is_ho)[0]; ho = np.nonzero(use & is_ho)[0]; log(f'{len(tr)} training views, {len(ho)} hold-out views')
def load(i):
    im = cv2.cvtColor(cv2.imread(paths[i]), cv2.COLOR_BGR2RGB); H0, W0 = im.shape[:2]; W1, H1 = int(W0 * a.res), int(H0 * a.res)
    im = cv2.resize(im, (W1, H1), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    mk = cv2.resize(cv2.imread(mpaths[i], 0), (W1, H1), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    if a.band_px:                                                             # weight: 1 inside the eroded mask and outside the mask, 0 in the edge band
        r_ = max(1, int(round(a.band_px * a.res))); er = cv2.erode((mk > 0.5).astype(np.uint8), np.ones((2 * r_ + 1,) * 2, np.uint8)).astype(np.float32)
        mk = np.stack([mk, np.maximum(er, (mk < 0.5).astype(np.float32))], -1)
    else: mk = np.stack([mk, np.ones_like(mk)], -1)
    wp = os.path.join(os.path.dirname(os.path.dirname(mpaths[i])), 'weights', os.path.basename(mpaths[i]))   # views/weights: pieces the mask left out (make_views.py)
    if os.path.exists(wp): mk[..., 1] *= cv2.resize(cv2.imread(wp, 0), (W1, H1), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255
    K = Kd[i] * np.array([[W1 / w], [H1 / h], [1]]); return torch.tensor(im, device=dev).half(), torch.tensor(mk, device=dev).half(), torch.tensor(K, device=dev, dtype=torch.float32)   # half precision: all frames fit on the GPU
data = {i: load(i) for i in np.r_[tr, ho]}; H1, W1 = data[tr[0]][0].shape[:2]
sw = {}                                                                         # sampling weight per training frame (--sharp)
if a.sharp > 0 and len(tr) >= 8:
    lv = {}
    for i in tr:
        im_, mk_ = data[i][0].float().mean(-1), data[i][1][..., 0].float() > 0.5
        mk_ = -Fn.max_pool2d(-mk_.float()[None, None], 15, 1, 7)[0, 0] > 0.5      # eroded: no silhouette edge
        lp = Fn.conv2d(im_[None, None], torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=dev, dtype=torch.float32)[None, None], padding=1)[0, 0]
        lv[int(i)] = float(lp[mk_].var()) if mk_.sum() > 500 else np.nan
    Cc = {int(i): -VM[i][:3, :3].T @ VM[i][:3, 3] for i in tr}; ids = [k for k in lv if np.isfinite(lv[k])]; P_ = np.array([Cc[k] for k in ids])
    nk = min(8, len(ids)); rat = []
    for j, k in enumerate(ids):                                                  # the same view distance and side: the same texture scale
        nb = np.argsort(np.linalg.norm(P_ - P_[j], axis=1))[:nk]; r_ = lv[k] / max(np.median([lv[ids[q]] for q in nb]), 1e-12); rat.append(r_)
        sw[k] = 0.0 if r_ < a.sharp else min(r_, 1.0) ** 2
    out_ = [k for k in ids if sw[k] == 0]                                     # weight 0: never trained on, still registered (views_r keeps every frame)
    log(f'sharpness vs neighbours: ratio median {np.median(rat):.2f}, 10% {np.percentile(rat, 10):.2f}; {len(out_)} blurred frames left out (< {a.sharp}): {sorted(int(fids[k]) if a.views else k for k in out_)}')
def pick():
    w_ = np.array([sw.get(int(j), 1.0) for j in tr]); return int(tr[np.random.choice(len(tr), p=w_ / w_.sum())]) if sw else int(tr[np.random.randint(len(tr))])
VMt = {i: torch.tensor(VM[i], device=dev, dtype=torch.float32) for i in data}
nsh = (a.sh + 1) ** 2
if a.init_ply:                                                                # start from a generated / earlier splat
    raw = open(a.init_ply, 'rb').read(); hdr_, body_ = raw.split(b'end_header\n', 1); nm_ = [l.split()[-1].decode() for l in hdr_.split(b'\n') if l.startswith(b'property')]
    Xp = np.frombuffer(body_, np.float32).reshape(-1, len(nm_)); cl = {n: i for i, n in enumerate(nm_)}; g_ = lambda c: Xp[:, [cl[x] for x in c]].copy()
    N = len(Xp); means0 = g_(['x', 'y', 'z']); scales0 = g_(['scale_0', 'scale_1', 'scale_2']); quats0 = g_(['rot_0', 'rot_1', 'rot_2', 'rot_3']); opa0 = g_(['opacity'])[:, 0]
    sh = np.zeros((N, nsh, 3), np.float32); sh[:, 0] = g_(['f_dc_0', 'f_dc_1', 'f_dc_2'])
    log(f'init from {a.init_ply}: {N} Gaussians')
elif a.init_mesh:                                                               # clean start: points on the textured mesh surface, small isotropic 3D Gaussians
    import trimesh
    sc_ = trimesh.load(a.init_mesh); mm_ = sc_.to_geometry() if hasattr(sc_, 'to_geometry') else sc_
    pts, fi = trimesh.sample.sample_surface_even(mm_, a.n_init) if False else trimesh.sample.sample_surface(mm_, a.n_init)
    col = np.full((len(pts), 3), 0.7, np.float32)
    try:
        bc = trimesh.triangles.points_to_barycentric(mm_.triangles[fi], pts); uvf = mm_.visual.uv[mm_.faces[fi]]; uvp = (uvf * bc[:, :, None]).sum(1)
        tex = np.asarray(mm_.visual.material.baseColorTexture.convert('RGB')).astype(np.float32) / 255; th_, tw_ = tex.shape[:2]
        col = tex[np.clip(((1 - uvp[:, 1] % 1) * th_).astype(int), 0, th_ - 1), np.clip((uvp[:, 0] % 1 * tw_).astype(int), 0, tw_ - 1)]
    except Exception as e: log('no texture colours for init:', e)
    N = len(pts); means0 = pts.astype(np.float32); d0 = np.sqrt(mm_.area / N)
    scales0 = np.full((N, 3), np.log(d0 * 0.7), np.float32); quats0 = np.tile(np.array([1, 0, 0, 0], np.float32), (N, 1)); opa0 = np.full(N, 2.0, np.float32)
    sh = np.zeros((N, nsh, 3), np.float32); sh[:, 0] = (col - 0.5) / 0.28209479
    log(f'init from mesh surface: {N} Gaussians, spacing {d0 * 1000 / 1.2:.2f} mm')
else:                                                                         # scene Gaussians from the camera-refinement run
    N = len(G['means']); means0, scales0, quats0, opa0 = G['means'], G['scales'], G['quats'], G['opacities']
    sh = np.zeros((N, nsh, 3), np.float32); sh[:, :1] = G['sh0']; k_ = min(G['shN'].shape[1], nsh - 1); sh[:, 1:1 + k_] = G['shN'][:, :k_]
if a.anchor:                                                                     # unsigned distance to the fitted surface on a 1 mm grid (+ its gradient), sampled on the GPU
    import trimesh as _tm
    from scipy.spatial import cKDTree as _KD
    _m = _tm.load(a.anchor, force='mesh'); _vx = 0.001; _lo = _m.bounds[0] - 0.01; _hi = _m.bounds[1] + 0.01; _n = np.ceil((_hi - _lo) / _vx).astype(int) + 1
    _S = _m.sample(int(_m.area / (0.0005 ** 2))); _g = np.stack(np.meshgrid(*[_lo[i] + _vx * np.arange(_n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    _d = _KD(_S).query(_g, workers=-1)[0].reshape(_n).astype(np.float32); _gr = np.stack(np.gradient(_d, _vx), 0).astype(np.float32)
    ADF = torch.tensor(_d.transpose(2, 1, 0)[None, None], device=dev); AGR = torch.tensor(_gr.transpose(0, 3, 2, 1)[None], device=dev); ALO, AHI = torch.tensor(_lo, device=dev, dtype=torch.float32), torch.tensor(_lo + _vx * (_n - 1), device=dev, dtype=torch.float32)
    def anchor_sample(P):
        g_ = ((P - ALO) / (AHI - ALO) * 2 - 1).view(1, -1, 1, 1, 3); d_ = Fn.grid_sample(ADF, g_, align_corners=True, padding_mode='border').view(-1)
        gr_ = Fn.grid_sample(AGR, g_, align_corners=True, padding_mode='border').view(3, -1).T; return d_, gr_
    log(f'anchor: {a.anchor}, distance grid {tuple(_n)} at 1 mm, tolerance {a.anchor_mm} mm')
params = torch.nn.ParameterDict({'means': torch.nn.Parameter(torch.tensor(means0, device=dev, dtype=torch.float32)),
    'scales': torch.nn.Parameter(torch.tensor(scales0, device=dev, dtype=torch.float32)), 'quats': torch.nn.Parameter(torch.tensor(quats0, device=dev, dtype=torch.float32)),
    'opacities': torch.nn.Parameter(torch.tensor(opa0, device=dev, dtype=torch.float32)),
    'sh0': torch.nn.Parameter(torch.tensor(sh[:, :1], device=dev)), 'shN': torch.nn.Parameter(torch.tensor(sh[:, 1:], device=dev))})
ext = float(np.linalg.norm(np.asarray(means0).std(0))) * 2
lrs = {'means': 1.6e-4 * ext, 'scales': 5e-3, 'quats': 1e-3, 'opacities': 5e-2, 'sh0': 2.5e-3, 'shN': 2.5e-3 / 20}
lrs.update({k: lrs[k] * a.lr_geo for k in ('means', 'scales', 'quats', 'opacities')})
opts = {k: torch.optim.Adam([{'params': params[k], 'lr': lrs[k], 'name': k}], eps=1e-15) for k in params}
g3d = 0.01
if a.split_px > 0:                                                               # pixel footprint at the object centre in the training frames (training res)
    cen_ = np.asarray(means0).mean(0); fp_ = [np.linalg.norm(VM[i][:3, :3] @ cen_ + VM[i][:3, 3]) / float(data[i][2][0, 0]) for i in tr]
    px_mm = float(np.percentile(fp_, 10)); g3d = a.split_px * px_mm / ext
    log(f'split size: {a.split_px} px of the sharpest frames = {a.split_px * px_mm * 1000:.2f} mm (pixel {px_mm * 1000:.3f} mm; scene scale {ext * 1000:.0f} mm, default 1% = {ext * 10:.2f} mm)')
strategy = MCMCStrategy(cap_max=a.cap, refine_start_iter=500, refine_stop_iter=int(a.steps * 0.8), refine_every=100, verbose=False) if a.mcmc else DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(a.steps * 0.6) if a.densify else 0, refine_every=100, reset_every=100000, grow_grad2d=a.grow, grow_scale3d=g3d, prune_opa=0.02, verbose=False); strategy.check_sanity(params, opts); state = strategy.initialize_state() if a.mcmc else strategy.initialize_state(scene_scale=ext)
vid = {int(i): j for j, i in enumerate(sorted(data))}; dpose = torch.zeros(len(vid), 6, device=dev, requires_grad=True)   # per-view rotation (axis-angle) + translation
class RowAdam:                                                                   # Adam on ONE row (the frame of this step): a plain Adam over the whole table keeps moving
    def __init__(s, p, lr, b1=0.9, b2=0.999, eps=1e-12):                          # every other frame by its stale momentum (the cameras random-walk by several px)
        s.p, s.lr, s.b1, s.b2, s.eps = p, lr, b1, b2, eps; s.m = torch.zeros_like(p); s.v = torch.zeros_like(p); s.t = torch.zeros(len(p), device=p.device)
    def step(s, r, lr=None):
        if s.p.grad is None: return
        with torch.no_grad():
            g = s.p.grad[r]; s.t[r] += 1; s.m[r] = s.b1 * s.m[r] + (1 - s.b1) * g; s.v[r] = s.b2 * s.v[r] + (1 - s.b2) * g * g
            mh = s.m[r] / (1 - s.b1 ** s.t[r]); vh = s.v[r] / (1 - s.b2 ** s.t[r]); s.p[r] -= (s.lr if lr is None else lr) * mh / (vh.sqrt() + s.eps)
    def reset(s, r): s.m[r] = 0; s.v[r] = 0; s.t[r] = 0
    def zero(s): s.p.grad = None
popt = RowAdam(dpose, 1e-4)
expo = torch.zeros(len(vid), 6, device=dev, requires_grad=True); eopt = RowAdam(expo, 1e-3)   # per-view gain (log) + offset: auto-exposure / white balance changes between frames   # per-view gain (log) + offset: auto-exposure / white balance changes between frames
trset = set(tr.tolist()); refine_ho = False; last_mv = 0.0
def posed(i, v=None):
    if v is None:
        if not a.pose_opt or (i not in trset and not refine_ho): return VMt[i]
        v = dpose[vid[int(i)]]
    th = v[:3].norm() + 1e-12; k = v[:3] / th; z = torch.zeros((), device=dev)
    Kx = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])])
    Rd = torch.eye(3, device=dev) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx
    T = torch.eye(4, device=dev); T = T.clone(); T[:3, :3] = Rd; T[:3, 3] = v[3:]; return T @ VMt[i]
def render(i, bg, deg=None):
    im, mk, K = data[i]; im, mk = im.float(), mk.float(); colors = torch.cat([params['sh0'], params['shN']], 1)
    out, alpha, info = rasterization(params['means'], Fn.normalize(params['quats'], dim=-1), torch.exp(params['scales']), torch.sigmoid(params['opacities']), colors,
                                     posed(i)[None], K[None], W1, H1, sh_degree=a.sh if deg is None else deg, packed=False)
    out, alpha = out.reshape(H1, W1, 3), alpha.reshape(H1, W1, 1)
    return out + (1 - alpha) * bg, alpha, info
def ssim(x, y):
    C1, C2 = 0.01 ** 2, 0.03 ** 2; x = x.permute(2, 0, 1)[None]; y = y.permute(2, 0, 1)[None]; f = lambda t: Fn.avg_pool2d(t, 11, 1, 5)
    mx, my = f(x), f(y); sx, sy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sx + sy + C2))).mean()
def register_cutoff():                                                         # photometric camera registration of cut-off frames, Gaussians frozen, coarse to fine
    cut = [int(i) for i in tr_all if not is_whole[i]]
    if not cut: return
    ropt = torch.optim.Adam([dpose, expo], lr=3e-4)
    for r_ in range(a.reg_steps):
        i = cut[np.random.randint(len(cut))]; im, mk, K = data[i]; im, mk = im.float(), mk[..., :1].float(); bg = torch.ones(3, device=dev)
        out, alpha, _ = render(i, bg); e_ = expo[vid[i]]; out = (out * torch.exp(e_[:3]) + e_[3:]) * alpha + bg * (1 - alpha); gt = im * mk + bg * (1 - mk)
        k_ = 17 if r_ < a.reg_steps // 3 else (7 if r_ < 2 * a.reg_steps // 3 else 1)
        bl = lambda x: Fn.avg_pool2d(x.permute(2, 0, 1)[None], k_, 1, k_ // 2)[0] if k_ > 1 else x
        loss = (bl(out) - bl(gt)).abs().mean(); loss.backward(); ropt.step(); ropt.zero_grad(set_to_none=True)
        for o in opts.values(): o.zero_grad(set_to_none=True)
    with torch.no_grad(): mv = [float(dpose[vid[i]][3:].norm()) * 1000 for i in cut]
    log(f'registered {len(cut)} cut-off frames photometrically: camera move mm median {np.median(mv):.1f}, max {np.max(mv):.1f}')
def register(views, nsteps, what):                                              # each frame on its own against the frozen Gaussians: own Adam, step decaying 100x,
    rs = a.reg_res; Wr, Hr = int(W1 * rs), int(H1 * rs); err = {}; mv = []            # coarse to fine (blurred images first), silhouette and colour
    for i in views:
        i = int(i); r = vid[i]; im, mk, K = data[i]; im = Fn.interpolate(im.float().permute(2, 0, 1)[None], (Hr, Wr), mode='area')[0].permute(1, 2, 0)
        mk = Fn.interpolate(mk[..., :1].float().permute(2, 0, 1)[None], (Hr, Wr), mode='area')[0].permute(1, 2, 0); Kr = K * torch.tensor([[rs], [rs], [1]], device=dev)
        pv = dpose[r].detach().clone().requires_grad_(True); pe = expo[r].detach().clone().requires_grad_(True); ro = torch.optim.Adam([pv, pe], lr=1e-3); gt = im * mk + (1 - mk)
        colors = torch.cat([params['sh0'], params['shN']], 1).detach(); G_ = [params['means'].detach(), Fn.normalize(params['quats'].detach(), dim=-1), torch.exp(params['scales'].detach()), torch.sigmoid(params['opacities'].detach())]
        for s_ in range(nsteps):
            for pg in ro.param_groups: pg['lr'] = 1e-3 * (0.01 ** (s_ / nsteps))
            out, al, _ = rasterization(*G_, colors, posed(i, pv)[None], Kr[None], Wr, Hr, sh_degree=a.sh, packed=False); out, al = out[0], al[0]
            out = (out * torch.exp(pe[:3]) + pe[3:]) * al + (1 - al); k_ = 21 if s_ < nsteps // 3 else (9 if s_ < 2 * nsteps // 3 else 1)
            bl = lambda x: Fn.avg_pool2d(x.permute(2, 0, 1)[None], k_, 1, k_ // 2)[0] if k_ > 1 else x.permute(2, 0, 1)
            loss = (bl(out) - bl(gt)).abs().mean() + 0.5 * (bl(al) - bl(mk)).abs().mean(); ro.zero_grad(); loss.backward(); ro.step()
        with torch.no_grad():
            mv.append(float((pv[3:] - dpose[r][3:]).norm()) * 1000); dpose[r] = pv.detach(); expo[r] = pe.detach(); popt.reset(r); eopt.reset(r); err[i] = float(loss)
    log(f'{what}: {len(views)} frames registered one at a time ({nsteps} steps each): camera move mm median {np.median(mv):.2f}, max {np.max(mv):.2f}')
    global last_mv; last_mv = float(np.median(mv)); return err
def drop_bad(err):                                                               # frames the frozen Gaussians cannot explain even after registration
    global tr
    if a.drop_k <= 0 or len(err) < 8: return
    bad = set()
    for grp in (True, False):                                                    # whole-object frames and close-ups apart (a close-up shows more detail: more error)
        it = {i: v for i, v in err.items() if bool(is_whole[i]) == grp}
        if len(it) < 8: continue
        e = np.array(list(it.values())); md = np.median(e); mad = np.median(np.abs(e - md)) * 1.4826 + 1e-9; bad |= {i for i, v in it.items() if v > md + a.drop_k * mad}
    nm_ = lambda i: int(fids[i]) if a.views else int(i)
    if bad: tr = np.array([i for i in tr if int(i) not in bad]); log(f'left out of training: {len(bad)} frames (error > median + {a.drop_k} MAD): {sorted(nm_(i) for i in bad)}')
REG_AT = {int(x) for x in a.reg_at.split(',') if x.strip()}
tr_all = tr.copy()
if a.whole_first: tr = np.array([i for i in tr_all if is_whole[i]]); log(f'phase 1: {len(tr)} whole-object frames for {a.whole_first} steps')
def ho_psnr():                                                                  # masked PSNR of the hold-out views (as scored at the end, cameras not refined)
    ps_ = []
    with torch.no_grad():
        for i in ho:
            im, mk, K = data[i]; im, mk = im.float(), mk.float(); out, alpha, _ = render(i, torch.ones(3, device=dev)); m = (mk[..., 0] > 0.5)
            g = (im[m].mean(0) / out[m].mean(0).clamp(min=1e-3)); ps_.append(float(-10 * torch.log10(((out * g - im)[m] ** 2).mean())))
    return float(np.mean(ps_)) if ps_ else 0.0
t0 = time.time(); it_ = -1; steps_to = a.steps; last_ps = -1e9
while it_ + 1 < steps_to:                                                         # --steps, then on in --extend chunks while the hold-out PSNR is below --target-psnr
    it_ += 1                                                                      # and still rising by --min-gain, up to --max-steps
    if a.whole_first and it_ == a.whole_first:
        tr = tr_all; err = register(tr, a.reg_view_steps, 'phase 2: whole-object frames re-registered, close-ups registered') if a.pose_opt else {}; drop_bad(err); log(f'phase 2: {len(tr)} training frames')
    if a.pose_opt and it_ in REG_AT:                                               # rounds until the cameras stop moving (--reg-tol): a frame still moving
        for k_ in range(a.reg_max if a.reg_tol > 0 else 1):                         # by mm is not where its photo was taken, and blurs every Gaussian it sees
            drop_bad(register(tr_all, a.reg_view_steps, f'it {it_}: registration round {k_ + 1}'))
            if last_mv < a.reg_tol: break
    i = pick(); im, mk, K = data[i]; im, mk = im.float(), mk.float(); wt = mk[..., 1:2]; mk = mk[..., :1]; bg = torch.rand(3, device=dev)   # random every step: a white (or any) Gaussian outside the mask must cost something (a fixed white background let white spill and ghosts through for free)
    out, alpha, info = render(i, bg, min(a.sh, it_ // 1000)); gt = im * mk + bg * (1 - mk)
    if a.expo: e_ = expo[vid[i]]; out = (out * torch.exp(e_[:3]) + e_[3:]) * alpha + bg * (1 - alpha)
    strategy.step_pre_backward(params, opts, state, it_, info)
    if a.mcmc: pass
    loss = (((out - gt).abs() * wt).sum() / (wt.sum() * 3 + 1) + (a.ssim * (1 - ssim(out * wt + gt * (1 - wt), gt)) if a.ssim else 0)) if a.plain else 0.8 * (out - gt).abs().mean() + 0.2 * (1 - ssim(out, gt)) + 0.1 * (alpha - mk).abs().mean()
    if a.aniso_max:
        ss_ = torch.sort(params['scales'], 1).values; loss = loss + a.w_aniso * torch.relu(ss_[:, 2] - ss_[:, 1].detach() - float(np.log(a.aniso_max))).mean()
    if a.mcmc: loss = loss + 0.01 * torch.sigmoid(params['opacities']).mean() + 0.01 * torch.exp(params['scales']).mean() / ext
    loss.backward()
    if a.mcmc: strategy.step_post_backward(params, opts, state, it_, info, lr=lrs['means'])
    else: strategy.step_post_backward(params, opts, state, it_, info, packed=False)
    if a.expo: eopt.step(vid[i]); eopt.zero(); expo.grad = None
    for o in opts.values(): o.step(); o.zero_grad(set_to_none=True)
    if a.anchor:                                                                 # back onto the surface: whatever drifted off the fitted shape
        with torch.no_grad():
            d_, gr_ = anchor_sample(params['means']); far = d_ > a.anchor_mm / 1000
            if far.any(): params['means'][far] -= ((d_[far] - a.anchor_mm / 1000)[:, None] * Fn.normalize(gr_[far], dim=-1))
            mn = params['scales'].min(1); thick = mn.values > np.log(a.anchor_mm / 1000 * 0.7)   # flat splats: the thinnest axis stays below the tolerance
            if thick.any(): params['scales'][thick, mn.indices[thick]] = float(np.log(a.anchor_mm / 1000 * 0.7))
    if a.edge_cap:                                                               # no splat reaches (2 sigma) onto what this frame's mask surely calls background:
        with torch.no_grad():                                                    # a flat splat on a plain face grows past the outline (a white laptop on a white
            r_ = a.edge_cap_px; bgs = (1 - Fn.max_pool2d(mk.permute(2, 0, 1)[None], 2 * r_ + 1, 1, r_)[0, 0]) * (wt[..., 0] > 0.5).float()   # table: a white band). The mask,
            T_ = posed(i); Kc = data[i][2]; w_, x_, y_, z_ = Fn.normalize(params['quats'], dim=-1).unbind(-1)            # not the fitted mesh, is the judge: the AI
            Rm = torch.stack([torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)], -1),   # mesh misses small parts (ports)
                              torch.stack([2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)], -1),   # and must not shrink them. A 3D point
                              torch.stack([2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)], -1)], 1)   # seen on background is outside the
            def onbg(P):                                                         # object whatever hides it (silhouette)
                c_ = P @ T_[:3, :3].T + T_[:3, 3]; z = c_[:, 2].clamp(min=1e-6); u = (Kc[0, 0] * c_[:, 0] / z + Kc[0, 2]).round().long(); v = (Kc[1, 1] * c_[:, 1] / z + Kc[1, 2]).round().long()
                ok = (c_[:, 2] > 1e-3) & (u >= 0) & (u < W1) & (v >= 0) & (v < H1); r = torch.zeros(len(P), dtype=torch.bool, device=dev)
                r[ok] = bgs[v[ok], u[ok]] > 0.5; return r
            for k_ in range(3):
                e_ = 2 * torch.exp(params['scales'][:, k_:k_ + 1]) * Rm[:, :, k_]; ov = onbg(params['means'] + e_) | onbg(params['means'] - e_)
                if ov.any(): params['scales'][ov, k_] += float(np.log(0.9))
    if a.pose_opt and it_ > 300: popt.step(vid[i], 1e-4 * a.pose_lr_end ** min(it_ / max(steps_to, 1), 1.0))   # camera step decays: the cameras settle
    popt.zero()
    if it_ % 1000 == 0: log(f'it {it_} loss {loss.item():.4f} gaussians {len(params["means"])} ({time.time() - t0:.0f} s)')
    if it_ + 1 == steps_to and a.target_psnr > 0 and len(ho):
        p_ = ho_psnr(); grow = p_ < a.target_psnr and p_ - last_ps >= a.min_gain and steps_to < a.max_steps
        log(f'it {it_ + 1}: hold-out PSNR {p_:.2f} dB (target {a.target_psnr}, gain {p_ - last_ps if last_ps > -1e8 else 0:+.2f})' + (f' -> on to {min(steps_to + a.extend, a.max_steps)}' if grow else ' -> stop'))
        if grow: steps_to = min(steps_to + a.extend, a.max_steps)
        last_ps = p_
log(f'trained {steps_to} steps in {time.time() - t0:.0f} s, {len(params["means"])} Gaussians')
if a.pose_opt and a.ho_refine and len(ho):                                    # test-time camera refinement of the hold-out views, Gaussians frozen
    refine_ho = True; register(ho, max(a.reg_view_steps, a.ho_refine // max(len(ho), 1)), 'hold-out cameras refined')   # the same registration as the training frames
if a.save_views:
    os.makedirs(a.save_views, exist_ok=True); Vz0 = dict(np.load(f'{a.views}/views.npz'))
    with torch.no_grad(): VMn = np.stack([posed(int(i)).cpu().numpy() if int(i) in data else VM[int(i)] for i in range(len(VM))])
    Vz0['viewmat'] = VMn.astype(VM.dtype); np.savez(f'{a.save_views}/views.npz', **Vz0)
    for d_ in ('images', 'masks'):
        if not os.path.exists(f'{a.save_views}/{d_}'): os.symlink(os.path.abspath(f'{a.views}/{d_}'), f'{a.save_views}/{d_}')
    mv = [float(np.linalg.norm(np.linalg.inv(VMn[j])[:3, 3] - np.linalg.inv(VM[j])[:3, 3])) * 1000 for j in range(len(VM))]
    log(f'refined views -> {a.save_views}: camera shift mm median {np.median(mv):.1f}, max {np.max(mv):.1f}')
# hold-out score: masked PSNR after a per-view global gain (as tex_eval), white background
ps = []
with torch.no_grad():
    for i in ho:
        im, mk, K = data[i]; im, mk = im.float(), mk.float(); out, alpha, _ = render(i, torch.ones(3, device=dev)); m = (mk[..., 0] > 0.5)
        g = (im[m].mean(0) / out[m].mean(0).clamp(min=1e-3)); e = ((out * g - im)[m] ** 2).mean(); ps.append(float(-10 * torch.log10(e)))
        if len(ps) <= 6: cv2.imwrite(f'{REC}/objgs_ho_{i:04d}.jpg', cv2.cvtColor((torch.cat([im, out.clamp(0, 1)], 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
log(f'hold-out views {len(ps)}  masked PSNR {np.mean(ps):.2f} dB')
with torch.no_grad():
    pt = []
    for i in tr[::4]:
        im, mk, K = data[i]; im, mk = im.float(), mk.float(); o_, _, _ = render(i, torch.ones(3, device=dev)); m = (mk[..., 0] > 0.5); g = (im[m].mean(0) / o_[m].mean(0).clamp(min=1e-3)); pt.append(float(-10 * torch.log10(((o_ * g - im)[m] ** 2).mean())))
log(f'training views {len(pt)}  masked PSNR {np.mean(pt):.2f} dB')
# keep Gaussians inside the object (opaque, inside the masks of most views) and write a standard 3DGS ply
with torch.no_grad():
    P = params['means']; keep = torch.sigmoid(params['opacities']) > 0.02; inside = torch.zeros(len(P), device=dev); seen = torch.zeros(len(P), device=dev)
    for i in tr[::3]:
        im, mk, K = data[i]; im, mk = im.float(), mk.float(); Vi = posed(int(i)); q = P @ Vi[:3, :3].T + Vi[:3, 3]; z = q[:, 2]; u = (q[:, 0] / z * K[0, 0] + K[0, 2]).long(); v = (q[:, 1] / z * K[1, 1] + K[1, 2]).long()
        ok = (z > 0) & (u >= 0) & (u < W1) & (v >= 0) & (v < H1); seen += ok.float(); inside[ok] += (mk[v[ok], u[ok], 0] > 0.5).float()
    keep &= (inside / seen.clamp(min=1)) > 0.8                                    # outline test through the registered cameras
    if a.anchor: keep &= anchor_sample(P)[0] < 2 * a.anchor_mm / 1000
out = a.out or f'{REC}/object_gs.ply'; k = keep.cpu().numpy()
log(f'keep test: opaque {int((torch.sigmoid(params["opacities"]) > 0.02).sum())}, seen>0 {int((seen > 0).sum())}, inside-ratio>0.8 {int(((inside / seen.clamp(min=1)) > 0.8).sum())} of {len(P)}')
torch.save({k_: v.detach().cpu() for k_, v in params.items()}, out.replace('.ply', '_params.pt'))     # all Gaussians, for re-filtering
xyz = params['means'].detach().cpu().numpy()[k]; f_dc = params['sh0'].detach().cpu().numpy()[k].reshape(-1, 3); f_rest = params['shN'].detach().cpu().numpy()[k].transpose(0, 2, 1).reshape(k.sum(), -1)
opa = params['opacities'].detach().cpu().numpy()[k][:, None]; sc = params['scales'].detach().cpu().numpy()[k]; rot = Fn.normalize(params['quats'], dim=-1).detach().cpu().numpy()[k]
names = ['x', 'y', 'z', 'nx', 'ny', 'nz'] + [f'f_dc_{j}' for j in range(3)] + [f'f_rest_{j}' for j in range(f_rest.shape[1])] + ['opacity'] + [f'scale_{j}' for j in range(3)] + [f'rot_{j}' for j in range(4)]
arr = np.concatenate([xyz, np.zeros_like(xyz), f_dc, f_rest, opa, sc, rot], 1).astype(np.float32)
with open(out, 'wb') as f:
    f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(arr) + ''.join(f'property float {n}\n' for n in names) + 'end_header\n').encode()); f.write(arr.tobytes())
json.dump({'gaussians': int(k.sum()), 'holdout_psnr': float(np.mean(ps)), 'holdout_views': len(ps), 'steps': steps_to, 'res': a.res, 'frame': 'scene units, see pose_scale.json'},
          open(out.replace('.ply', '.json'), 'w'), indent=1)
log(f'-> {out}: {k.sum()} Gaussians kept on the object')
