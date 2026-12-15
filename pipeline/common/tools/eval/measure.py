"""residual misregistration per view: DIS flow photo->render (gs.ply, views_r cameras) inside the mask.
global = median flow vector (a camera error), local = |flow - global| median (geometry / distortion)"""
import sys, numpy as np, cv2, torch, torch.nn.functional as Fn
from gsplat import rasterization
wd, gsp = sys.argv[1], sys.argv[2]; vdir = sys.argv[3] if len(sys.argv) > 3 else f'{wd}/views_r'; dev = 'cuda'
raw = open(gsp, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(nm)); c = {n: i for i, n in enumerate(nm)}; g = lambda k: torch.tensor(X[:, [c[x] for x in k]].copy(), device=dev)
nr = len([n for n in nm if n.startswith('f_rest')]) // 3; deg = int(np.sqrt(nr + 1)) - 1
means = g(['x', 'y', 'z']); sc = torch.exp(g(['scale_0', 'scale_1', 'scale_2'])); q = Fn.normalize(g(['rot_0', 'rot_1', 'rot_2', 'rot_3']), dim=-1); op = torch.sigmoid(g(['opacity'])[:, 0])
dc = g(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]; rest = g([f'f_rest_{j}' for j in range(3 * nr)]).view(-1, 3, nr).transpose(1, 2); col = torch.cat([dc, rest], 1)
V = np.load(f'{vdir}/views.npz'); VM, K, fids = V['viewmat'], V['K'], V['full_idx']; H, W = int(V['H']), int(V['W']); ho = V['holdout'].astype(bool); wh = V['whole'].astype(bool)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); rows = []
for j, f in enumerate(fids):
    im = cv2.imread(f'{vdir}/images/{f:06d}.jpg'); mk = cv2.imread(f'{vdir}/masks/{f:06d}.png', 0)
    if im is None or mk is None: continue
    out, al, _ = rasterization(means, q, sc, op, col, torch.tensor(VM[j], device=dev, dtype=torch.float32)[None], torch.tensor(K[j], device=dev, dtype=torch.float32)[None], W, H, sh_degree=deg)
    r = (out[0] + (1 - al[0])).clamp(0, 1).cpu().numpy(); r = (r[..., ::-1] * 255).astype(np.uint8)
    m = cv2.erode((mk > 127).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ga, gb = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    s_ = ga[m].mean() / max(gb[m].mean(), 1); gb = np.clip(gb * s_, 0, 255).astype(np.uint8)
    lv = lambda x: cv2.Laplacian(x.astype(np.float32), cv2.CV_32F)[m].var(); outm = cv2.dilate((mk > 127).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0; spill = float(al[0, ..., 0].cpu().numpy()[outm].sum()) / max(1, (mk > 127).sum()); rows.append((f, ho[j], wh[j], lv(ga), lv(gb), spill)); continue
    fl = dis.calc(ga, gb, None); tex = cv2.Laplacian(cv2.GaussianBlur(ga, (0, 0), 1.5), cv2.CV_32F); tm = m & (np.abs(tex) > 2)   # textured pixels only
    if tm.sum() < 500: continue
    F = fl[tm]; gl = np.median(F, 0); loc = np.median(np.linalg.norm(F - gl, axis=1)); mag = np.median(np.linalg.norm(F, axis=1))
    yy, xx = np.nonzero(tm); A = np.c_[xx, yy, np.ones_like(xx)].astype(float); ok = np.linalg.norm(F - gl, axis=1) < 4 * loc + 3
    co = np.linalg.lstsq(A[ok], F[ok], rcond=None)[0]; aff = np.median(np.linalg.norm(F - A @ co, axis=1)); loc = (loc, aff)
    rows.append((f, ho[j], wh[j], mag, np.linalg.norm(gl), loc[0], loc[1]))
R = np.array([r_[3:] for r_ in rows]); h_ = np.array([r_[1] for r_ in rows]); w_ = np.array([r_[2] for r_ in rows])
for nm_, s_ in (('train whole', ~h_ & w_), ('train close', ~h_ & ~w_), ('hold-out', h_)):
    if s_.any(): print(f'{nm_:12s} n {s_.sum():3d} photo lapvar {np.median(R[s_,0]):.0f} render {np.median(R[s_,1]):.0f} ratio {np.median(R[s_,1]/R[s_,0]):.2f} spill {100*np.mean(R[s_,2]):.2f}% of the object area')
