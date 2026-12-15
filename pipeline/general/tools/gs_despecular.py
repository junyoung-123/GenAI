"""Clean baked reflections on dark glossy surfaces (screens, glass, black plastic) of a fitted 3DGS, for any object.
A real-capture 3DGS bakes the room's reflections on such surfaces as view-dependent noise and bright blotches. Gaussians whose
base colour is dark (luma < --dark) get their view-dependent part removed and their colour replaced by the median of their
--k nearest dark neighbours (spatial median filter), so a screen becomes a clean dark surface; light surfaces are untouched.
Usage: gs_despecular.py <in.ply> <out.ply> [--dark 0.18] [--k 48]"""
import argparse, numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('ply'); ap.add_argument('out'); ap.add_argument('--dark', type=float, default=0.18); ap.add_argument('--k', type=int, default=48); a = ap.parse_args()
raw = open(a.ply, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); names = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(names)).copy(); c = {n: i for i, n in enumerate(names)}
C0 = 0.28209479; dc = X[:, [c['f_dc_0'], c['f_dc_1'], c['f_dc_2']]]; col = 0.5 + C0 * dc; luma = col @ [0.299, 0.587, 0.114]
op = 1 / (1 + np.exp(-X[:, c['opacity']])); dark = (luma < a.dark) & (op > 0.1)
rest = [i for n, i in c.items() if n.startswith('f_rest_')]
P = X[:, [c['x'], c['y'], c['z']]]; idx = np.nonzero(dark)[0]; tree = cKDTree(P[idx]); _, nn = tree.query(P[idx], k=min(a.k, len(idx)))
X[np.ix_(idx, [c['f_dc_0'], c['f_dc_1'], c['f_dc_2']])] = np.median(dc[idx][nn], axis=1)
X[np.ix_(idx, rest)] = 0
print(f'[despec] {len(X)} Gaussians, {dark.sum()} dark glossy cleaned (luma < {a.dark}), luma spread before {np.std(luma[dark]):.3f} after {np.std((0.5 + C0 * X[idx][:, [c["f_dc_0"], c["f_dc_1"], c["f_dc_2"]]]) @ [0.299, 0.587, 0.114]):.3f}')
open(a.out, 'wb').write(hdr + b'end_header\n' + X.tobytes())
