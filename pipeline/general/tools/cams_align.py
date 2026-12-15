"""Bundle-adjusted cameras (frames consistent with each other) carried into the frame of the fitted mesh with ONE similarity.
The silhouette fit moves every camera on its own onto the AI shape: the mesh then sits right in each view, but the views
disagree with each other by up to ~10 px (blurred Gaussians, smeared textures). Here the whole BA camera set is moved by the
one rotation + translation + scale that best matches the fitted cameras (centres and viewing axes, robust), so the relative
poses stay those of the bundle adjustment and the mesh still lands on the silhouettes.
Usage: cams_align.py <cams/cameras.npz (BA)> <fit/cameras_corrected.npz> <out.npz>"""
import sys, json, numpy as np
A, B = np.load(sys.argv[1]), np.load(sys.argv[2]); out = sys.argv[3]
ib = {int(f): i for i, f in enumerate(B['full_idx'])}; com = [(i, ib[int(f)]) for i, f in enumerate(A['full_idx']) if int(f) in ib]
def cen(M): return -M[:3, :3].T @ M[:3, 3]
Pa = np.array([cen(A['viewmat'][i]) for i, _ in com]); Pb = np.array([cen(B['viewmat'][j]) for _, j in com])
Za = np.array([A['viewmat'][i][2, :3] for i, _ in com]); Zb = np.array([B['viewmat'][j][2, :3] for _, j in com])   # viewing axes (world)
w = np.ones(len(com))
for it in range(5):                                                                 # weighted Umeyama on centres + a point 0.3 m along each axis
    X = np.r_[Pa, Pa + 0.3 * Za]; Y = np.r_[Pb, Pb + 0.3 * Zb]; ww = np.r_[w, w]
    mx, my = (X * ww[:, None]).sum(0) / ww.sum(), (Y * ww[:, None]).sum(0) / ww.sum(); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd((Yc * ww[:, None]).T @ Xc); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (ww[:, None] * Xc ** 2).sum(); t = my - s * R @ mx
    r = np.linalg.norm((s * Pa @ R.T + t) - Pb, axis=1); w = 1 / np.maximum(r, np.median(r))   # robust: cameras the fit moved a lot count less
V = []
for M in A['viewmat']:
    Rc, C = M[:3, :3], cen(M); Cn = s * R @ C + t; Rn = Rc @ R.T; N = np.eye(4); N[:3, :3] = Rn; N[:3, 3] = -Rn @ Cn; V.append(N)
np.savez(out, full_idx=A['full_idx'], K=A['K'], viewmat=np.array(V))
rep = dict(frames=len(V), scale=float(s), rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), shift_mm=float(np.linalg.norm(t) * 1000),
           residual_mm_median=float(np.median(r) * 1000), residual_mm_p90=float(np.percentile(r, 90) * 1000))
json.dump(rep, open(out.replace('.npz', '.json'), 'w'), indent=1); print('[cams_align]', rep, flush=True)
