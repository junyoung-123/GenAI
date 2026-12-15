"""Remove the room's reflections baked into a fitted 3DGS (screens, glass, glossy plastic, any object), from the photos themselves.
A mirror-like surface shows a different piece of the room in every photo; the Gaussians cannot follow that and paint a blend of
it (streaks of clothes and chairs on a laptop screen). Only photos facing the Gaussian's own surface count (mesh normal), so the two faces of a thin part never mix. A reflection only ADDS light, so the surface's own colour is the darkest
colour it shows across the photos that see it. Per Gaussian (centre projected into every training photo where the fitted mesh
says it is the front surface, inside the object mask): its photo colours; where the surface is dark in most photos (median luma < --dark; a light part next to a dark one only dips at its edge) and they spread a lot
(p90 - p10 > --spread: the colour depends on the viewing direction = a reflection), its colour becomes the low end (mean of the views at or below
--low percentile of luma) and its view-dependent part is removed; then a spatial median over its --k nearest such Gaussians.
Matte surfaces look the same from every side and are left as they are.
Usage (env with pyrender): gs_view_min.py <gs.ply> <views dir (views.npz, images/, masks/)> <mesh.glb> <out.ply>"""
import os, argparse, numpy as np, cv2, trimesh
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('ply'); ap.add_argument('views'); ap.add_argument('mesh'); ap.add_argument('out')
ap.add_argument('--spread', type=float, default=0.08); ap.add_argument('--low', type=float, default=20); ap.add_argument('--k', type=int, default=200)
ap.add_argument('--dark', type=float, default=0.3, help='only surfaces dark in most photos (median luma): reflections show on dark glossy surfaces; on light ones a spread is mostly shading and a few px of misregistration at edges'); ap.add_argument('--min-views', type=int, default=4); ap.add_argument('--depth-mm', type=float, default=3.0); ap.add_argument('--res', type=int, default=960); ap.add_argument('--near-mm', type=float, default=2.0); a = ap.parse_args()
raw = open(a.ply, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); names = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(names)).copy(); c = {n: i for i, n in enumerate(names)}; C0 = 0.28209479
P = X[:, [c['x'], c['y'], c['z']]].astype(np.float64); op = 1 / (1 + np.exp(-X[:, c['opacity']])); live = op > 0.02
V = np.load(f'{a.views}/views.npz'); W, H = int(V['W']), int(V['H']); s = a.res / W; w, h = a.res, int(round(H * s))
m = trimesh.load(a.mesh, force='mesh', process=False); sc = pyrender.Scene(); sc.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(m.vertices, m.faces, process=False)))
_, _, tri = trimesh.proximity.closest_point(m, P); Nrm = m.face_normals[tri]                    # the surface each Gaussian lies on
r = pyrender.OffscreenRenderer(w, h); cam = None; cols = []                          # per view: colour per Gaussian (NaN where not seen)
for j, f in enumerate(V['full_idx']):
    im = cv2.imread(f'{a.views}/images/{int(f):06d}.jpg'); mk = cv2.imread(f'{a.views}/masks/{int(f):06d}.png', 0)
    if im is None or mk is None: continue
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255; mk = cv2.erode((cv2.resize(mk, (w, h)) > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    K = V['K'][j].copy(); K[:2] *= s; VM = V['viewmat'][j]
    if cam is not None: sc.remove_node(cam)
    cam = sc.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=20), pose=np.linalg.inv(np.diag([1, -1, -1, 1]) @ VM))
    D = r.render(sc, flags=pyrender.RenderFlags.DEPTH_ONLY)
    q = P @ VM[:3, :3].T + VM[:3, 3]; z = q[:, 2]; u = np.round(q[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int); v = np.round(q[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    ok = live & (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h); i = np.nonzero(ok)[0]
    o_ = -VM[:3, :3].T @ VM[:3, 3]; facing = ((o_ - P[i]) * Nrm[i]).sum(1) > 0                 # camera in front of that surface (thin parts: screen vs lid back)
    d = D[v[i], u[i]]; vis = (d > 0) & (z[i] <= d + a.depth_mm / 1000) & mk[v[i], u[i]] & facing; i = i[vis]   # front surface here, on the object
    C = np.full((len(P), 3), np.nan, np.float32); C[i] = im[v[i], u[i]]; cols.append(C)
r.delete(); C = np.stack(cols, 1)                                                     # (Gaussians, views, 3)
L = C @ np.float32([0.299, 0.587, 0.114]); n = np.isfinite(L).sum(1); enough = n >= a.min_views
p10, p50, p90, plow = (np.nanpercentile(L[enough], q_, axis=1) for q_ in (10, 50, 90, a.low))
spec = np.zeros(len(P), bool); spec[np.nonzero(enough)[0][((p90 - p10) > a.spread) & (p50 < a.dark)]] = True
idx = np.nonzero(spec)[0]; pl = np.full(len(P), np.nan, np.float32); pl[enough] = plow
low = np.nanmean(np.where((L[idx] <= pl[idx, None] + 1e-6)[..., None], C[idx], np.nan), axis=1)
dc = (low - 0.5) / C0
if len(idx) > a.k: _, nn = cKDTree(P[idx]).query(P[idx], k=a.k); dc = np.median(dc[nn], axis=1)   # spatial median: one smooth surface colour
# Gaussians too rarely seen to judge (or hidden by others) lying among cleaned ones: same colour as their cleaned neighbours
rest_ = np.nonzero(~spec & ~enough)[0]; nx = np.zeros(0, int)
if len(idx) > a.k and len(rest_):
    dd, nn2 = cKDTree(P[idx]).query(P[rest_], k=a.k); near = dd[:, a.k // 2] < a.near_mm / 1000; nx = rest_[near]
    X[np.ix_(nx, [c['f_dc_0'], c['f_dc_1'], c['f_dc_2']])] = np.median(dc[nn2[near]], axis=1)
idx_all = np.concatenate([idx, nx])
X[np.ix_(idx, [c['f_dc_0'], c['f_dc_1'], c['f_dc_2']])] = dc; X[np.ix_(idx_all, [i_ for n_, i_ in c.items() if n_.startswith('f_rest_')])] = 0
print(f'[view-min] {len(P)} Gaussians, {enough.sum()} seen in >= {a.min_views} photos; {len(idx)} dark (median luma < {a.dark}) with a view-dependent colour (p90 - p10 > {a.spread}) '
      f'set to their darkest colour across the photos (reflections removed); {len(nx)} rarely seen ones among them follow their neighbours', flush=True)
open(a.out, 'wb').write(hdr + b'end_header\n' + X.tobytes())
