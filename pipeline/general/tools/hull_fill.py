"""Thin parts the AI shape lacks, added back from the silhouettes, for any object (a thumb tip standing above the fingers,
a tripod leg): the fit only bends the AI shape, it cannot grow a part that shape does not have. From the frames whose
cameras the fit confirmed (IoU >= --min-iou) the visual hull is carved on a --voxel-mm grid: a cell is kept when it falls
inside the object mask in at least --agree of the views that see it. Cells of the hull more than --gap-mm outside the
fitted mesh that form a lump touching the mesh (>= --min-mm3) are what the masks show and the mesh misses; each lump is
meshed (marching cubes, overlapping the mesh by one cell so it joins) and added to the mesh.
Places no camera sees into (between fingers, the wedge under an open lid) stay in the hull too, so a cell counts only
where the silhouettes show it beyond the mesh outline (inside the mask, outside the rendered mesh) in --beyond of its views;
a lump larger than --max-frac of the object's box is a hull artefact, not a missed thin part.
Writes <out mesh.glb> and <out.json> {lumps: volume mm3, cells, views}.
Usage: hull_fill.py <mesh_fit.glb> <cameras_corrected.npz> <masks dir> <iou_refine_per_view.npy> <out.glb> <out.json>
       [--voxel-mm 1.5] [--agree 0.9] [--gap-mm 2] [--min-mm3 60] [--min-iou 0.95]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, json, argparse, numpy as np, cv2, trimesh
from scipy import ndimage
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('mesh', 'cams', 'masks', 'iou', 'out', 'out_json')]
ap.add_argument('--voxel-mm', type=float, default=1.5); ap.add_argument('--agree', type=float, default=0.9); ap.add_argument('--gap-mm', type=float, default=2.0)
ap.add_argument('--min-mm3', type=float, default=60); ap.add_argument('--min-iou', type=float, default=0.95); ap.add_argument('--scale', type=float, default=0.5); ap.add_argument('--beyond', type=float, default=0.2, help='share of the views seeing a cell where it lies outside the mesh outline yet inside the mask'); ap.add_argument('--max-frac', type=float, default=0.05); a = ap.parse_args()
log = lambda *s: print('[hull-fill]', *s, flush=True)
m = trimesh.load(a.mesh, force='mesh', process=False); V, F = np.asarray(m.vertices), np.asarray(m.faces)
C = np.load(a.cams); FI = [int(f) for f in C['full_idx']]; use = [int(x[0]) for x in np.load(a.iou) if x[-1] >= a.min_iou]
views = [f for f in use if f in FI and os.path.exists(f'{a.masks}/{f:06d}.png')]
lo, hi = V.min(0), V.max(0); pad = 0.15 * (hi - lo); lo, hi = lo - pad, hi + pad; s = a.voxel_mm / 1000
nx, ny, nz = np.ceil((hi - lo) / s).astype(int); log(f'{len(views)} confirmed views, grid {nx} x {ny} x {nz} ({a.voxel_mm} mm)')
gx, gy, gz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij'); P = lo + (np.stack([gx, gy, gz], -1).reshape(-1, 3) + 0.5) * s
seen = np.zeros(len(P), np.int32); inside = np.zeros(len(P), np.int32); front = np.zeros(len(P), np.int32)
mk0 = cv2.imread(f'{a.masks}/{views[0]:06d}.png', 0); H, W = int(mk0.shape[0] * a.scale), int(mk0.shape[1] * a.scale)
ren = pyrender.OffscreenRenderer(W, H); S = pyrender.Scene(); S.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(V, F, process=False)))
for f in views:
    j = FI.index(f); K = C['K'][j] * np.array([[a.scale], [a.scale], [1]]); Vm = C['viewmat'][j]
    nd = S.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=50), pose=np.linalg.inv(Vm) @ np.diag([1, -1, -1, 1]))
    D = ren.render(S, flags=pyrender.RenderFlags.DEPTH_ONLY); S.remove_node(nd)
    mk = cv2.resize(cv2.imread(f'{a.masks}/{f:06d}.png', 0), (W, H), interpolation=cv2.INTER_NEAREST) > 127
    X = P @ Vm[:3, :3].T + Vm[:3, 3]; z = X[:, 2]; u = (X[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int); v = (X[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H); seen[ok] += 1; ins = np.zeros(len(P), bool); ins[ok] = mk[v[ok], u[ok]]; inside += ins
    d_ = np.zeros(len(P)); d_[ok] = D[v[ok], u[ok]]; front += ins & ok & (d_ == 0)   # beyond the mesh outline but inside the mask: the silhouette shows more than the mesh
hull = (seen >= 5) & (inside >= a.agree * seen)
tm = trimesh.Trimesh(V, F, process=False); from scipy.spatial import cKDTree
smp, fid = trimesh.sample.sample_surface_even(tm, 200000) if len(F) else (V, None); nrm = tm.face_normals[fid]; tree = cKDTree(smp)
hi_ = np.nonzero(hull)[0]; dd, ii = tree.query(P[hi_]); outside = np.einsum('ij,ij->i', P[hi_] - smp[ii], nrm[ii]) > 0
miss = np.zeros(len(P), bool); miss[hi_[(dd > a.gap_mm / 1000) & outside & (front[hi_] >= np.maximum(3, a.beyond * seen[hi_]))]] = True   # shown beyond the mesh outline in --beyond of its views
lab, nl = ndimage.label(miss.reshape(nx, ny, nz), structure=np.ones((3, 3, 3))); cell = s ** 3 * 1e9; parts = []; out_m = [tm]; lumps = []
near = np.zeros(len(P), bool); near[hi_[dd <= (a.gap_mm + 1.5 * a.voxel_mm) / 1000]] = True; near = near.reshape(nx, ny, nz)
for c in range(1, nl + 1):
    cm = lab == c; vol = cm.sum() * cell
    if vol < a.min_mm3 or not (ndimage.binary_dilation(cm, np.ones((3, 3, 3))) & near).any(): continue   # small, or floating free of the mesh
    if vol > a.max_frac * np.prod(V.max(0) - V.min(0)) * 1e9: log(f'lump of {vol:.0f} mm3 is too large for a missed thin part (> {a.max_frac:.0%} of the box): not added'); continue
    occ = ndimage.binary_dilation(cm, np.ones((3, 3, 3))) & hull.reshape(nx, ny, nz)              # one cell more: overlaps the mesh so it joins
    from skimage.measure import marching_cubes
    vv, ff, _, _ = marching_cubes(np.pad(occ, 1).astype(np.float32), 0.5); vv = lo + (vv - 1 + 0.5) * s
    lm = trimesh.Trimesh(vv, ff[:, ::-1], process=True); trimesh.smoothing.filter_taubin(lm, iterations=10); out_m.append(lm)
    lumps.append(dict(volume_mm3=round(float(vol), 1), cells=int(cm.sum()), centre=np.round(P[cm.reshape(-1)].mean(0), 4).tolist()))
    log(f'lump {len(lumps)}: {vol:.0f} mm3 the masks show and the mesh misses -> added')
res = trimesh.util.concatenate(out_m) if len(out_m) > 1 else tm; res.export(a.out)
json.dump(dict(lumps=lumps, views=len(views), voxel_mm=a.voxel_mm, source='visual hull of the confirmed views minus the fitted mesh'), open(a.out_json, 'w'), indent=1)
log(f'{len(lumps)} lumps added -> {a.out}')
