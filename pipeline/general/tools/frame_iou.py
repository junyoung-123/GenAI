"""Per-frame silhouette IoU of an already placed shape (fixed pose; the cameras are one metric set), for any object.
Used to judge object states: a shape placed on one state is projected into EVERY frame as it is (not placed again, which
would let frames of another state pull it); frames of the same state match it, frames of another state do not.
A camera error must not look like another state: ARCore drift can move a whole block of frames by a few centimetres (on
the ZED tripod the shape sat a full object length beside the mask in the first frames). Such an error shows in the image
mostly as a shift, a scale (distance) and a roll, so each frame's silhouette is aligned to its mask by one 2D similarity
(shift free, scale 0.75-1.33, roll within 15 deg) before its IoU is taken. A changed shape (lid closed, legs folded) cannot
be aligned away. Writes a place.json-like {per_view: {frames, iou_rigid, iou_fixed, shift_px, whole}} that object_states.py reads.
Usage: frame_iou.py <mesh_ar.glb (placed)> <cameras.npz> <masks dir> <out.json> [--scale 0.25]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, json, argparse, numpy as np, cv2, trimesh
from scipy.optimize import minimize
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('mesh', 'cams', 'masks', 'out')]; ap.add_argument('--scale', type=float, default=0.25)
ap.add_argument('--max-log-scale', type=float, default=0.29); ap.add_argument('--max-roll', type=float, default=15.0); a = ap.parse_args()
m = trimesh.load(a.mesh, force='mesh'); C = np.load(a.cams); S = pyrender.Scene(); S.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(m.vertices, m.faces, process=False)))
iou_ = lambda s_, mk: float((s_ & mk).sum() / max((s_ | mk).sum(), 1))
def align(sil, mk):                                                            # best 2D similarity of the silhouette onto the mask
    h, w = mk.shape; ys, xs = np.nonzero(sil); ym, xm = np.nonzero(mk)
    if len(xs) == 0 or len(xm) == 0: return 0.0, 0.0
    c = np.array([xs.mean(), ys.mean()]); s0 = np.clip(0.5 * np.log(len(xm) / len(xs)), -a.max_log_scale, a.max_log_scale)
    t0 = np.array([xm.mean(), ym.mean()]) - c; sf = sil.astype(np.uint8)
    def warp(x):
        A = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(x[3]), float(np.exp(x[2]))); A[:, 2] += x[:2]
        return cv2.warpAffine(sf, A, (w, h), flags=cv2.INTER_NEAREST) > 0
    def f(x):
        x = np.array(x); x[2] = np.clip(x[2], -a.max_log_scale, a.max_log_scale); x[3] = np.clip(x[3], -a.max_roll, a.max_roll); return -iou_(warp(x), mk)
    best = None
    for x0 in ([0, 0, 0, 0], [*t0, s0, 0]):                                     # as projected, and centres / areas matched
        r = minimize(f, np.array(x0, float), method='Powell', options=dict(xtol=0.05, ftol=1e-4, maxfev=400))
        if best is None or r.fun < best.fun: best = r
    return -best.fun, float(np.hypot(*best.x[:2]) / a.scale)
fr, io, io0, sh, wh = [], [], [], [], []; ren = None
for j, f in enumerate(C['full_idx']):
    p = f'{a.masks}/{int(f):06d}.png'
    if not os.path.exists(p): continue
    mk = cv2.imread(p, 0) > 127; H, W = mk.shape; h, w = int(H * a.scale), int(W * a.scale)
    if ren is None or (ren.viewport_width, ren.viewport_height) != (w, h): ren = pyrender.OffscreenRenderer(w, h)
    K = C['K'][j] * [[a.scale], [a.scale], [1]]; cam = pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=50)
    node = S.add(cam, pose=np.linalg.inv(C['viewmat'][j]) @ np.diag([1, -1, -1, 1])); d = ren.render(S, flags=pyrender.RenderFlags.DEPTH_ONLY); S.remove_node(node)
    sil = d > 0; mk = cv2.resize(mk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    i1, s1 = align(sil, mk); fr.append(int(f)); io.append(round(i1, 4)); io0.append(round(iou_(sil, mk), 4)); sh.append(round(s1, 1))
    wh.append(bool(mk.any() and not (mk[:2].any() or mk[-2:].any() or mk[:, :2].any() or mk[:, -2:].any())))   # object whole in view
json.dump(dict(per_view=dict(frames=fr, iou_rigid=io, iou_fixed=io0, shift_px=sh, whole=wh), iou=float(np.mean(io)), source='fixed placed shape projected into every frame, each aligned by one 2D similarity'), open(a.out, 'w'), indent=1)
print(f'[frame-iou] {len(fr)} frames, IoU median {np.median(io):.3f} aligned ({np.median(io0):.3f} as projected), shift p90 {np.percentile(sh, 90):.0f} px -> {a.out}', flush=True)
