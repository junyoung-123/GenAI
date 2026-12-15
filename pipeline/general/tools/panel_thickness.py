"""Thickness of a hinged panel (fit mode 'parts') MEASURED from all the silhouettes at once, for any such object.
A thin panel (a laptop lid, 3 mm) is ~3 px in a frame from 0.5 m, so one frame cannot measure it (+-2 px), and the smooth
fine fit, started from the generator's thicker panel, does not thin it. Here the panel is made thinner/thicker about its
mid-surface (the two faces fitted away from the hinge, hinge_rebuild.py; near the hinge the shape is kept and blended), and
every well-fitted frame is rendered at full resolution: the number of pixels where mesh and mask disagree, summed over
all frames, is smallest at the panel's real thickness (each frame adds a sub-pixel hint; many frames make a measurement).
Writes the mesh with that thickness and {thickness_mm, fitted_mm, curve} into <out.json>.
Usage: panel_thickness.py <mesh_fit.glb> <hinge.json (+.npy)> <cameras_corrected.npz> <masks dir> <iou_refine_per_view.npy>
       <out mesh.glb> <out.json> [--min-iou 0.95] [--range-mm 1.5,8] [--step 0.25] [--keep-mm 20] [--blend-mm 20]"""
import os, json, argparse, numpy as np, cv2, trimesh
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('mesh', 'hinge', 'cams', 'masks', 'iou', 'out_mesh', 'out_json')]
ap.add_argument('--min-iou', type=float, default=0.95); ap.add_argument('--range-mm', default='1.5,8'); ap.add_argument('--step', type=float, default=0.25)
ap.add_argument('--keep-mm', type=float, default=20); ap.add_argument('--blend-mm', type=float, default=20); ap.add_argument('--far-mm', type=float, default=30); a = ap.parse_args()
log = lambda *s: print('[thickness]', *s, flush=True)
m = trimesh.load(a.mesh, force='mesh', process=False); V0 = np.asarray(m.vertices, float); F = np.asarray(m.faces)
H = json.load(open(a.hinge)); wl = np.load(a.hinge.replace('.json', '.npy')); lid = wl >= 0.5; hp, h = np.array(H['hinge_point']), np.array(H['hinge_axis']); h /= np.linalg.norm(h)
nl = np.array(H['lid_normal']); nl = -nl if nl @ (V0[~lid].mean(0) - V0[lid].mean(0)) < 0 else nl; dl = np.cross(h, nl)
tm = trimesh.Trimesh(V0, F, process=False); fn, fc = tm.face_normals, tm.triangles_center; flid = lid[F].mean(1) >= 0.5
r = fc - hp; dax = np.linalg.norm(r - np.outer(r @ h, h), axis=1); far = flid & (dax > a.far_mm / 1000); s = r @ nl; u = r @ dl; vv = r @ h; c = fn @ nl
def pfit(k):                                                                         # face plane s = a + b u + c v, robust
    A = np.c_[np.ones(k.sum()), u[k], vv[k]]; cf = np.linalg.lstsq(A, s[k], rcond=None)[0]
    for _ in range(2):
        res = np.abs(s[k] - A @ cf); kk = res < max(np.percentile(res, 80), 2e-4); cf = np.linalg.lstsq(A[kk], s[k][kk], rcond=None)[0]
    return cf
ct, cb = pfit(far & (c > 0.95)), pfit(far & (c < -0.95))
rv = V0[lid] - hp; uL, vL, sL = rv @ dl, rv @ h, rv @ nl; top, bot = ct[0] + ct[1] * uL + ct[2] * vL, cb[0] + cb[1] * uL + cb[2] * vL
mid, t_fit = (top + bot) / 2, float(np.median(top - bot)); dL = np.linalg.norm(rv - np.outer(rv @ h, h), axis=1)
w = np.clip((dL - a.keep_mm / 1000) / (a.blend_mm / 1000), 0, 1); w = w * w * (3 - 2 * w)   # 0 at the hinge, 1 beyond keep + blend
def mesh_t(t):
    V = V0.copy(); f = 1 + w * (t / t_fit - 1); V[lid] += ((mid + (sL - mid) * f) - sL)[:, None] * nl; return V
it = np.load(a.iou); use = {int(x[0]) for x in it if x[-1] >= a.min_iou}
C = np.load(a.cams); idx = [j for j, f in enumerate(C['full_idx']) if int(f) in use and os.path.exists(f'{a.masks}/{int(f):06d}.png')]
masks = {j: cv2.imread(f"{a.masks}/{int(C['full_idx'][j]):06d}.png", 0) > 127 for j in idx}; Hh, Ww = next(iter(masks.values())).shape
ren = pyrender.OffscreenRenderer(Ww, Hh); lo, hi = [float(x) for x in a.range_mm.split(',')]; ts = np.arange(lo, hi + 1e-6, a.step); curve = []
for t in ts:
    S = pyrender.Scene(); S.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(mesh_t(t / 1000), F, process=False))); err = 0
    for j in idx:
        K = C['K'][j]; node = S.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=50), pose=np.linalg.inv(C['viewmat'][j]) @ np.diag([1, -1, -1, 1]))
        d = ren.render(S, flags=pyrender.RenderFlags.DEPTH_ONLY); S.remove_node(node); err += int(((d > 0) != masks[j]).sum())
    curve.append(err); log(f'{t:.2f} mm: {err} pixels disagree over {len(idx)} frames')
curve = np.array(curve, float); k = int(np.argmin(curve)); t_best = float(ts[k])
if 0 < k < len(ts) - 1:                                                             # parabola through the minimum and its neighbours
    y0, y1, y2 = curve[k - 1:k + 2]; den = y0 - 2 * y1 + y2
    if den > 0: t_best = float(ts[k] + 0.5 * a.step * (y0 - y2) / den)
edge = k in (0, len(ts) - 1)
log(f'panel thickness {t_best:.2f} mm (fitted shape {t_fit * 1000:.2f} mm)' + (' - at the end of the searched range: not used' if edge else ''))
if edge: t_best = t_fit * 1000
out = trimesh.Trimesh(mesh_t(t_best / 1000), F, process=False); out.visual = m.visual; out.export(a.out_mesh)
json.dump(dict(thickness_mm=round(t_best, 2), fitted_mm=round(t_fit * 1000, 2), frames=len(idx), source='silhouettes of all well-fitted frames (pixels in disagreement, minimum)' if not edge else 'fitted shape (search hit its range end)',
               curve={f'{t:.2f}': int(e) for t, e in zip(ts, curve)}), open(a.out_json, 'w'), indent=1)
