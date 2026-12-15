"""Cameras that agree with the fitted mesh AND with each other: the silhouette-fitted cameras (each moved on its own onto the
mesh: right outline, but neighbouring frames disagree by up to ~10 px) as the start of a feature bundle adjustment (the SIFT
matches of arcore_ba.py, points triangulated with the fitted poses, pose-only BA, Cauchy loss), then the gauge put back onto
the fitted cameras with one similarity. Small moves: the outline stays, the frames line up with each other.
The feature BA fixes how the frames sit to each other; one similarity for the whole set, fitted to the mesh outline, puts the set on
the object (the centre-only similarity left ~1 degree on a plain object: IoU 0.87 -> 0.76; set fitted 0.91).
If the re-bundled cameras no longer fit the mesh outline (mean silhouette IoU down by more than --max-iou-drop), the
features pulled the set somewhere the fitted shape does not follow: the fitted cameras are kept (written to <out.npz>).
Usage: cams_rebundle.py <cams dir (arcore_ba.py: db.db, images/)> <fit/cameras_corrected.npz> <mesh_fit.glb> <masks dir> <out.npz> [--max-iou-drop 0.03]"""
import os, sys, json, shutil, argparse, numpy as np, pycolmap, cv2, trimesh
from scipy.spatial.transform import Rotation as Rot
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('cd', 'cin', 'mesh', 'masks', 'out')]; ap.add_argument('--max-iou-drop', type=float, default=0.03); a = ap.parse_args()
cd, cin, out = a.cd, a.cin, a.out; wd = out.replace('.npz', '_ba'); shutil.rmtree(wd, ignore_errors=True); os.makedirs(f'{wd}/model', exist_ok=True)
C = np.load(cin); byf = {int(f): i for i, f in enumerate(C['full_idx'])}
dbh = pycolmap.Database.open(f'{cd}/db.db') if hasattr(pycolmap.Database, 'open') else pycolmap.Database(f'{cd}/db.db')
cams = dbh.read_all_cameras(); ims = dbh.read_all_images(); dbh.close(); cam = cams[0]; K0 = C['K'][0]
open(f'{wd}/model/cameras.txt', 'w').write(f'{cam.camera_id} PINHOLE {cam.width} {cam.height} {K0[0, 0]} {K0[1, 1]} {K0[0, 2]} {K0[1, 2]}\n')
used = []
with open(f'{wd}/model/images.txt', 'w') as fo:
    for im in ims:
        f = int(os.path.splitext(im.name)[0])
        if f not in byf: continue
        M = C['viewmat'][byf[f]]; q = Rot.from_matrix(M[:3, :3]).as_quat(); t = M[:3, 3]; used.append(f)
        fo.write(f'{im.image_id} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {cam.camera_id} {im.name}\n\n')
open(f'{wd}/model/points3D.txt', 'w').write('')
rec = pycolmap.Reconstruction(f'{wd}/model'); tri = pycolmap.triangulate_points(rec, f'{cd}/db.db', f'{cd}/images', f'{wd}/tri')
e0 = tri.compute_mean_reprojection_error(); before = {tri.images[i].name: tri.images[i].cam_from_world().matrix().copy() for i in tri.images}
def prune(r, mx):
    bad = [p for p, x in r.points3D.items() if not np.isfinite(x.error) or x.error > mx or x.track.length() < 3]
    for p in bad: r.delete_point3D(p)
prune(tri, 50.0); ba = pycolmap.BundleAdjustmentOptions(); ba.refine_focal_length = False; ba.refine_principal_point = False; ba.refine_extra_params = False
ba.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY; ba.ceres.loss_function_scale = 2.0; ba.ceres.solver_options.max_num_iterations = 200
for thr in (8.0, 3.0): pycolmap.bundle_adjustment(tri, ba); prune(tri, thr)
e1 = tri.compute_mean_reprojection_error()
names = list(before); cen = lambda M: -M[:3, :3].T @ M[:3, 3]; byname = {tri.images[i].name: tri.images[i].cam_from_world().matrix() for i in tri.images}
X = np.array([cen(byname[n]) for n in names]); Y = np.array([cen(before[n]) for n in names]); mx, my = X.mean(0), Y.mean(0)
U, S, Vt = np.linalg.svd((Y - my).T @ (X - mx)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / ((X - mx) ** 2).sum(); t = my - s * R @ mx
V = C['viewmat'].copy(); mv = []
for n in names:
    M = byname[n]; Cn = s * R @ cen(M) + t; Rn = M[:3, :3] @ R.T; N = np.eye(4); N[:3, :3] = Rn; N[:3, 3] = -Rn @ Cn
    i = byf[int(os.path.splitext(n)[0])]; mv.append(np.linalg.norm(Cn - cen(C['viewmat'][i])) * 1000); V[i] = N
m_ = trimesh.load(a.mesh, force='mesh'); MV, MF = m_.vertices, m_.faces
def iou(VM, step=3, sc=0.25, mv_=None, mf_=None):                                 # mean silhouette IoU of the mesh over every 3rd frame (quarter resolution)
    mv_ = MV if mv_ is None else mv_; mf_ = MF if mf_ is None else mf_; r_ = []
    for i, f in list(enumerate(C['full_idx']))[::step]:
        mk = MK.get((int(f), sc))
        if mk is None:
            m0 = cv2.imread(f'{a.masks}/{int(f):06d}.png', 0)
            if m0 is None: continue
            mk = MK[(int(f), sc)] = cv2.resize(m0, None, fx=sc, fy=sc) > 127
        K_ = C['K'][i].copy(); K_[:2] *= sc; q = mv_ @ VM[i][:3, :3].T + VM[i][:3, 3]; p_ = q @ K_.T; p_ = p_[:, :2] / p_[:, 2:3]
        im = np.zeros(mk.shape, np.uint8); cv2.fillPoly(im, [np.round(p_[t_] * 8).astype(np.int32) for t_ in mf_], 1, shift=3); im = im > 0; r_.append((im & mk).sum() / max((im | mk).sum(), 1))
    return float(np.mean(r_))
MK = {}
i0, i1c = iou(C['viewmat']), iou(V)
# the feature BA fixes how the frames sit to each other; where the set sits on the object is the outline's call: one similarity
# for the whole set (rotation about the object, shift, scale) that best fits the mesh outline (the centre-only similarity above
# leaves ~1 degree on a plain object: the cameras then agree with each other but the whole set looks past the mesh)
from scipy.optimize import minimize
smp, fi = trimesh.sample.sample_surface_even(m_, 30000); oc = MV.mean(0)   # dense surface points stand in for the faces while searching (fast)
def apply(x, VM):
    Rg = Rot.from_rotvec(x[:3]).as_matrix(); tg = x[3:6]; sg = np.exp(x[6]); W = VM.copy()
    for i in range(len(W)):                                                        # world' = sg * Rg (X - oc) + oc + tg applied to the cameras: X_cam = R (X_w) + t
        Rc, tc = VM[i][:3, :3], VM[i][:3, 3]; Cw = -Rc.T @ tc; Cn = sg * Rg @ (Cw - oc) + oc + tg; Rn = Rc @ Rg.T; W[i][:3, :3] = Rn; W[i][:3, 3] = -Rn @ Cn
    return W
def iou_pts(VM, step=4, sc=0.125):
    r_ = []
    for i, f in list(enumerate(C['full_idx']))[::step]:
        mk = MK.get((int(f), sc))
        if mk is None:
            m0 = cv2.imread(f'{a.masks}/{int(f):06d}.png', 0)
            if m0 is None: continue
            mk = MK[(int(f), sc)] = cv2.resize(m0, None, fx=sc, fy=sc) > 127
        K_ = C['K'][i].copy(); K_[:2] *= sc; q = smp @ VM[i][:3, :3].T + VM[i][:3, 3]; p_ = (q @ K_.T); p_ = np.round(p_[:, :2] / p_[:, 2:3]).astype(int)
        ok = (p_[:, 0] >= 0) & (p_[:, 0] < mk.shape[1]) & (p_[:, 1] >= 0) & (p_[:, 1] < mk.shape[0]); im = np.zeros(mk.shape, np.uint8); im[p_[ok, 1], p_[ok, 0]] = 1
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0; r_.append((im & mk).sum() / max((im | mk).sum(), 1))
    return float(np.mean(r_))
f_ = lambda x: -iou_pts(apply(x, V))
res = minimize(f_, np.zeros(7), method='Powell', options=dict(xtol=1e-4, ftol=1e-4, maxfev=600))
V2 = apply(res.x, V); i1 = iou(V2)
if i1 > i1c: V = V2
else: i1 = i1c
keep = i0 - i1 <= a.max_iou_drop
np.savez(out, full_idx=C['full_idx'], K=C['K'], viewmat=V if keep else C['viewmat'])
rep = dict(used='re-bundled' if keep else 'fitted (re-bundled cameras leave the outline)', iou_fitted=round(i0, 3), iou_rebundled_centres=round(i1c, 3), iou_rebundled=round(i1, 3), set_fit=[round(float(v), 4) for v in res.x], frames=len(names), of=len(C['full_idx']), points=int(tri.num_points3D()), reproj_px_before=float(e0), reproj_px_after=float(e1), move_mm_median=float(np.median(mv)), move_mm_p90=float(np.percentile(mv, 90)))
json.dump(rep, open(out.replace('.npz', '.json'), 'w'), indent=1); print('[rebundle]', rep, flush=True)
