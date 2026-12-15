"""One camera set for everything: ARCore poses + the phone's real intrinsics as the start, refined jointly over the orbit
views AND the close-ups by feature-based bundle adjustment (SIFT, exhaustive matching, triangulation with the AR poses,
then pose-only BA; intrinsics fixed, metres kept). Gives every frame (far or close) a camera consistent with every other.
Output: <out>/cameras.npz  {full_idx, K (3x3), viewmat (world->cam, OpenCV, metres, AR world)} + report.json
Usage: arcore_ba.py <scene | -> <ingest dir> <out_dir> [--every-close 2]   (- = frames from <ingest dir>/frame_select.json)"""
import os, re, json, shutil, argparse, numpy as np, pycolmap
from scipy.spatial.transform import Rotation as Rot
ap = argparse.ArgumentParser(); ap.add_argument('scene'); ap.add_argument('cap'); ap.add_argument('out'); ap.add_argument('--every-close', type=int, default=2)
ap.add_argument('--max-close', type=int, default=40); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); log = lambda *s: print('[arba]', *s, flush=True)
info = json.load(open(f'{a.cap}/capture.json')); v2f = info['video_frame_to_full']
odo = np.genfromtxt(f'{a.cap}/odometry_full.csv', delimiter=',', skip_header=1); byf = {int(r[1]): r for r in odo}
if a.scene == '-':                                                            # standalone: frames from frame_select.json
    sel = json.load(open(f'{a.cap}/frame_select.json')); orbit = sorted({v2f[k] for k in sel['extra'] + sel['holdout']})
    near = sorted({v2f[k] for k in sel['near']}); close = [near[i] for i in np.unique(np.linspace(0, len(near) - 1, min(a.max_close, len(near))).round().astype(int))]   # evenly over all close-ups
else:
    G = np.load(f'{a.scene}/s8c_recon/iter_0/gaussians_final_mp.npz'); paths = [str(p) for p in G['paths']]
    orbit = sorted({v2f[int(re.search(r'frame_(\d+)', p).group(1)) - 1] for p in paths})
    det = f'{a.scene}/s8e_shaper/iter_0/shaper_world_detail_detail.json'
    close = sorted(json.load(open(det))['used_frames'])[::a.every_close][:a.max_close] if os.path.exists(det) else []
frames = sorted(set(orbit) | set(close)); log(f'{len(orbit)} orbit + {len(close)} close-up frames -> {len(frames)}')
img_dir = f'{a.out}/images'; os.makedirs(img_dir, exist_ok=True)
for f in frames:
    d = f'{img_dir}/{f:06d}.jpg'
    if not os.path.exists(d): shutil.copy(f'{a.cap}/frames_full/{f:06d}.jpg', d)
db = f'{a.out}/db.db'
if os.path.exists(db): os.remove(db)
r0 = byf[frames[0]]; W, H = info['image_size']
cam = pycolmap.Camera(model='PINHOLE', width=W, height=H, params=[r0[9], r0[10], r0[11], r0[12]])
ro = pycolmap.ImageReaderOptions(); ro.camera_model = 'PINHOLE'; ro.camera_params = f'{r0[9]},{r0[10]},{r0[11]},{r0[12]}'
pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
pycolmap.match_exhaustive(db)
# reconstruction with the AR poses (world->cam) for every database image
dbh = pycolmap.Database.open(db) if hasattr(pycolmap.Database, 'open') else pycolmap.Database(db)
def w2c(f):
    r = byf[f]; R = Rot.from_quat(r[5:9]).as_matrix(); C = r[2:5]; return R.T, -R.T @ C
cams = dbh.read_all_cameras(); cam_id = cams[0].camera_id; ims = dbh.read_all_images(); dbh.close()
md = f'{a.out}/model_ar'; os.makedirs(md, exist_ok=True)                    # COLMAP text model with the AR poses, ids as in the database
open(f'{md}/cameras.txt', 'w').write(f'{cam_id} PINHOLE {W} {H} {r0[9]} {r0[10]} {r0[11]} {r0[12]}\n')
with open(f'{md}/images.txt', 'w') as fo:
    for im in ims:
        f = int(os.path.splitext(im.name)[0]); R, t = w2c(f); q = Rot.from_matrix(R).as_quat()
        fo.write(f'{im.image_id} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {cam_id} {im.name}\n\n')
open(f'{md}/points3D.txt', 'w').write('')
rec = pycolmap.Reconstruction(md)
tri = pycolmap.triangulate_points(rec, db, img_dir, f'{a.out}/tri')
log(f'triangulated {tri.num_points3D()} points, mean reprojection {tri.compute_mean_reprojection_error():.2f} px (AR poses)')
before = {tri.images[i].name: tri.images[i].cam_from_world().matrix().copy() for i in tri.images}
ba = pycolmap.BundleAdjustmentOptions(); ba.refine_focal_length = False; ba.refine_principal_point = False; ba.refine_extra_params = False
def prune(rec, max_err):                                                       # drop badly conditioned / outlier points (near-zero depth etc.)
    bad = [pid for pid, p in rec.points3D.items() if not np.isfinite(p.error) or p.error > max_err or p.track.length() < 3]
    for pid in bad: rec.delete_point3D(pid)
    return len(bad)
log(f'pruned {prune(tri, 50.0)} degenerate points before BA')                 # keep large-error points: they link drifted segments
ba.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY; ba.ceres.loss_function_scale = 2.0; ba.ceres.solver_options.max_num_iterations = 200
for thr in (8.0, 3.0):
    pycolmap.bundle_adjustment(tri, ba); n_ = prune(tri, thr)
    log(f'after BA: mean reprojection {tri.compute_mean_reprojection_error():.2f} px, {tri.num_points3D()} points ({n_} pruned > {thr} px)')
# BA may drift the gauge (scale/position): bring the refined cameras back onto the AR trajectory with one similarity
C_ar = np.array([-before[n][:3, :3].T @ before[n][:3, 3] for n in before]); names = list(before)
C_ba = np.array([-tri.images[[i for i in tri.images if tri.images[i].name == n][0]].cam_from_world().matrix()[:3, :3].T @ tri.images[[i for i in tri.images if tri.images[i].name == n][0]].cam_from_world().matrix()[:3, 3] for n in names])
mx, my = C_ba.mean(0), C_ar.mean(0); U, S_, Vt = np.linalg.svd((C_ar - my).T @ (C_ba - mx)); Dm = np.eye(3); Dm[2, 2] = np.sign(np.linalg.det(U @ Vt)); Rg = U @ Dm @ Vt
sg = np.trace(np.diag(S_) @ Dm) / ((C_ba - mx) ** 2).sum(); tg = my - sg * Rg @ mx
out_idx, out_K, out_V, moves = [], [], [], []
K = np.array([[r0[9], 0, r0[11]], [0, r0[10], r0[12]], [0, 0, 1]])
for i in tri.images:
    im = tri.images[i]; Mw = im.cam_from_world().matrix(); R = Mw[:3, :3]; C = -R.T @ Mw[:3, 3]
    Cn = sg * Rg @ C + tg; Rn = R @ Rg.T; V = np.eye(4); V[:3, :3] = Rn; V[:3, 3] = -Rn @ Cn
    f = int(os.path.splitext(im.name)[0]); out_idx.append(f); out_K.append(K); out_V.append(V)
    Rb = before[im.name][:3, :3]; Cb = -Rb.T @ before[im.name][:3, 3]; moves.append((np.linalg.norm(Cn - Cb) * 1000, np.degrees(np.arccos(np.clip((np.trace(Rn @ Rb.T) - 1) / 2, -1, 1)))))
mv = np.array(moves); o = np.argsort(out_idx)
# BA can also fail (few features on a plain table, a far background): it then bends the cameras away from each other.
# Check against the object masks (stage 3, <out>/../masks_cand): the rays through the mask centres of all views should meet
# in one point; the median angle by which they miss it (independent of the gauge) is compared, and the AR poses are kept
# when the BA cameras are clearly less consistent than the AR ones.
def ray_miss(Vs):
    md_ = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'masks_cand'); O, D = [], []
    for f, V in Vs:
        p_ = f'{md_}/{f:06d}.png'
        if not os.path.exists(p_): continue
        m_ = cv2.imread(p_, 0) > 127
        if m_.mean() < 0.005 or m_[:4].any() or m_[-4:].any() or m_[:, :4].any() or m_[:, -4:].any(): continue   # whole object only
        ys, xs = np.nonzero(m_); d = V[:3, :3].T @ np.linalg.solve(K, [xs.mean(), ys.mean(), 1.]); O.append(-V[:3, :3].T @ V[:3, 3]); D.append(d / np.linalg.norm(d))
    if len(O) < 20: return None
    O, D = np.array(O), np.array(D); P_ = np.eye(3)[None] - D[:, :, None] * D[:, None]; X = np.linalg.solve(P_.sum(0), np.einsum('nij,nj->i', P_, O))
    return float(np.degrees(np.median(np.arcsin(np.clip(np.linalg.norm(np.einsum('nij,nj->ni', P_, X - O), axis=1) / np.linalg.norm(X - O, axis=1), 0, 1)))))
import cv2
fr_ = [int(os.path.splitext(n)[0]) for n in names]; miss_ar = ray_miss([(f, before[n]) for f, n in zip(fr_, names)]); miss_ba = ray_miss(list(zip(out_idx, out_V)))
use_ar = miss_ar is not None and miss_ba is not None and miss_ba > 1.5 * miss_ar   # the centre measure has a ~2 deg floor (a silhouette centre is not one 3D point): only a clear loss counts
if use_ar:
    by_f = {int(os.path.splitext(n_)[0]): n_ for n_ in names}; out_V = [np.vstack([before[by_f[f]][:3], [0, 0, 0, 1.]]) for f in out_idx]; log(f'BA cameras less consistent with the object masks than the AR poses (rays miss {miss_ba:.2f} vs {miss_ar:.2f} deg): AR poses kept')
np.savez(f'{a.out}/cameras.npz', full_idx=np.array(out_idx)[o], K=np.array(out_K)[o], viewmat=np.array(out_V)[o])
rep = dict(frames=len(out_idx), points=int(tri.num_points3D()), gauge_scale=float(sg), move_mm_median=float(np.median(mv[:, 0])), move_mm_p90=float(np.percentile(mv[:, 0], 90)),
           rot_deg_median=float(np.median(mv[:, 1])), close_move_mm_median=float(np.median([m[0] for f, m in zip(out_idx, moves) if f in close])) if close else None,
           mask_ray_miss_deg_ar=miss_ar, mask_ray_miss_deg_ba=miss_ba, ba_used=not use_ar)
json.dump(rep, open(f'{a.out}/report.json', 'w'), indent=1); log(rep)
