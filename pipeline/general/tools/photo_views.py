"""Real capture frames as texture-bake targets (same layout as gs_render_views.py: NNN.png RGBA + cams.npz), for any
object: the mesh texture is fitted to the PHOTOS seen through the fitted cameras, not to Gaussian renders (those carry
view-dependent reflections baked as smears, duplicated thin features and needle-like splats at the edges).
Frames: the fit's corrected cameras whose silhouette IoU is at least --min-iou (--iou: the fine fit's per-view IoU), minus bad frames,
spread evenly over the capture (at most --n). Alpha = the object mask eroded by --erode px (no background or contact shadow at the rim: views that see that part
squarely, inside their mask, give its colour).
Usage: photo_views.py <fit dir (cameras_corrected.npz, iou_per_view.npy, bad_frames.json)> <frames dir> <masks dir> <out dir>
       [--n 90] [--scale 0.5] [--min-iou 0.95] [--erode 8] [--iou iou_refine_per_view.npy]"""
import os, json, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('fit', 'frames', 'masks', 'out')]; ap.add_argument('--n', type=int, default=90); ap.add_argument('--scale', type=float, default=0.5)
ap.add_argument('--min-iou', type=float, default=0.95); ap.add_argument('--erode', type=int, default=8); ap.add_argument('--iou', default='', help='per-view IoU of the fine fit (fit_refine iou_refine_per_view.npy); default <fit>/iou_per_view.npy'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
C = np.load(f'{a.fit}/cameras_corrected.npz'); fr = [int(f) for f in C['full_idx']]; ok = np.ones(len(fr), bool)
ip = a.iou or f'{a.fit}/iou_per_view.npy'
if os.path.exists(ip):
    iou = np.load(ip)
    if iou.ndim == 2: m_ = {int(r[0]): r[-1] for r in iou}; ok &= np.array([m_.get(f, 0.0) >= a.min_iou for f in fr])   # [frame, (IoU before,) IoU] of the frames the fit used
    elif len(iou) == len(fr): ok &= iou >= a.min_iou
if os.path.exists(f'{a.fit}/bad_frames.json'):
    bad = json.load(open(f'{a.fit}/bad_frames.json')); bad = bad if isinstance(bad, list) else [x for v in bad.values() if isinstance(v, list) for x in v]
    ok &= ~np.isin(fr, [int(b) for b in bad])
ok &= np.array([os.path.exists(f'{a.frames}/{f:06d}.jpg') and os.path.exists(f'{a.masks}/{f:06d}.png') for f in fr])
idx = np.nonzero(ok)[0]; idx = idx[np.unique(np.linspace(0, len(idx) - 1, min(a.n, len(idx))).astype(int))]
K_, VM = [], []; ker = np.ones((2 * a.erode + 1,) * 2, np.uint8)
for i, j in enumerate(idx):
    f = fr[j]; img = cv2.imread(f'{a.frames}/{f:06d}.jpg'); mk = cv2.imread(f'{a.masks}/{f:06d}.png', 0)
    if mk.shape != img.shape[:2]: mk = cv2.resize(mk, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    mk = cv2.erode((mk > 127).astype(np.uint8) * 255, ker); H, W = img.shape[:2]; h, w = int(H * a.scale), int(W * a.scale)
    rgba = np.dstack([cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(mk, (w, h), interpolation=cv2.INTER_AREA)])
    cv2.imwrite(f'{a.out}/{i:03d}.png', rgba); K = C['K'][j].copy(); K[:2] *= a.scale; K_.append(K); VM.append(C['viewmat'][j])
np.savez(f'{a.out}/cams.npz', K=np.array(K_), viewmat=np.array(VM), W=w, H=h, frames=np.array([fr[j] for j in idx]))
print(f'[photo-views] {len(idx)} of {len(fr)} fitted frames (IoU >= {a.min_iou}) -> {a.out}', flush=True)
