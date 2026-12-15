"""RGBA crops (alpha = object mask, square, 10% margin, 518 px) of N whole-object frames spread around the object, for
image-conditioned generators (TRELLIS). Picks frames 15-50 deg above the object, evenly in azimuth, sharpest first.
Usage: make_crops.py <ingest dir> <views dir> <out_dir> [--n 4]"""
import os, json, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('views'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=4); ap.add_argument('--size', type=int, default=518); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); V = np.load(f'{a.views}/views.npz'); ctr = np.array(json.load(open(f'{a.cap}/frame_select.json'))['centre'])
cand = []
for j, f in enumerate(V['full_idx']):
    if not V['whole'][j] or V['holdout'][j]: continue
    c = -V['viewmat'][j][:3, :3].T @ V['viewmat'][j][:3, 3]; d = c - ctr; el = np.degrees(np.arcsin(d[1] / np.linalg.norm(d))); az = np.degrees(np.arctan2(d[2], d[0])) % 360
    if 15 <= el <= 50:
        g = cv2.imread(f'{a.views}/images/{f:06d}.jpg', 0); cand.append((az, cv2.Laplacian(cv2.resize(g, (640, 360)), cv2.CV_32F).var(), int(f)))
out = []
for k in range(a.n):
    lo, hi = 360 * k / a.n, 360 * (k + 1) / a.n; c = [x for x in cand if lo <= x[0] < hi]
    if c: out.append(max(c, key=lambda x: x[1])[2])
for f in out:
    img = cv2.imread(f'{a.views}/images/{f:06d}.jpg'); mk = cv2.imread(f'{a.views}/masks/{f:06d}.png', 0) > 127
    ys, xs = np.nonzero(mk); cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; s = int(max(np.ptp(xs), np.ptp(ys)) * 1.2 / 2)
    rgba = np.dstack([img, mk.astype(np.uint8) * 255]); pad = cv2.copyMakeBorder(rgba, s, s, s, s, cv2.BORDER_CONSTANT, value=0)
    cv2.imwrite(f'{a.out}/{f:06d}.png', cv2.resize(pad[int(cy):int(cy) + 2 * s, int(cx):int(cx) + 2 * s], (a.size, a.size), interpolation=cv2.INTER_AREA))
print('[crops]', out)
