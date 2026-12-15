"""Photos of the object for the VLM: --n views from directions spread around the object (azimuth sectors of 360/n deg,
camera 10-55 deg above the object), in each sector the frame where the object is sharpest and largest; whole object in
view only (views.npz 'whole': broken cameras and frames of another object state are already out). Cropped square
around the object mask (20 % margin).
Usage: vlm_crops.py <frames dir> <masks dir> <views.npz> <out_dir> [--n 4]"""
import os, json, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('frames', 'masks', 'views', 'out')]; ap.add_argument('--n', type=int, default=4); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
v = np.load(a.views); idx = np.nonzero(v['whole'])[0]; ctr = np.array(json.load(open(os.path.join(os.path.dirname(os.path.abspath(a.frames)), 'frame_select.json')))['centre'])
def crop(f):
    im = cv2.imread(f'{a.frames}/{f:06d}.jpg'); mk = cv2.imread(f'{a.masks}/{f:06d}.png', 0) > 127; ys, xs = np.nonzero(mk)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2; s = int(max(np.ptp(xs), np.ptp(ys)) * 0.6)
    return im[max(cy - s, 0):cy + s, max(cx - s, 0):cx + s], mk.mean()
cand = []
for j in idx:
    f = int(v['full_idx'][j]); Vm = v['viewmat'][j]; c = -Vm[:3, :3].T @ Vm[:3, 3]; d = c - ctr
    el = np.degrees(np.arcsin(d[1] / np.linalg.norm(d))); az = np.degrees(np.arctan2(d[2], d[0])) % 360
    if not 10 <= el <= 55 or not os.path.exists(f'{a.masks}/{f:06d}.png'): continue
    cr, area = crop(f); g = cv2.cvtColor(cv2.resize(cr, (512, 512)), cv2.COLOR_BGR2GRAY)
    cand.append((az, f, cv2.Laplacian(g, cv2.CV_64F).var() * np.sqrt(area)))        # sharp and large
pick = []
for k in range(a.n):                                                                # one per azimuth sector: different sides of the object
    c_ = [x for x in cand if 360 * k / a.n <= x[0] < 360 * (k + 1) / a.n]
    if c_: pick.append(max(c_, key=lambda x: x[2])[1])
for f in pick: cv2.imwrite(f'{a.out}/{f:06d}.jpg', crop(f)[0])
print(f'[vlm-crops] {len(pick)} photos from {a.n} directions: frames {pick} -> {a.out}', flush=True)
