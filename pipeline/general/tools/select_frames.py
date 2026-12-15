"""Frame selection for any object from a metric phone capture (no object knowledge needed):
  1. sharpness of every video frame (Laplacian variance, relative to its +-15-frame neighbourhood) and camera turn rate
     from the odometry -> blurred / fast-turning frames are dropped
  2. object centre = point closest to all optical axes; gravity up from the AR world (y up)
  3. viewing directions binned around the object (azimuth x elevation); near frames (< --near x median distance) are
     left for close-up detail
  4. extra reconstruction views: round-robin over the direction bins, sharpest first, min frame gap -> even coverage
     hold-out views: one more per covered bin (evaluation only, never baked)
Writes <out>.json {extra, holdout, near, stats} with video frame indices (frames_all/frame_{k+1:04d}.png) + a coverage plot.
Usage: select_frames.py <capture dir> <out.json> [--n 60] [--az 12] [--near 0.6]"""
import json, argparse, numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=60); ap.add_argument('--az', type=int, default=12)
ap.add_argument('--el', default='0,15,35,60,90'); ap.add_argument('--near', type=float, default=0.6); ap.add_argument('--min-sharp', type=float, default=0.7)
ap.add_argument('--max-turn', type=float, default=6.0, help='deg per video frame'); ap.add_argument('--keep-range', type=int, nargs=2, default=None, help='full-frame range of the object state kept (object_states.py): the rest of the video is cut'); ap.add_argument('--gap', type=int, default=4); ap.add_argument('--whole', default=None, help='object masks <dir>/NNNNNN.png (full-frame index, masks_sam3.py) of the candidate frames: keep only frames that show the WHOLE object (mask off the image border)'); ap.add_argument('--exclude', default='', help='comma list of video frames already used (e.g. the stage-2 views)')
a = ap.parse_args(); log = lambda *x: print('[select]', *x, flush=True)
info = json.load(open(f'{a.cap}/capture.json')); v2f = info['video_frame_to_full']
odo = np.genfromtxt(f'{a.cap}/odometry_video.csv', delimiter=',', skip_header=1); n = len(odo)
C = odo[:, 2:5]; Rc = Rot.from_quat(odo[:, 5:9]).as_matrix(); ax = Rc[:, :, 2]                     # camera-to-world, OpenCV: +z = viewing direction
# 1. sharpness + turn rate
sh = np.zeros(n)
for k in range(n):
    g = cv2.imread(f"{a.cap}/frames_full/{v2f[k]:06d}.jpg", cv2.IMREAD_REDUCED_GRAYSCALE_2); g = cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA)
    sh[k] = cv2.Laplacian(g, cv2.CV_32F).var()
rel = np.array([sh[k] / np.median(sh[max(0, k - 15):k + 16]) for k in range(n)])
turn = np.zeros(n); d = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', ax[1:], ax[:-1]), -1, 1))); turn[1:] = np.maximum(turn[1:], d); turn[:-1] = np.maximum(turn[:-1], d)
# 2. object centre: least squares point to all optical axes (robust re-weighting)
w = np.ones(n)
for _ in range(5):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for k in range(n): P = np.eye(3) - np.outer(ax[k], ax[k]); A += w[k] * P; b += w[k] * P @ C[k]
    X = np.linalg.solve(A, b); r = np.linalg.norm(np.cross(X - C, ax), axis=1); w = 1 / (1 + (r / (np.median(r) + 1e-6)) ** 2)
v = C - X; dist = np.linalg.norm(v, axis=1); u = v / dist[:, None]; up = np.array([0, 1., 0])
el = np.degrees(np.arcsin(np.clip(u @ up, -1, 1))); e1 = np.array([1., 0, 0]); e2 = np.cross(up, e1)
azd = np.degrees(np.arctan2(u @ e2, u @ e1)) % 360
facing = np.einsum('ij,ij->i', ax, -u) > np.cos(np.radians(35))                              # object roughly in view
near = dist < a.near * np.median(dist[facing])
elb = np.array([float(x) for x in a.el.split(',')]); ebin = np.clip(np.digitize(el, elb) - 1, 0, len(elb) - 2); abin = (azd // (360 / a.az)).astype(int)
bin_ = ebin * a.az + abin
ok = facing & ~near & (rel >= a.min_sharp) & (turn <= a.max_turn)
if a.keep_range:                                                                               # the part of the video with the object in the state kept (object_states.py): nothing else is used
    inr = np.array([a.keep_range[0] <= v2f[k] <= a.keep_range[1] for k in range(n)]); ok &= inr; near &= inr; log(f'video cut to full frames {a.keep_range[0]}..{a.keep_range[1]}: {(~inr).sum()} frames left out')
usable = np.nonzero(ok)[0].tolist()
if a.whole:                                                                                    # second pass: only frames where the whole object is in view
    import os
    def whole(k):
        p_ = f'{a.whole}/{v2f[k]:06d}.png'
        if not os.path.exists(p_): return False
        m_ = cv2.imread(p_, 0) > 127; return m_.mean() > 0.005 and not (m_[:4].any() or m_[-4:].any() or m_[:, :4].any() or m_[:, -4:].any())
    wh = np.array([ok[k] and whole(k) for k in range(n)]); log(f'whole object in view: {wh.sum()} of {ok.sum()} usable frames'); ok = wh
log(f'{n} video frames: object centre at {X.round(3)}, median distance {np.median(dist[facing]):.2f} m; '
    f'{(~facing).sum()} not facing, {near.sum()} near (close-up), {(rel < a.min_sharp).sum()} blurred, {(turn > a.max_turn).sum()} fast turn -> {ok.sum()} usable')
# 4. round-robin over bins, sharpest first
excl = [int(x) for x in a.exclude.split(',') if x]; taken = list(excl); pick, hold = [], []
cand = {b: sorted(np.nonzero(ok & (bin_ == b))[0], key=lambda k: -rel[k]) for b in np.unique(bin_[ok])}
free = lambda k, g=a.gap: all(abs(k - j) >= g for j in taken)
order = sorted(cand, key=lambda b: len(cand[b]))                                               # rare directions first
while len(pick) < a.n:
    added = False
    for b in order:
        if len(pick) >= a.n: break
        c = next((k for k in cand[b] if free(k)), None)
        if c is not None: pick.append(int(c)); taken.append(c); added = True
    if not added: break
for b in order:                                                                                # hold-out: one per covered bin
    c = next((k for k in cand[b] if free(k, 3)), None)
    if c is not None: hold.append(int(c)); taken.append(c)
# compare with uniform sampling
uni = np.linspace(0, n - 1, a.n).round().astype(int)
cov = lambda ks: len(set(bin_[list(ks)][facing[list(ks)] & ~near[list(ks)]]))
stats = dict(usable=int(ok.sum()), bins_possible=int(len(cand)), bins_selected=cov(pick), bins_uniform=cov(uni),
             sharp_selected=float(np.median(rel[pick])), sharp_uniform=float(np.median(rel[uni])), blurred_uniform=int((rel[uni] < a.min_sharp).sum()),
             elevation_bins_selected=np.bincount(ebin[pick], minlength=len(elb) - 1).tolist(), elevation_bins_uniform=np.bincount(ebin[uni], minlength=len(elb) - 1).tolist())
log(stats)
json.dump(dict(extra=sorted(pick), holdout=sorted(hold), near=np.nonzero(near & facing)[0].tolist(), usable=usable, centre=X.tolist(), stats=stats), open(a.out, 'w'), indent=1)
# coverage plot: azimuth x elevation, grey = all frames, blue = uniform, red = selected, green = hold-out
H, W = 360, 720; img = np.full((H, W, 3), 255, np.uint8)
P = lambda k: (int(azd[k] * 2), int(H - 1 - (el[k] + 90) * 2))
for e in elb: cv2.line(img, (0, int(H - 1 - (e + 90) * 2)), (W, int(H - 1 - (e + 90) * 2)), (220, 220, 220), 1)
for k in range(n): cv2.circle(img, P(k), 2, (200, 200, 200), -1)
for k in uni: cv2.circle(img, P(k), 4, (255, 120, 0), 1)
for k in pick: cv2.circle(img, P(k), 4, (0, 0, 230), -1)
for k in hold: cv2.circle(img, P(k), 4, (0, 170, 0), -1)
cv2.imwrite(a.out.replace('.json', '_coverage.png'), img); log('->', a.out)
