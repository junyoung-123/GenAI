"""Does the object keep one shape through the capture? A lid closed, a door opened or the object moved half-way makes
a block of frames disagree with the rest, and every later stage (one shape fitted to all frames) would suffer.
For any object: the best placed AI shape (place_init.py) explains the frames of the object's main state; per frame its
silhouette IoU against the SAM3 mask is a time series. Single bad frames are broken cameras (handled later); a run of
frames that the shape clearly cannot explain is another state. The frames (in time order) are cut by binary
segmentation where the median IoU of a block drops by more than --drop against the rest; the longest state is kept.
Writes <out.json> {states: [[first, last, n_frames, median_iou]], keep: [first, last], other_frames: [...]}.
Usage: object_states.py <place.json> <out.json> [--min-frames 10] [--drop 0.15]"""
import json, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('place'); ap.add_argument('out'); ap.add_argument('--min-frames', type=int, default=10); ap.add_argument('--drop', type=float, default=0.15); ap.add_argument('--trim', nargs=2, type=int, default=None, help='second pass (shape placed on the kept state only): drop the frames at these range ends that the shape clearly misses (the object moving between states)'); a = ap.parse_args()
pv = json.load(open(a.place))['per_view']; fr = np.array(pv['frames']); y = np.array(pv['iou_rigid']); o = np.argsort(fr); fr, y = fr[o], y[o]; n = len(fr)
if 'whole' in pv and np.sum(pv['whole']) >= 2 * a.min_frames:                   # a close-up cut by the image border scores lower without
    w_ = np.array(pv['whole'])[o]; fr, y = fr[w_], y[w_]; n = len(fr)               # another state: only frames with the whole object judge
if a.trim:
    lo_i, hi_i = 0, n - 1; med = np.median(y)
    while lo_i < hi_i and a.trim[0] > 0 and y[lo_i] < med - a.drop: lo_i += 1
    while hi_i > lo_i and a.trim[1] < 10 ** 9 and y[hi_i] < med - a.drop: hi_i -= 1
    keep = [int(fr[lo_i]) if lo_i else a.trim[0], int(fr[hi_i]) if hi_i < n - 1 else a.trim[1]]
    json.dump(dict(keep=keep, other_frames=[int(f) for f in fr if not keep[0] <= f <= keep[1]]), open(a.out, 'w'), indent=1)
    print(f'[states] frames of the object moving at the cut, left out too: {[int(f) for f in fr if not keep[0] <= f <= keep[1]]}', flush=True); raise SystemExit
k = 3; ys = np.array([np.median(y[max(0, i - k):i + k + 1]) for i in range(n)])     # a single broken camera does not make a state
def split(lo, hi, out):
    if hi - lo < 2 * a.min_frames: out.append((lo, hi)); return
    t = max(range(lo + a.min_frames, hi - a.min_frames + 1), key=lambda t: abs(np.median(ys[lo:t]) - np.median(ys[t:hi])))
    if abs(np.median(ys[lo:t]) - np.median(ys[t:hi])) > a.drop: split(lo, t, out); split(t, hi, out)   # the shape explains one side clearly worse
    else: out.append((lo, hi))
seg = []; split(0, n, seg); seg.sort()
states = [[int(fr[lo]), int(fr[hi - 1]), hi - lo, round(float(np.median(y[lo:hi])), 3)] for lo, hi in seg]
best = max(states, key=lambda s: s[3]); main = [s for s in states if s[3] >= best[3] - a.drop]   # the states the shape explains (its own state, maybe split by noise)
lo_f, hi_f = min(s[0] for s in main), max(s[1] for s in main)
if len(main) == len(states): keep = [0, 10 ** 9]                                     # one state: everything is kept
else:                                                                               # the longest run of explained states
    keep = [lo_f, hi_f]; runs, cur = [], []
    for s in states:
        if s in main: cur.append(s)
        else:
            if cur: runs.append(cur)
            cur = []
    if cur: runs.append(cur)
    r = max(runs, key=lambda r: sum(s[2] for s in r)); keep = [r[0][0], r[-1][1]]
    nxt = [s[0] for s in states if s[0] > keep[1]]; prv = [s[1] for s in states if s[1] < keep[0]]
    keep = [(max(prv) + 1) if prv else 0, (min(nxt) - 1) if nxt else 10 ** 9]
json.dump(dict(states=states, keep=keep, other_frames=[int(f) for f in fr if not keep[0] <= f <= keep[1]]), open(a.out, 'w'), indent=1)
print(f'[states] {len(states)} state(s) [first, last, frames, median IoU of the placed shape]: {states}; keeping frames {keep[0]}..{min(keep[1], int(fr.max()))}', flush=True)
