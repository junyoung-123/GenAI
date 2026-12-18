"""Close bites and holes in the object's mask that are the object, not the background: SAM3 leaves out a part that reads as another thing
(a bag's printed chocolate bar at its edge: a bite out of the bag, and Hunyuan3D made a hole there on every seed). Candidates: what a
closing (8 % of the mask's size) and hole filling add; kept where the photo there is unlike the background around the mask (Lab, the
median of a ring outside it; > --de): a mug's handle shows the table through it and stays open. Rewrites the mask in place.
Usage: mask_close.py <photo> <mask.png> [--de 25]"""
import sys, argparse, numpy as np, cv2
from scipy.ndimage import binary_fill_holes
ap = argparse.ArgumentParser(); ap.add_argument('photo'); ap.add_argument('mask'); ap.add_argument('--de', type=float, default=25.0); a = ap.parse_args()
im = cv2.imread(a.photo); m0 = cv2.imread(a.mask, 0); H, W = m0.shape
if im.shape[:2] != (H, W): im = cv2.resize(im, (W, H))
m = m0 > 127
if not m.any(): sys.exit()
ys, xs = np.nonzero(m); s = max(np.ptp(xs), np.ptp(ys)); k = max(5, int(0.08 * s)) | 1
cl = cv2.morphologyEx(np.pad(m, k).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k] > 0
cand = (binary_fill_holes(cl) | binary_fill_holes(m)) & ~m
lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); lab[..., 0] *= 100 / 255; lab[..., 1:] -= 128
r = max(5, int(0.04 * s)); ring = cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool) & ~cv2.dilate(m.astype(np.uint8), np.ones((r | 1, r | 1), np.uint8)).astype(bool)
bg = np.median(lab[ring], 0); add = cand & (np.linalg.norm(lab - bg, axis=2) > a.de)
keep = (binary_fill_holes(m | add) & (cl | binary_fill_holes(m))) & ~m                   # and what that encloses (a white glove printed on the bar)
out = m | keep; cv2.imwrite(a.mask, (out * 255).astype(np.uint8))
print(f'[mask-close] {a.mask}: {keep.sum()} px added ({100 * keep.sum() / m.sum():.2f} % of the mask) where a closing/hole fill met the object\'s colours, not the background\'s', flush=True)
