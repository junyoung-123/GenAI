"""Depth of the object in ONE photo with Depth Anything 3 (one-photo input): soft_shape.py uses it to tell the front of the AI shape
from its back (a box-like outline is the same seen from either side; the recesses the photo shows are not). The photo is cropped
around the object mask (margin 25 %), DA3 runs on the crop, the crop's depth is saved with its box. Only its relative shape is used.
Usage (env simfoundry, server): depth_one_da3.py <photo> <mask> <out.npz> [--res 756]"""
import os, sys, argparse, numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])
from simfoundry.models.depth_anything_v3 import DepthAnythingV3
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('photo', 'mask', 'out')]; ap.add_argument('--res', type=int, default=756); a = ap.parse_args()
img = np.array(Image.open(a.photo).convert('RGB')); H, W = img.shape[:2]
mk = cv2.resize(cv2.imread(a.mask, 0), (W, H), interpolation=cv2.INTER_NEAREST) > 127
ys, xs = np.nonzero(mk); cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; hs = max(np.ptp(xs), np.ptp(ys)) * 0.625 + 8
x0, x1, y0, y1 = int(max(0, cx - hs)), int(min(W, cx + hs)), int(max(0, cy - hs)), int(min(H, cy + hs))
d = DepthAnythingV3().infer_depth(img[y0:y1, x0:x1], resolution=a.res)
np.savez_compressed(a.out, depth=d.astype(np.float32), box=np.array([x0, y0, x1, y1]))
print(f'[da3-one] crop {x1 - x0}x{y1 - y0}, depth {np.percentile(d, 5):.3f}..{np.percentile(d, 95):.3f} -> {a.out}', flush=True)
