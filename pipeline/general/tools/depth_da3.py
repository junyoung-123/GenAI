"""Per-frame depth of the object with Depth Anything 3, for the fine fit (fit_refine.py --depth): silhouettes cannot see
concave parts (gaps between fingers, recesses); depth can. Each frame is cropped around the object mask (margin 25 %),
DA3 runs on the crop, the depth crop is saved with its box. Only the relative shape is used later (per-frame scale and
offset are solved against the mesh), so DA3's absolute scale does not matter.
Usage (env simfoundry, server): depth_da3.py <ingest dir> <masks dir> <out_dir> --frames F1,F2,... [--res 756]"""
import os, sys, argparse, numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])   # SimFoundry package (set by sf_config.sh / srv)
from simfoundry.models.depth_anything_v3 import DepthAnythingV3
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('cap', 'masks', 'out')]; ap.add_argument('--frames', required=True); ap.add_argument('--res', type=int, default=756); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
da = DepthAnythingV3()
for f in [int(x) for x in a.frames.split(',')]:
    mk = cv2.imread(f'{a.masks}/{f:06d}.png', 0)
    if mk is None or (mk > 127).sum() < 100: continue
    img = np.array(Image.open(f'{a.cap}/frames_full/{f:06d}.jpg').convert('RGB')); H, W = mk.shape
    ys, xs = np.nonzero(mk > 127); cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; hs = max(np.ptp(xs), np.ptp(ys)) * 0.625 + 8
    x0, x1, y0, y1 = int(max(0, cx - hs)), int(min(W, cx + hs)), int(max(0, cy - hs)), int(min(H, cy + hs))
    d = da.infer_depth(img[y0:y1, x0:x1], resolution=a.res)
    np.savez_compressed(f'{a.out}/{f:06d}.npz', depth=d.astype(np.float16), box=np.array([x0, y0, x1, y1]))
    print(f'[da3] {f}: crop {x1 - x0}x{y1 - y0}, depth {np.percentile(d, 5):.3f}..{np.percentile(d, 95):.3f}', flush=True)
