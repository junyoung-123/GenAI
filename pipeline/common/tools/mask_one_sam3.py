"""Mask of the object in ONE photo with SAM3 (text prompt = the object's name), any object: the instance with the best score,
largest piece, small gaps closed, holes filled (a white sheet on a white table: printing inside must not cut it).
Usage (env simfoundry, server): mask_one_sam3.py <photo> <out mask.png> --prompt "pamphlet" [--conf 0.3] [--pieces 1]"""
import os, sys, argparse, numpy as np, cv2
from PIL import Image, ImageOps
sys.path.insert(0, os.environ['SF_SIMFOUNDRY']); from simfoundry.models.sam_v3 import SAM3
ap = argparse.ArgumentParser(); ap.add_argument('photo'); ap.add_argument('out'); ap.add_argument('--prompt', required=True); ap.add_argument('--conf', type=float, default=0.3)
ap.add_argument('--pieces', type=int, default=0, help='1: every instance and piece as it is (a thin thing seen in parts, e.g. a hanger partly behind the object), no hole filling'); a = ap.parse_args()
img = ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB'); masks, boxes, scores = SAM3(confidence_threshold=a.conf).predict_segmentation(img, a.prompt)
if not len(masks): raise SystemExit(f'[sam3-one] no "{a.prompt}" found')
i = int(np.argmax([float(s) for s in scores])); m8 = (np.asarray(masks[i, 0]) > 0.5).astype(np.uint8)
if a.pieces:
    m8 = (np.asarray(masks[:, 0]) > 0.5).any(0).astype(np.uint8); cv2.imwrite(a.out, m8 * 255)
    raise SystemExit(print(f'[sam3-one] "{a.prompt}": {len(masks)} instances (all pieces), best score {float(scores[i]):.2f}, area {m8.mean() * 100:.1f}% -> {a.out}', flush=True))
n, lab, st, _ = cv2.connectedComponentsWithStats(m8, 8)
if n > 1: m8 = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
pad = cv2.copyMakeBorder(m8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0); ff = pad.copy(); cv2.floodFill(ff, None, (0, 0), 1); m8 = ((m8 > 0) | (ff[1:-1, 1:-1] == 0)).astype(np.uint8)
cv2.imwrite(a.out, m8 * 255); print(f'[sam3-one] "{a.prompt}": {len(masks)} instances, best score {float(scores[i]):.2f}, area {m8.mean() * 100:.1f}% -> {a.out}', flush=True)
