"""The photo with a holder (a hanger, a hand, a clip: photo_holder.py + SAM3) taken out: its pixels, a little wider, filled in from
around them (OpenCV inpainting), so neither the AI shape nor the texture carries it. Same step for every object.
Usage: photo_clean.py <photo> <holder mask.png> <out.png>"""
import sys, numpy as np, cv2
from PIL import Image, ImageOps
im = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(sys.argv[1])).convert('RGB')), cv2.COLOR_RGB2BGR); mk = cv2.imread(sys.argv[2], 0) > 127
if mk.shape != im.shape[:2]: mk = cv2.resize(mk.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
r = max(2, int(round(0.006 * max(im.shape[:2])))); mk = cv2.dilate(mk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))   # its soft edge too
out = cv2.inpaint(im, mk, r, cv2.INPAINT_TELEA); cv2.imwrite(sys.argv[3], out)
print(f'[photo-clean] holder {mk.mean() * 100:.1f}% of the photo filled in -> {sys.argv[3]}', flush=True)
