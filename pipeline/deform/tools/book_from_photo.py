"""A book / notebook lying open, from ONE photo: the page (sheet_from_photo.py on one page's mask: size, straightened texture)
and the whole book's mask give the rest, all in the page's own plane (the open book lies flat): the page corners give the
homography photo -> page mm, the book's outline through it gives the cover size and which edge of the page is the spine (the book
continues past it), the rim of the outline around the measured page gives the cover colour and how far the cover reaches past the page (that half only: the other half of an open book often lifts off the table).
The cover's thickness and the block of pages under the flipped leaves are priors (one photo from above does not show them): marked.
Usage: book_from_photo.py <photo> <page sheet dir (sheet.json, rectified.jpg)> <book mask .png> <out dir> [--cover-mm 2] [--block-mm 4]
Writes <out dir>/book.json, book_check.jpg; links <out dir>/sheet -> the page sheet dir"""
import os, json, argparse, numpy as np, cv2
from PIL import Image, ImageOps
ap = argparse.ArgumentParser(); ap.add_argument('photo'); ap.add_argument('sheet'); ap.add_argument('mask'); ap.add_argument('out')
ap.add_argument('--cover-mm', type=float, default=2.0); ap.add_argument('--block-mm', type=float, default=8.0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
im = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB')), cv2.COLOR_RGB2BGR)
S = json.load(open(f'{a.sheet}/sheet.json')); pw, ph = S['size_mm']; Q = np.float32(S['corners_px'])   # page corners: TL, TR, BR, BL (page's own up)
mk = cv2.imread(a.mask, 0) > 127
if mk.shape != im.shape[:2]: mk = cv2.resize(mk.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
n, lab, st, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), 8); mk = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
Hp = cv2.getPerspectiveTransform(Q, np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]))           # photo -> page mm
c = max(cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea).reshape(-1, 1, 2).astype(np.float32)
B = cv2.perspectiveTransform(c, Hp).reshape(-1, 2); x0, y0 = np.percentile(B, 2, 0); x1, y1 = np.percentile(B, 98, 0)   # robust to a ribbon / a stray pixel
spine = 'right' if (x0 + x1) / 2 > pw / 2 else 'left'                                           # the book goes on past the spine
sx = pw if spine == 'right' else 0.0                                                            # spine line x in page mm
h = (B[:, 0] - sx) * (1 if spine == 'left' else -1) > 0                                         # the outline on the measured page's half only: the other
hp = B[h & (B[:, 0] > 0.1 * pw) & (B[:, 0] < 0.9 * pw)]                                         # half often lifts off the table (open book) and stretches
mx = float(np.clip(-np.percentile(B[h, 0], 2) if spine == 'right' else np.percentile(B[h, 0], 98) - pw, 0, 0.15 * pw))   # cover past the outer edge
mt = float(np.clip(-np.percentile(hp[:, 1], 2), 0, 0.15 * ph)) if len(hp) else 0.0; mb = float(np.clip(np.percentile(hp[:, 1], 98) - ph, 0, 0.15 * ph)) if len(hp) else 0.0
cw = pw + mx; ch = ph + mt + mb                                                                 # one cover half; never smaller than the page
pages = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]); mirror = np.c_[2 * sx - pages[:, 0], pages[:, 1]].astype(np.float32)
Hi = np.linalg.inv(Hp); off = np.zeros(mk.shape, np.uint8); half = np.zeros(mk.shape, np.uint8); W_ = 0.5 * pw   # the cover: the rim of the book outline
cv2.fillPoly(off, [np.round(cv2.perspectiveTransform(pages[None], Hi)[0]).astype(np.int32)], 1)                     # around the measured page (its half)
hx = np.float32([[sx, -W_], [sx - 2 * W_ if spine == 'right' else sx + 2 * W_, -W_], [sx - 2 * W_ if spine == 'right' else sx + 2 * W_, ph + W_], [sx, ph + W_]])
cv2.fillPoly(half, [np.round(cv2.perspectiveTransform(hx[None], Hi)[0]).astype(np.int32)], 1); r_ = max(3, mk.shape[1] // 500)
off = cv2.dilate(off, np.ones((2 * r_ + 1,) * 2, np.uint8)); cov = cv2.erode(mk.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~off.astype(bool) & half.astype(bool)
if cov.sum() > 500:
    px = im[cov].astype(np.float32); lu = px @ [0.114, 0.587, 0.299]; rgb = np.median(px[lu <= np.percentile(lu, 15)], 0)[::-1]   # darkest 15%: the rim is mostly the pages' cut edge and table, the cover a thin strip
    csrc = f'photo: median of the darkest 15% of {int(cov.sum())} px of the outline rim around the measured page'
else: rgb = np.percentile(im[mk].reshape(-1, 3), 10, 0)[::-1]; csrc = 'photo: darkest tenth inside the book outline (cover hardly visible)'
outside = ~cv2.dilate(mk.astype(np.uint8), np.ones((2 * r_ * 8 + 1,) * 2, np.uint8)).astype(bool)   # the table around the book (the scene's table in that colour)
trgb = np.median(im[outside].reshape(-1, 3), 0)[::-1] if outside.sum() > 1000 else np.array([200, 200, 200])
tex = cv2.imread(f'{a.sheet}/rectified.jpg'); prgb = np.median(tex.reshape(-1, 3), 0)[::-1]
info = dict(spine=spine, page_mm=[pw, ph], cover_mm=[round(cw, 1), round(ch, 1)], cover_rgb=[int(x) for x in rgb], page_rgb=[int(x) for x in prgb], table_rgb=[int(x) for x in trgb],
            cover_thickness_mm=a.cover_mm, block_mm=a.block_mm, source=dict(page=S['size_source'], cover_size='photo: the book outline past the measured page (its half, page scale)',
            cover_colour=csrc, spine='photo: the side the book outline goes on past the page', cover_thickness='prior', block='prior (pages under the flipped leaves)', table='photo: median around the book outline'))
json.dump(info, open(f'{a.out}/book.json', 'w'), indent=1)
if not os.path.exists(f'{a.out}/sheet'): os.symlink(os.path.abspath(a.sheet), f'{a.out}/sheet')
vis = im.copy(); vis[cov] = (0.5 * vis[cov] + [0, 0, 127]).astype(np.uint8); cv2.polylines(vis, [np.round(Q).astype(np.int32)], True, (0, 255, 0), max(3, im.shape[1] // 300))
cv2.polylines(vis, [np.round(cv2.perspectiveTransform(mirror[None], Hi)[0]).astype(np.int32)], True, (255, 128, 0), max(3, im.shape[1] // 300))
cv2.imwrite(f'{a.out}/book_check.jpg', cv2.resize(vis, None, fx=1000 / max(im.shape[:2]), fy=1000 / max(im.shape[:2])))
print(f'[book-photo] {info}', flush=True)
