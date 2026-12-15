"""Simulation sheet of a flat paper-like object (leaflet, paper, card, cloth) from ONE photo, for any such object.
A sheet lying flat is a rectangle: its four corners in the photo give the homography to its own plane, so the photo
straightened is its texture. One photo has no scale and its perspective hides the aspect ratio, so the size is a PRIOR
(marked): --size-mm "W,H" if known, else the standard paper size (ISO A3-A6, letter, DL leaflet) whose aspect ratio is
closest to the one measured from the corners with the perspective removed (rectangle rectification: focal length\nfrom the four corners, else EXIF, else a phone's typical field of view).
Corners: --corners "x,y;x,y;x,y;x,y" if given, else from --mask (SAM3 mask of the sheet, mask_one_sam3.py), else the largest 4-sided outline in the photo (the sheet against its
background: edges, closed, approximated to a quadrilateral covering >= --min-area of the photo, not touching the photo's
edge: the sheet is wholly in the photo, the table around it is not).
Not a rectangle (a garment, a towel lying crumpled: the mask fills its quadrilateral < --rect-fill): OUTLINE MODE, one layer over the\nobject's outline as the photo shows it (front view, no straightening), scale from --size-mm W,H (measured, each axis) or --long-mm (a prior).\nWrites <out dir>/sheet.glb (textured, y up), sheet.npz (V, F, UV, thickness, spacing), sheet.json, rectified.jpg, corners.jpg —
the same as sheet_mesh.py, so cloth_demo.py takes it as is.
Usage: sheet_from_photo.py <photo> <out dir> [--size-mm 210,297] [--corners ...] [--cells 64] [--tex 1024]"""
import os, json, argparse, numpy as np, cv2, trimesh
from PIL import Image, ImageOps
ap = argparse.ArgumentParser(); ap.add_argument('photo'); ap.add_argument('out'); ap.add_argument('--size-mm', default=''); ap.add_argument('--corners', default=''); ap.add_argument('--mask', default='', help='the sheet\'s mask (mask_one_sam3.py): corners from its outline')
ap.add_argument('--flat-rect', type=int, default=0, help='1: the kind is a rectangle laid flat (a comforter, a blanket) but the photo shows it draped: outline mode over the whole box (measured W x H), not the draped outline');
ap.add_argument('--cells', type=int, default=64); ap.add_argument('--max-spacing-mm', type=float, default=0, help='mesh spacing at most this (a third of the bending length: the stiffness calibration strip must bend over several cells)'); ap.add_argument('--tex', type=int, default=1024); ap.add_argument('--min-area', type=float, default=0.08)
ap.add_argument('--thickness-mm', type=float, default=0.1); ap.add_argument('--long-mm', type=float, default=0, help='outline mode, no measured size: the object\'s longer side in mm (a prior: one photo has no scale)'); ap.add_argument('--rect-fill', type=float, default=0.93, help='mask filling its quadrilateral less than this: not a rectangle -> outline mode'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
im = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB')), cv2.COLOR_RGB2BGR); H0, W0 = im.shape[:2]
def order(q):                                                                      # top-left, top-right, bottom-right, bottom-left
    q = np.asarray(q, np.float32); c = q.mean(0); ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]); q = q[np.argsort(ang)]
    k = np.argmin(q.sum(1)); return np.roll(q, -k, 0)
def outline(mk):                                                                    # OUTLINE MODE: the object as it shows in the photo (seen from the front,
    if a.long_mm <= 0 and not a.size_mm: raise SystemExit('[sheet-photo] not a rectangle: give its size, --size-mm W,H (measured) or --long-mm (one photo has no scale)')   # roughly flat): one
    n, lab, st, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), 8); mk = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])     # layer over its outline,
    ys, xs = np.nonzero(mk); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; mk = mk[y0:y1, x0:x1]; crop = im[y0:y1, x0:x1].copy()   # texture = the photo
    hpx, wpx = mk.shape
    if a.size_mm:                                                                   # measured W (across the photo) x H (up the photo): each axis to its own size
        sw_, sh_ = [float(x) for x in a.size_mm.split(',')[:2]]; mx_, mz_ = sw_ / wpx, sh_ / hpx   # (a sheet lying on a bed is seen foreshortened: its outline
        size_src_ = f'measured {sw_:.0f} x {sh_:.0f} mm (W across the photo, H up it), each axis scaled to it'   # spread back to its real size)
    else: mx_ = mz_ = a.long_mm / max(hpx, wpx); size_src_ = f'prior: longer side {a.long_mm:.0f} mm given (one photo has no scale)'
    mmpx = max(mx_, mz_); tsp = max(wpx * mx_, hpx * mz_) / a.cells                 # spacing: the longer real side over --cells, at most --max-spacing-mm
    if a.max_spacing_mm > 0: tsp = min(tsp, a.max_spacing_mm)
    k = max(2, int(tsp / mmpx))
    gu, gv = np.meshgrid(np.arange(0, wpx, k), np.arange(0, hpx, k)); inside = mk[gv, gu] if not a.flat_rect else np.ones(gu.shape, bool)   # flat rectangle: every cell (the draped
                                                                                     # outline gave ragged ends and the overhang's shape as the sheet's)
    idx = -np.ones(gu.shape, int); idx[inside] = np.arange(inside.sum())
    V = np.c_[(gu[inside] - wpx / 2) * mx_ / 1000, np.zeros(inside.sum()), (gv[inside] - hpx / 2) * mz_ / 1000]; UV = np.c_[(gu[inside] + 0.5) / wpx, 1 - (gv[inside] + 0.5) / hpx]
    F = []
    for r in range(gu.shape[0] - 1):
        for c_ in range(gu.shape[1] - 1):
            q = idx[r, c_], idx[r, c_ + 1], idx[r + 1, c_ + 1], idx[r + 1, c_]
            if min(q) >= 0: F += [(q[0], q[2], q[1]), (q[0], q[3], q[2])]
    F = np.array(F); comp = trimesh.graph.connected_components(trimesh.Trimesh(V, F, process=False).face_adjacency, nodes=np.arange(len(F))); F = F[np.sort(max(comp, key=len))]
    used = np.unique(F); ui = -np.ones(len(V), int); ui[used] = np.arange(len(used)); V, F, UV = V[used], ui[F], UV[used]
    tex = cv2.inpaint(crop, (~mk).astype(np.uint8), 5, cv2.INPAINT_TELEA) if (~mk).any() else crop          # past the outline: no background in the filtering
    s_ = a.tex / max(hpx, wpx); tex = cv2.resize(tex, (int(wpx * s_), int(hpx * s_)), interpolation=cv2.INTER_AREA); cv2.imwrite(f'{a.out}/rectified.jpg', tex)
    vis = im.copy(); cv2.drawContours(vis, [cv2.findContours(np.pad(mk, ((y0, im.shape[0] - y1), (x0, im.shape[1] - x1))).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]], -1, (0, 0, 255), max(3, im.shape[1] // 300))
    cv2.imwrite(f'{a.out}/corners.jpg', cv2.resize(vis, None, fx=1000 / max(im.shape[:2]), fy=1000 / max(im.shape[:2])))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(cv2.cvtColor(tex, cv2.COLOR_BGR2RGB)), metallicFactor=0.0, roughnessFactor=0.8, doubleSided=True)
    trimesh.Trimesh(V, F, visual=trimesh.visual.TextureVisuals(uv=UV, material=mat), process=False).export(f'{a.out}/sheet.glb')
    np.savez(f'{a.out}/sheet.npz', V=V, F=F, UV=UV, thickness=a.thickness_mm / 1000, spacing=k * mmpx / 1000)
    sz = np.ptp(V[:, [0, 2]], 0) * 1000; info = dict(mode='outline (not a rectangle: one layer over the photo\'s outline, seen from the front)' if not a.flat_rect else 'flat rectangle (the kind laid flat; the photo shows it draped: its box, texture over it, past the outline filled in)', size_mm=[round(float(x), 1) for x in sz],
        size_source=size_src_, area_cm2=round(float(trimesh.Trimesh(V, F).area) * 1e4, 1), thickness_mm=a.thickness_mm,
        spacing_mm=round(k * mmpx, 2), vertices=len(V), triangles=len(F))
    json.dump(info, open(f'{a.out}/sheet.json', 'w'), indent=1); print(f'[sheet-photo] {info} -> {a.out}/sheet.glb', flush=True)
if a.corners: Q = order([[float(v) for v in p.split(',')] for p in a.corners.split(';')]); how = 'given'
elif a.mask:                                                                        # outline of the mask -> quadrilateral (corners refined on the outline)
    mk = cv2.resize(cv2.imread(a.mask, 0), (W0, H0), interpolation=cv2.INTER_NEAREST) > 127
    c = max(cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea); hull = cv2.convexHull(c); p = None
    for eps in np.linspace(0.005, 0.1, 40):
        p = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(p) <= 4: break
    fill_ = cv2.contourArea(c) / max(cv2.contourArea(p.reshape(-1, 2).astype(np.float32)), 1) if p is not None and len(p) == 4 else 0
    if abs(1 - fill_) > 1 - a.rect_fill: outline(mk); raise SystemExit(0)          # outline and quadrilateral differ (either way): not a rectangle                        # not a flat rectangle (a garment ...): the outline as it is
    Q = order(p.reshape(4, 2)); how = f'mask outline (fills its quadrilateral {fill_ * 100:.0f}%)'
else:
    s = 1200 / max(H0, W0); sm = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); best = None
    g = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)
    cands = [cv2.dilate(cv2.Canny(g, lo, 3 * lo), np.ones((5, 5), np.uint8)) for lo in (20, 40, 80)]
    for ch in range(3):                                                             # the sheet as a region differing from the background
        _, t = cv2.threshold(cv2.GaussianBlur(lab[..., ch], (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); cands += [t, 255 - t]
    for e in cands:
        cs, _ = cv2.findContours(cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            ar = cv2.contourArea(c)
            if ar < a.min_area * sm.shape[0] * sm.shape[1] or ar > 0.97 * sm.shape[0] * sm.shape[1]: continue
            hull = cv2.convexHull(c); p = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(p) != 4: continue
            bx, by, bw, bh = cv2.boundingRect(p); mg = 0.01 * max(sm.shape[:2])
            if bx < mg or by < mg or bx + bw > sm.shape[1] - mg or by + bh > sm.shape[0] - mg: continue   # touches the photo's edge: the table, not the sheet
            fill = ar / max(cv2.contourArea(p), 1)                                  # a real sheet fills its quadrilateral
            sc_ = ar * fill ** 4
            if best is None or sc_ > best[0]: best = (sc_, p.reshape(4, 2) / s, fill)
    if best is None: raise SystemExit('[sheet-photo] no 4-sided outline found: give --corners "x,y;x,y;x,y;x,y" (pixels of the photo)')
    Q = order(best[1]); how = f'found (outline fills its quadrilateral {best[2] * 100:.0f}%)'
sides = [np.linalg.norm(Q[(i + 1) % 4] - Q[i]) for i in range(4)]; wq, hq = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
def true_aspect(Q, W, H):                                                          # width / height of the real rectangle from its image (Zhang & He,
    u0, v0 = W / 2, H / 2; m1, m2, m4, m3 = [np.r_[q, 1.0] for q in Q]             # whiteboard rectification): focal from the corners, else the phone's
    k2 = np.cross(m1, m4) @ m3 / (np.cross(m2, m4) @ m3); k3 = np.cross(m1, m4) @ m2 / (np.cross(m3, m4) @ m2); n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 ** 2) + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 ** 2)) / (n2[2] * n3[2]) if abs(n2[2] * n3[2]) > 1e-12 else -1
    f = np.sqrt(f2) if f2 > 0 and 0.4 < np.sqrt(f2) / max(W, H) < 3 else None; src = 'focal from the corners'
    if f is None:
        try: e = Image.open(a.photo).getexif().get_ifd(0x8769); f35 = float(e.get(0xA405) or 0)
        except Exception: f35 = 0
        f = (f35 / 36 * max(W, H)) if f35 else 0.8 * max(W, H); src = 'focal from EXIF (35 mm equivalent)' if f35 else 'focal assumed (phone, ~65 deg across)'
    Ai = np.linalg.inv(np.array([[f, 0, u0], [0, f, v0], [0, 0, 1]])); B = Ai.T @ Ai
    return float(np.sqrt((n2 @ B @ n2) / (n3 @ B @ n3))), src, f
whr, fsrc, fpx = true_aspect(Q, W0, H0); asp = max(whr, 1 / whr); wq, hq = whr, 1.0
STD = {'A3': (297, 420), 'A4': (210, 297), 'A5': (148, 210), 'A6': (105, 148), 'letter': (216, 279), 'DL leaflet': (99, 210), 'pocket notebook': (90, 140), 'B6': (125, 176)}
if a.size_mm: sw, sh = [float(x) for x in a.size_mm.split(',')]; size_src = 'given'
else:
    PREF = ['A4', 'letter', 'A5', 'pocket notebook', 'DL leaflet', 'B6', 'A3', 'A6']                          # same aspect (the A sizes): the most common one
    nm = min(STD, key=lambda k: (round(abs(np.log(STD[k][1] / STD[k][0]) - np.log(asp)) / 0.03), PREF.index(k))); sw, sh = STD[nm]
    size_src = f'prior: standard size {nm} (aspect {STD[nm][1] / STD[nm][0]:.3f}, measured {asp:.3f} from the corners, perspective removed, {fsrc}); one photo has no scale'
    if wq > hq: sw, sh = sh, sw
ppm = a.tex / max(sw, sh); tw, th = int(round(sw * ppm)), int(round(sh * ppm))
Hm = cv2.getPerspectiveTransform(Q.astype(np.float32), np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]))
tex = cv2.warpPerspective(im, Hm, (tw, th), flags=cv2.INTER_AREA if max(W0, H0) > 2 * a.tex else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
cv2.imwrite(f'{a.out}/rectified.jpg', tex, [cv2.IMWRITE_JPEG_QUALITY, 92])
vis = im.copy(); cv2.polylines(vis, [Q.astype(np.int32)], True, (0, 0, 255), max(3, W0 // 300)); cv2.imwrite(f'{a.out}/corners.jpg', cv2.resize(vis, None, fx=1000 / max(W0, H0), fy=1000 / max(W0, H0)))
# grid in the sheet's plane: x right, z towards the viewer of the photo's bottom edge (image down), y up; at rest on y = 0
W_, H_ = sw / 1000, sh / 1000; sp = max(W_, H_) / a.cells; sp = min(sp, a.max_spacing_mm / 1000) if a.max_spacing_mm > 0 else sp; nx, nz = max(2, int(round(W_ / sp))), max(2, int(round(H_ / sp)))
xs, zs = np.linspace(-W_ / 2, W_ / 2, nx + 1), np.linspace(-H_ / 2, H_ / 2, nz + 1); X, Z = np.meshgrid(xs, zs)
V = np.c_[X.ravel(), np.zeros(X.size), Z.ravel()]; UV = np.c_[(X.ravel() + W_ / 2) / W_, 1 - (Z.ravel() + H_ / 2) / H_]   # glTF v up: image row 0 at z = -H/2
ii = lambda r, c: r * (nx + 1) + c
F = np.array([t for r in range(nz) for c in range(nx) for t in ((ii(r, c), ii(r + 1, c + 1), ii(r, c + 1)), (ii(r, c), ii(r + 1, c), ii(r + 1, c + 1)))])   # normals +y
mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(cv2.cvtColor(tex, cv2.COLOR_BGR2RGB)), metallicFactor=0.0, roughnessFactor=0.8, doubleSided=True)
m = trimesh.Trimesh(V, F, visual=trimesh.visual.TextureVisuals(uv=UV, material=mat), process=False); m.export(f'{a.out}/sheet.glb')
np.savez(f'{a.out}/sheet.npz', V=V, F=F, UV=UV, thickness=a.thickness_mm / 1000, spacing=sp)
info = dict(size_mm=[sw, sh], size_source=size_src, corners=how, corners_px=np.round(Q, 1).tolist(), area_cm2=round(sw * sh / 100, 1), thickness_mm=a.thickness_mm,
            thickness_source='prior (the material prior gives the simulator\'s thickness)', spacing_mm=round(sp * 1000, 2), vertices=len(V), triangles=len(F), texture_px=[tw, th])
json.dump(info, open(f'{a.out}/sheet.json', 'w'), indent=1); print(f'[sheet-photo] {info} -> {a.out}/sheet.glb', flush=True)
