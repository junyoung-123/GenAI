"""A thick sheet's loft (a down comforter, a quilt, a mat) from the AI shape of the same photo: how thick it is at every point of the
simulated sheet, so it is drawn as the AI made it (cells puffed, seams pinched, edges tapered), not by a rule.

The sheet (sheet_from_photo.py) is the simulated surface: flat, the measured size, its UV over the photo (the mask's box, or the four
corners of a rectangle). The AI shape (Hunyuan3D 2.1, hunyuan_one.py, same photo and mask) is a slab seen from the front: image x along
its x, image up along its y, its thickness along z (Hunyuan's front view; when its thinnest side is another axis, that one). Each point of
the sheet -> its pixel in the photo -> the same place on the AI shape's front outline (mask box -> the shape's box) -> rays through the
shape along its thin axis: front minus back = the thickness there. The AI's scale of thickness is a guess from a photo seen from above,
its outline is the sheet's outline, so its units are set by the sheet's measured size (W, H) and its thickness read at that scale (95th
percentile = the loft; kept in the kind's range). That replaces the VLM's loft guess in prior.json (thickness_m; the guess kept as
thickness_vlm_m): a top view's 1-5 guess said 40 mm where the AI's shape of the same photo was 106 mm.

Writes <sheet dir>/loft.npz: tmap (thickness in m over the sheet's UV, rows from v = 1 down), and loft.jpg (check: map beside the photo).
Its border (VLM, prior edge): piped = the two sides stitched flat there: pinched to the seams' thickness over half a cell (both measured on
the AI's map); gusset = as the AI made it. thick_render.quilt_thickness reads it (it takes the place of the quilting rule).
Usage: sheet_loft.py <sheet dir> <AI shape.glb> <photo> <mask> <prior.json>"""
import sys, json, numpy as np, cv2, trimesh, open3d as o3d

sd, shp, photo, maskf, priorf = sys.argv[1:6]
t_kind = float(json.load(open(priorf))['material']['thickness_m'])
info = json.load(open(f'{sd}/sheet.json')); S = np.load(f'{sd}/sheet.npz')
mk = cv2.imread(maskf, 0) > 127; im = cv2.imread(photo); H0, W0 = im.shape[:2]
if mk.shape != (H0, W0): mk = cv2.resize(mk.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) > 0
n_, lab_, st_, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), 8); mk = lab_ == 1 + np.argmax(st_[1:, cv2.CC_STAT_AREA])   # the sheet: its largest piece
ys, xs = np.nonzero(mk); bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

def uv_to_px(u, v):                                                                     # the sheet's UV -> pixel of the photo
    if 'corners_px' in info:                                                            # a rectangle: its four corners (TL, TR, BR, BL), bilinear
        Q = np.array(info['corners_px'], float); s, t = u[:, None], (1 - v)[:, None]
        return (1 - s) * (1 - t) * Q[0] + s * (1 - t) * Q[1] + s * t * Q[2] + (1 - s) * t * Q[3]
    return np.c_[bx0 + u * (bx1 - bx0), by0 + (1 - v) * (by1 - by0)]                    # outline / flat-rectangle mode: the mask's box

m = trimesh.load(shp, force='mesh'); V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
ext = np.ptp(V, 0); ax = int(np.argmin(ext))                                            # its thickness axis (Hunyuan's front view: z)
ix, iy = {2: (0, 1), 1: (0, 2), 0: (2, 1)}[ax]                                          # image x, image up on the shape
sgn_y = -1.0 if ax == 1 else 1.0                                                        # lying flat (y thin): image up = -z (seen from above)
lo, hi = V.min(0), V.max(0)
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))

def thick_at(px):                                                                       # photo pixels -> AI thickness (nan off the shape)
    a_ = (px[:, 0] - bx0) / (bx1 - bx0); b_ = (px[:, 1] - by0) / (by1 - by0)
    P = np.zeros((len(px), 3)); P[:, ix] = lo[ix] + a_ * ext[ix]
    P[:, iy] = (hi[iy] - b_ * ext[iy]) if sgn_y > 0 else (lo[iy] + b_ * ext[iy])
    out = []
    for z0, d in ((hi[ax] + 1.0, -1.0), (lo[ax] - 1.0, 1.0)):
        Q = P.copy(); Q[:, ax] = z0; D = np.zeros_like(Q); D[:, ax] = d
        t = sc.cast_rays(o3d.core.Tensor(np.c_[Q, D].astype(np.float32)))['t_hit'].numpy(); out.append(np.where(np.isfinite(t), z0 + d * t, np.nan))
    return out[0] - out[1]

N = 512; gu, gv = np.meshgrid((np.arange(N) + 0.5) / N, 1 - (np.arange(N) + 0.5) / N)
th = thick_at(uv_to_px(gu.ravel(), gv.ravel())).reshape(N, N)
off = ~np.isfinite(th); th[off] = 0.0                                                   # past the AI outline (a sheet corner it rounded): nothing
p95 = float(np.percentile(th[~off], 95)); Wm, Hm = [float(v) / 1000 for v in info['size_mm'][:2]]
k_m = 0.5 * (Wm / ext[ix] + Hm / ext[iy])                                               # the AI's units -> m: its outline is the sheet's (measured size)
sys.path.insert(0, __import__('os').path.dirname(__file__)); import deform_prior as DP
P_ = json.load(open(priorf)); kind_ = P_.get('kind'); t_rng = DP.RANGE.get(kind_, {}).get('t', (0.0, 1.0))
t_ai = p95 * k_m; t_meas = float(np.clip(t_ai, *t_rng))                                 # the loft as the AI made it at the sheet's real size (kept in the kind's range)
tmap = np.clip(th * k_m * t_meas / t_ai, 0, 1.25 * t_meas).astype(np.float32)
P_['material']['thickness_vlm_m'] = t_kind; P_['material']['thickness_m'] = t_meas      # everything after (bend calibration, rest offset, slab) uses it
P_['material']['thickness_src'] = f'AI shape of the photo at the measured size: 95% {t_ai * 1000:.0f} mm' + (f', kept in the kind\'s range {t_rng}' if t_meas != t_ai else '') + f' (VLM loft guess {t_kind * 1000:.0f} mm)'
json.dump(P_, open(priorf, 'w'), indent=1)
mat_ = P_['material']; edge_ = mat_.get('edge', 'gusset'); edge_note = ''
if edge_ == 'piped':                                                                    # the VLM: its two sides stitched flat at the border -> the border pinched to
    band = int(0.05 * N); inner = tmap[band:-band, band:-band]                           # the seams' thickness (measured: the thinnest 5% inside), over half a cell
    seam = float(np.percentile(inner[inner > 0], 5))                                     # (measured: the period of the thickness along each axis)
    def period(prof):
        p_ = prof - prof.mean(); ac = np.correlate(p_, p_, 'full')[len(p_) - 1:]; ac /= ac[0] + 1e-12
        k = np.nonzero((ac[1:-1] > ac[:-2]) & (ac[1:-1] >= ac[2:]) & (ac[1:-1] > 0.1))[0]
        return (k[0] + 1) / len(prof) if len(k) else None
    pu, pv = period(inner.mean(0)), period(inner.mean(1)); cells = [c_ for c_ in (pu and pu * Wm, pv and pv * Hm) if c_]
    w_ = 0.5 * (np.mean(cells) if cells else 0.25 * min(Wm, Hm))
    du = np.minimum(gu, 1 - gu) * Wm; dv = np.minimum(gv, 1 - gv) * Hm; f_ = np.sqrt(np.sin(0.5 * np.pi * np.clip(np.minimum(du, dv) / w_, 0, 1)))
    tmap = np.where(tmap > seam, seam + (tmap - seam) * f_, tmap).astype(np.float32)
    edge_note = f'; border piped (VLM): pinched to the seams\' {seam * 1000:.0f} mm over {w_ * 1000:.0f} mm (half a cell, measured {", ".join(f"{c_ * 1000:.0f}" for c_ in cells) or "none"} mm)'
np.savez(f'{sd}/loft.npz', tmap=tmap, t_kind=t_kind, ai_p95=p95, axis=ax)
q = lambda x: np.percentile(tmap[~off], x) * 1000
vis = cv2.applyColorMap((255 * tmap / tmap.max()).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
cr = cv2.resize(im[by0:by1, bx0:bx1], (N, N)); cv2.imwrite(f'{sd}/loft.jpg', np.hstack([vis, cr]))
print(f'[sheet-loft] thickness from the AI shape ({shp.split("/")[-1]}, thin along {"xyz"[ax]}) at the sheet\'s measured size: {t_meas * 1000:.0f} mm (VLM loft guess was {t_kind * 1000:.0f} mm): '
      f'5/50/95% {q(5):.0f} / {q(50):.0f} / {q(95):.0f} mm; off the AI outline {100 * off.mean():.1f}% of the sheet{edge_note} -> {sd}/loft.npz', flush=True)
