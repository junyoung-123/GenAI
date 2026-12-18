"""Shape from ONE photo (any object: soft_demo.py, photo_rigid.py): the AI shape (Hunyuan3D 2.1 from the photo) simplified, the camera of the photo
found, scaled to the object's size, and coloured.
Camera: turns about the vertical and camera heights over a grid (silhouette vs the photo mask), then refined with perspective and roll so that
the shape's outline AND its inner edges (creases, steps: a drawer front, a lid) land on the photo's edges (Nelder-Mead; ray-cast renders).
Colour (--atlas 1, default): the shape is unwrapped (xatlas) and every texel takes the photo where the photo really sees it (not hidden,
inside the mask, facing the camera) and, where it does not (the back, sides seen edge-on), the AI texture painted on the same shape from the
same photo (--paint, Hunyuan3D-Paint: hunyuan_paint.py), its colour matched to the photo on what both cover; feathered between them.
Without --paint the unseen part takes the nearest seen colour (marked). --atlas 0 (a hollow shell simulated as cloth needs ONE welded surface):
the photo projected from its camera onto front and back alike.
Size: --size-mm W,D,H measured (a product sheet, a tape): H along the shape's vertical, W and D along its two horizontal sides
(larger to larger); 0 = not measured (that side follows the shape's own proportions). --long-mm L: only the longest side (a prior).
Back photo (--back, --back-mask): the object turned over and photographed again (a pack: front and back). Its camera is the front camera
turned half round about the image's vertical (turned over like a page), then rolled in the image plane (it may lie turned) and its
perspective refined on the back photo's outline (IoU; a roll near the page turn is kept when the outline cannot tell). Where the back photo
sees a surface better than the front photo does, it takes the back photo (the AI texture only where neither sees it).
Usage (simfoundry env): soft_shape.py <shape.glb> <photo> <photo mask .png> <out dir> (--size-mm W,D,H | --long-mm L) [--paint shape_paint.glb] [--atlas 1]
Writes <out dir>/shape.npz (V: y up, its own sides along x (longer) and z; F; UV; Vc, Fc: closed surface for cooking), shape_tex.png, shape.json,
photo_fit.jpg (the fitted shape's edges over the photo)"""
import os, json, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('shape'); ap.add_argument('photo'); ap.add_argument('mask'); ap.add_argument('out')
ap.add_argument('--size-mm', default='', help='measured W,D,H in mm (0 = not measured)'); ap.add_argument('--long-mm', type=float, default=0, help="the object's longest side (prior: one photo has no scale)")
ap.add_argument('--faces', type=int, default=20000); ap.add_argument('--paint', default='', help='the AI texture on the same shape (hunyuan_paint.py): where the photo does not see')
ap.add_argument('--atlas', type=int, default=1, help='1: unwrapped texture (photo + paint); 0: the photo projected (one welded surface: a shell simulated as cloth)')
ap.add_argument('--tex', type=int, default=2048); ap.add_argument('--edge-w', type=float, default=0.02, help='weight of the inner-edge distance (px) against 1 - outline IoU')
ap.add_argument('--palette-min', type=float, default=0.01, help='share of the object in the photo a colour needs to be one the AI texture may use'); ap.add_argument('--palette-de', type=float, default=25, help='Lab distance beyond which an AI colour is off the palette')
ap.add_argument('--depth', default='', help="the photo's depth (depth_one_da3.py): tells the shape's front from its back (same outline)")
ap.add_argument('--ai-de', type=float, default=25.0, help='where the photo sees a surface only edge-on: an AI colour farther than this (Lab) from the photo\'s is invented (a pattern painted into a hole) and takes the photo\'s')
ap.add_argument('--recess', type=float, default=0.75, help='share of open directions below which a surface is in a recess (the AI texture there is not kept)')
ap.add_argument('--fb-tol', type=float, default=0.08, help='front/back: the other side is taken on depth if its fit cost is at most this much worse')
ap.add_argument('--back', default='', help='a second photo of the same object turned over (its back), and --back-mask its mask: the back takes that photo')
ap.add_argument('--back-mask', default='')
ap.add_argument('--view-depth-mm', type=float, default=0, help='its size along the photo camera\'s line of sight (a prior, the VLM: vlm_view_depth.py): one photo does not measure it, the AI shape guesses it')
ap.add_argument('--graze', type=float, default=0.3, help='|cos| between the surface normal and the view below which the photo is not stretched onto it'); a = ap.parse_args()
import trimesh, cv2
import open3d as o3d
from scipy.optimize import minimize
from PIL import Image, ImageOps
os.makedirs(a.out, exist_ok=True)
if not a.size_mm and a.long_mm <= 0: raise SystemExit('[soft-shape] one photo has no scale: give --size-mm W,D,H (measured) or --long-mm')
# --- shape: simplified, centred ---------------------------------------------------------------------------------------------------
m = trimesh.load(a.shape, force='mesh'); m.remove_unreferenced_vertices()
if len(m.faces) > a.faces:                                                               # quadric decimation (open3d)
    om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces)).simplify_quadric_decimation(a.faces)
    m = trimesh.Trimesh(np.asarray(om.vertices), np.asarray(om.triangles), process=True)
V = np.asarray(m.vertices, float); F = np.asarray(m.faces); C0 = (V.min(0) + V.max(0)) / 2; V = V - C0; RAD = float(np.linalg.norm(V, axis=1).max())
def fill_small_holes(V, F, lim):                                                         # the AI mesh has pin holes (a missing triangle: the inside shows black);
    import networkx as nx                                                                # each boundary loop shorter than lim is closed by a fan from its centre
    de = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2); key = np.sort(de, 1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bd = de[cnt[inv.ravel()] == 1]; G = nx.Graph(); G.add_edges_from(bd.tolist()); nV, nF, n = [V], [F], 0
    for comp in nx.connected_components(G):
        e_ = bd[np.isin(bd[:, 0], list(comp))]; per = np.linalg.norm(V[e_[:, 0]] - V[e_[:, 1]], axis=1).sum()
        if per >= lim: continue                                                          # an opening of the object itself: kept
        ci = len(V) + n; nV.append(V[list(comp)].mean(0)[None]); nF.append(np.c_[e_[:, 1], e_[:, 0], np.full(len(e_), ci)]); n += 1
    return np.concatenate(nV), np.concatenate(nF), n
V, F, n_holes = fill_small_holes(V, F, 0.25 * RAD)
if n_holes: print(f'[soft-shape] {n_holes} pin holes in the AI mesh closed (boundary loops < 0.25 radius)', flush=True)
im = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB')), cv2.COLOR_RGB2BGR)
mk = cv2.resize(cv2.imread(a.mask, 0), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
ys, xs = np.nonzero(mk); crop = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; cm = mk[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; hh, ww = cm.shape
def Ry(t): c, s = np.cos(t), np.sin(t); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def Rx(t): c, s = np.cos(t), np.sin(t); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Rz(t): c, s = np.cos(t), np.sin(t); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
# --- 1. which way the photo looked at it: grid over turns about the vertical (yaw) and camera height (pitch), orthographic outline -----
CH = 128; CW = max(8, int(round(CH * ww / hh)))
target = cv2.resize(cm.astype(np.uint8), (CW, CH), interpolation=cv2.INTER_NEAREST).astype(bool)
sub = F if len(F) <= 6000 else F[np.random.default_rng(0).choice(len(F), 6000, replace=False)]
def place(R):
    q = V @ R.T; k = min((CW - 1) / max(np.ptp(q[:, 0]), 1e-9), (CH - 1) / max(np.ptp(q[:, 1]), 1e-9))
    return np.c_[(q[:, 0] - (q[:, 0].min() + q[:, 0].max()) / 2) * k + (CW - 1) / 2, ((q[:, 1].min() + q[:, 1].max()) / 2 - q[:, 1]) * k + (CH - 1) / 2]
def sil(P, faces):
    s = np.zeros((CH, CW), np.uint8)
    for f in np.round(P[faces]).astype(np.int32): cv2.fillConvexPoly(s, f, 1)
    return s.astype(bool)
cand = {}
for pitch in (0, 10, 20, 30, 40, 55, 70, 85):                                           # up to straight down (a bag lying on a table, photographed from above)
    for yaw in range(0, 360, 15):
        R = Rx(np.radians(pitch)) @ Ry(np.radians(yaw)); s = sil(place(R), sub); cand[(yaw, pitch)] = (s & target).sum() / max((s | target).sum(), 1)
# --- 2. refined: perspective, roll; outline IoU + distance of the shape's inner edges to the photo's edges (ray-cast renders) ----------
RH = 192; RW = max(8, int(round(RH * ww / hh)))
T_ = cv2.resize(cm.astype(np.uint8), (RW, RH), interpolation=cv2.INTER_NEAREST).astype(bool)
g_ = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(crop, (RW, RH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (3, 3), 0)
E_ = (cv2.Canny(g_, 20, 60) > 0) & cv2.dilate(T_.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)   # the photo's edges, inside the outline
DT = cv2.distanceTransform((~E_).astype(np.uint8), cv2.DIST_L2, 3)
SC = o3d.t.geometry.RaycastingScene(); SC.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
def cam(x):                                                                              # x = yaw, pitch, roll (deg), perspective (object radius / camera distance)
    R = Rz(np.radians(x[2])) @ Rx(np.radians(x[1])) @ Ry(np.radians(x[0])); D = RAD / max(float(x[3]), 1e-3)
    q = V @ R.T; s_ = D / np.maximum(D - q[:, 2], 1e-6); u, v = q[:, 0] * s_, q[:, 1] * s_
    k = min((RW - 1) / max(np.ptp(u), 1e-9), (RH - 1) / max(np.ptp(v), 1e-9)); return R, D, k, (u.min() + u.max()) / 2, (v.min() + v.max()) / 2, RW, RH
def project(P, c, W_, H_):                                                               # object-frame points -> pixel (x, y) in a W_ x H_ image of the crop's box
    R, D, k, cu, cv_, RW_, RH_ = c; q = P @ R.T; s_ = D / np.maximum(D - q[:, 2], 1e-6)
    return np.c_[((q[:, 0] * s_ - cu) * k + (RW_ - 1) / 2) * (W_ - 1) / (RW_ - 1), ((cv_ - q[:, 1] * s_) * k + (RH_ - 1) / 2) * (H_ - 1) / (RH_ - 1)]
def render(c, W_=None, H_=None):
    R, D, k, cu, cv_, RW_, RH_ = c; W_ = W_ or RW_; H_ = H_ or RH_; py, px = np.mgrid[0:H_, 0:W_].astype(np.float32)
    u = (px * (RW_ - 1) / (W_ - 1) - (RW_ - 1) / 2) / k + cu; v = cv_ - (py * (RH_ - 1) / (H_ - 1) - (RH_ - 1) / 2) / k
    d = np.stack([u, v, -np.full_like(u, D)], -1).reshape(-1, 3) @ R; d /= np.linalg.norm(d, axis=1, keepdims=True)   # camera frame -> object frame (R^T)
    o = np.broadcast_to(R.T @ [0, 0, D], d.shape)
    r = SC.cast_rays(o3d.core.Tensor(np.c_[o, d].astype(np.float32))); t = r['t_hit'].numpy().reshape(H_, W_); hit = np.isfinite(t)
    n = (r['primitive_normals'].numpy() @ R.T).reshape(H_, W_, 3); return hit, t, n
def edges(hit, t, n):
    e = np.zeros_like(hit); tt = np.where(hit, t, 0)
    for dy, dx in ((0, 1), (1, 0)):
        h2 = np.roll(hit, (-dy, -dx), (0, 1)); n2 = np.roll(n, (-dy, -dx), (0, 1)); t2 = np.roll(tt, (-dy, -dx), (0, 1))
        e |= (hit != h2) | (hit & h2 & ((np.abs((n * n2).sum(-1)) < np.cos(np.radians(30))) | (np.abs(tt - t2) > 0.03 * RAD)))
    e[-1, :] = False; e[:, -1] = False; return e
def cost(x, detail=False):
    if not (-15 <= x[1] <= 89 and -12 <= x[2] <= 12 and 0 <= x[3] <= 0.8): return (9.0, 0.0, 10.0) if detail else 9.0
    c = cam(x); hit, t, n = render(c); iou = (hit & T_).sum() / max((hit | T_).sum(), 1); e = edges(hit, t, n)
    ch = float(np.minimum(DT[e], 10).mean()) if e.any() else 10.0; f = (1 - iou) + a.edge_w * ch
    return (f, iou, ch) if detail else f
top = sorted(cand, key=cand.get, reverse=True)[:3]; starts = []
for yw, pt in top:                                                                       # the grid's best, and each turned half round (a symmetric outline: front or back?)
    for y2 in (yw, (yw + 180) % 360):
        if (y2, pt) not in starts: starts.append((y2, pt))
best_x, best_f, fits = None, 9e9, []
for yw, pt in starts:
    x0 = np.array([yw, pt, 0.0, 0.15], float)
    r_ = minimize(cost, x0, method='Nelder-Mead', options=dict(maxfev=140, xatol=0.2, fatol=1e-4, initial_simplex=np.vstack([x0, x0 + np.diag([10, 8, 5, 0.15])])))
    fits.append((float(r_.fun), r_.x))
    if r_.fun < best_f: best_f, best_x = float(r_.fun), r_.x
fb_ = ''
if a.depth and os.path.exists(a.depth):                                                 # front or back: the outline (and most inner edges) of a box is the same
    DZ = np.load(a.depth); dz_, (bx0, by0, bx1, by1) = DZ['depth'].astype(np.float32), DZ['box']   # from either side; the photo's depth is not (recesses, what is nearer)
    py_, px_ = np.mgrid[0:RH, 0:RW].astype(np.float32); fx_ = xs.min() + px_ * (ww - 1) / (RW - 1); fy_ = ys.min() + py_ * (hh - 1) / (RH - 1)
    dph = cv2.remap(dz_, ((fx_ - bx0) * dz_.shape[1] / (bx1 - bx0)).astype(np.float32), ((fy_ - by0) * dz_.shape[0] / (by1 - by0)).astype(np.float32), cv2.INTER_LINEAR)
    Ti_ = cv2.erode(T_.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    def dcorr(x):
        hit, t, _ = render(cam(x)); m_ = hit & Ti_
        if m_.sum() < 50: return -1.0
        from scipy.stats import spearmanr
        return float(spearmanr(t[m_], dph[m_])[0])
    other = [(f, x) for f, x in fits if abs((x[0] - best_x[0]) % 360 - 180) < 45]   # the other side: turned about half round (not a side view)
    if other:
        fo, xo = min(other, key=lambda q: q[0]); cb, co = dcorr(best_x), dcorr(xo)
        fb_ = f'; front/back by the photo\'s depth: rank correlation {cb:.2f} at yaw {best_x[0]:.0f} (fit {best_f:.3f}) vs {co:.2f} at yaw {xo[0]:.0f} (fit {fo:.3f})'
        if co > cb and fo - best_f <= a.fb_tol: best_x, best_f = xo, fo; fb_ += ': turned round'
c = cam(best_x); f_, iou_, ch_ = cost(best_x, True)
print(f'[soft-shape] camera: yaw {best_x[0]:.1f}, {best_x[1]:.1f} deg above, roll {best_x[2]:.1f}, perspective {best_x[3]:.2f} (object radius / distance); '
      f'outline IoU {iou_:.3f} (grid best {max(cand.values()):.3f}), inner edges {ch_:.1f} px from the photo\'s edges{fb_}', flush=True)
cb_ = None; bk_ = ''
if a.back and a.back_mask:                                                               # the back photo: the object turned over
    imb = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(a.back)).convert('RGB')), cv2.COLOR_RGB2BGR)
    mkb = cv2.resize(cv2.imread(a.back_mask, 0), (imb.shape[1], imb.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    yb, xb = np.nonzero(mkb); crop_b = imb[yb.min():yb.max() + 1, xb.min():xb.max() + 1]; cm_b = mkb[yb.min():yb.max() + 1, xb.min():xb.max() + 1]; hhb, wwb = cm_b.shape
    RHb = 160; RWb = max(8, int(round(RHb * wwb / hhb))); Tb_ = cv2.resize(cm_b.astype(np.uint8), (RWb, RHb), interpolation=cv2.INTER_NEAREST).astype(bool)
    Rflip = np.diag([-1.0, 1.0, -1.0]) @ c[0]                                            # turned over like a page: half a turn about the image's vertical
    def cam_b(x):                                                                        # x = roll in the image (deg), perspective
        R_ = Rz(np.radians(x[0])) @ Rflip; D = RAD / max(float(x[1]), 1e-3); q = V @ R_.T; s_ = D / np.maximum(D - q[:, 2], 1e-6); u, v = q[:, 0] * s_, q[:, 1] * s_
        k = min((RWb - 1) / max(np.ptp(u), 1e-9), (RHb - 1) / max(np.ptp(v), 1e-9)); return R_, D, k, (u.min() + u.max()) / 2, (v.min() + v.max()) / 2, RWb, RHb
    def cost_b(x):
        if not 0 <= x[1] <= 0.8: return 9.0
        hit = render(cam_b(x))[0]; return 1 - (hit & Tb_).sum() / max((hit | Tb_).sum(), 1) + 0.02 * abs((x[0] + 180) % 360 - 180) / 180   # page turn kept on a tie
    p0 = float(best_x[3]); r0 = min(range(-180, 180, 10), key=lambda r: cost_b([r, p0]))
    rb_ = minimize(cost_b, np.array([r0, p0], float), method='Nelder-Mead', options=dict(maxfev=80, xatol=0.2, fatol=1e-4, initial_simplex=[[r0, p0], [r0 + 6, p0], [r0, p0 + 0.1]]))
    xb_ = rb_.x; cb_ = cam_b(xb_); hb_ = render(cb_)[0]; iou_b = (hb_ & Tb_).sum() / max((hb_ | Tb_).sum(), 1)
    bk_ = f'; back photo: turned over, rolled {xb_[0]:.0f} deg in the image, perspective {xb_[1]:.2f}, outline IoU {iou_b:.3f}'
    print(f'[soft-shape] back photo camera: the front one turned over, rolled {xb_[0]:.1f} deg, perspective {xb_[1]:.2f}; outline IoU {iou_b:.3f}', flush=True)
    hb_, tb_, nb_ = render(cb_, wwb, hhb); evb = cv2.dilate(edges(hb_, tb_, nb_).astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    ovb = crop_b.copy(); ovb[evb] = (0, 140, 255); cv2.imwrite(f'{a.out}/photo_fit_back.jpg', np.hstack([crop_b, ovb]))
hit, t, n = render(c, ww, hh); ev = cv2.dilate(edges(hit, t, n).astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)   # check image: the fitted edges over the photo
ov = crop.copy(); ov[ev] = (0, 140, 255); cv2.imwrite(f'{a.out}/photo_fit.jpg', np.hstack([crop, ov]))
# --- 3. size: measured W, D, H per axis (H vertical; W, D horizontal, larger to larger), else the longest side (prior) ---------------
def foot_area(t): q_ = V[:, [0, 2]] @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); return np.ptp(q_[:, 0]) * np.ptp(q_[:, 1])
al = min(np.radians(np.arange(0, 90, 0.5)), key=foot_area)                              # its own sides along x and z (smallest footprint box), y stays up
Vy = V @ Ry(al).T
if np.ptp(Vy[:, 0]) < np.ptp(Vy[:, 2]): al += np.pi / 2; Vy = V @ Ry(al).T             # the longer side along x
cz = (Ry(al) @ (c[0].T @ [0, 0, 1.0]))[2]                                               # the side the photo saw faces +z (the asset's front: photo_rigid.py, the scene)
if cz < 0: al += np.pi; Vy = V @ Ry(al).T
ext = np.ptp(Vy, 0)
if a.size_mm:
    W_, D_, H_ = [float(x) for x in a.size_mm.split(',')]; sc = np.zeros(3)
    if H_ > 0: sc[1] = H_ / 1000 / ext[1]
    hz = sorted([W_, D_], reverse=True); ax = [0, 2] if ext[0] >= ext[2] else [2, 0]   # larger horizontal side of the shape <- larger measured one
    for v_, i_ in zip(hz, ax):
        if v_ > 0: sc[i_] = v_ / 1000 / ext[i_]
    if not sc.any(): raise SystemExit('[soft-shape] --size-mm has no side > 0')
    sc[sc == 0] = np.exp(np.log(sc[sc > 0]).mean())                                     # not measured: the shape's own proportions
    src_ = f'measured W,D,H {a.size_mm} mm (0 = not measured: the shape\'s proportions)'
else:
    sc = np.full(3, a.long_mm / 1000 / ext.max()); src_ = f'prior: longest side {a.long_mm:.0f} mm given (one photo has no scale)'
    vd_ = np.abs(Ry(al) @ (c[0].T @ [0, 0, 1.0])); ia_ = int(np.argmax(vd_))           # the axis the photo looked along: its depth not in the photo
    if a.view_depth_mm > 0 and ia_ == int(np.argmin(ext)) and vd_[ia_] > 0.7:           # only a flat thing seen face-on (a bag from above): its thickness; a banana seen
                                                                                         # from the side curves away along the line of sight (the VLM gave its thickness)
        # its thickness is the body's, top to bottom, not the extent: the AI bends a flat thing (a bag in waves: 12 mm of extent, 4 mm of body).
        # Lying on a table it is flat: its mid-surface (half way between top and bottom along the line of sight, smoothed) taken out first
        i1_, i2_ = [i for i in range(3) if i != ia_]; N_ = 160; lo_, hi_ = Vy.min(0), Vy.max(0)
        g1_, g2_ = np.meshgrid(np.linspace(lo_[i1_], hi_[i1_], N_), np.linspace(lo_[i2_], hi_[i2_], N_)); tb_ = []
        SY = o3d.t.geometry.RaycastingScene(); SY.add_triangles(o3d.core.Tensor(Vy.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        for z0_, d_ in ((hi_[ia_] + RAD, -1.0), (lo_[ia_] - RAD, 1.0)):
            Q_ = np.zeros((N_ * N_, 3)); Q_[:, i1_] = g1_.ravel(); Q_[:, i2_] = g2_.ravel(); Q_[:, ia_] = z0_; D_ = np.zeros_like(Q_); D_[:, ia_] = d_
            t_ = SY.cast_rays(o3d.core.Tensor(np.c_[Q_, D_].astype(np.float32)))['t_hit'].numpy(); tb_.append(np.where(np.isfinite(t_), z0_ + d_ * t_, np.nan).reshape(N_, N_))
        th_ = tb_[0] - tb_[1]; mid_ = 0.5 * (tb_[0] + tb_[1]); ok_ = np.isfinite(th_)
        if ok_.mean() > 0.2:
            from scipy.ndimage import distance_transform_edt, gaussian_filter
            ii_ = distance_transform_edt(~ok_, return_distances=False, return_indices=True); midf_ = gaussian_filter(mid_[tuple(ii_)], N_ / 20)   # filled, smoothed
            u_ = np.clip(np.round((Vy[:, i1_] - lo_[i1_]) / (hi_[i1_] - lo_[i1_]) * (N_ - 1)).astype(int), 0, N_ - 1)
            v_ = np.clip(np.round((Vy[:, i2_] - lo_[i2_]) / (hi_[i2_] - lo_[i2_]) * (N_ - 1)).astype(int), 0, N_ - 1)
            bend_ = np.ptp(midf_[ok_]); Vy = Vy.copy(); Vy[:, ia_] -= midf_[v_, u_]; body_ = float(np.percentile(th_[ok_], 98))
        else: bend_, body_ = 0.0, float(ext[ia_])
        was_ = body_ * sc[ia_] * 1000; sc[ia_] = a.view_depth_mm / 1000 / body_
        src_ += (f'; along the line of sight ({"xyz"[ia_]}) {a.view_depth_mm:.0f} mm (given or VLM prior) at its thickest (98%) body: the AI shape had {was_:.0f} mm of body '
                 f'and {bend_ / body_ * was_:.0f} mm of bend (flattened: lying on a table)')
Vs = Vy * sc
# --- 4. colour ----------------------------------------------------------------------------------------------------------------------
def sample(img, x, y, interp=cv2.INTER_LINEAR):                                       # bilinear look-up of many points (remap wants < 32767 per side)
    n_ = len(x); m_ = -(-n_ // 4096) * 4096; X = np.zeros(m_, np.float32); Y = np.zeros(m_, np.float32); X[:n_] = x; Y[:n_] = y
    return cv2.remap(img, X.reshape(-1, 4096), Y.reshape(-1, 4096), interp, borderMode=cv2.BORDER_REPLICATE).reshape(m_, -1)[:n_].astype(float)
def photo_look(P, nrm, cc=None, W_=None, H_=None, cmask=None):                         # where the photo sees these points: pixel, weight 0..1 (hidden / outside / edge-on: 0)
    cc = c if cc is None else cc; W_ = W_ or ww; H_ = H_ or hh; cmask = cm if cmask is None else cmask
    Rc, D = cc[0], cc[1]; o = Rc.T @ [0, 0, D]; d = P - o; dist = np.linalg.norm(d, axis=1); d /= dist[:, None]
    r = SC.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(o, d.shape), d].astype(np.float32))); vis = r['t_hit'].numpy() >= dist - 0.01 * RAD
    xy = project(P, cc, W_, H_); X, Y = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
    inn = (X >= 0) & (X < W_) & (Y >= 0) & (Y < H_); cme = cv2.erode(cmask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    inn[inn] = cme[Y[inn], X[inn]]; cs = np.abs((nrm * -d).sum(1)); photo_look.seen = vis & inn   # in the photo at all (even edge-on)
    photo_look.cos = cs * vis * inn                                                      # how face-on (1: straight at the camera)
    return xy, np.clip((cs - a.graze) / 0.2, 0, 1) * vis * inn
if a.atlas:
    import xatlas
    vmap, Fa, UVa = xatlas.parametrize(V.astype(np.float32), F.astype(np.uint32)); vmap = vmap.astype(np.int64); Fa = Fa.astype(np.int64)
    T = a.tex; tid = np.zeros((T, T), np.float32); Pq = UVa[Fa] * (T - 1); Pq[..., 1] = (T - 1) - Pq[..., 1]   # texel space (row 0 = v 1)
    for i, tri in enumerate(np.round(Pq * 16).astype(np.int32)): cv2.fillConvexPoly(tid, tri, float(i + 1), lineType=cv2.LINE_8, shift=4)
    rr, cc = np.nonzero(tid); fi = tid[rr, cc].astype(np.int64) - 1; A_, B_, C_ = Pq[fi, 0], Pq[fi, 1], Pq[fi, 2]; p_ = np.c_[cc, rr].astype(float)
    v0, v1, v2 = B_ - A_, C_ - A_, p_ - A_; den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; den[np.abs(den) < 1e-12] = 1e-12
    b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den; b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bc = np.clip(np.c_[1 - b1 - b2, b1, b2], 0, 1); bc /= np.maximum(bc.sum(1, keepdims=True), 1e-9)
    sf = vmap[Fa[fi]]; Pw = (V[sf] * bc[:, :, None]).sum(1)                                # texel -> its point on the shape (vmap: atlas vertex -> shape vertex)
    FNa = np.cross(V[sf[:, 1]] - V[sf[:, 0]], V[sf[:, 2]] - V[sf[:, 0]]); FNa /= np.maximum(np.linalg.norm(FNa, axis=1, keepdims=True), 1e-12)
    if cb_ is not None:                                                                  # the back photo where it sees the surface
        xyb, wb = photo_look(Pw, FNa, cb_, wwb, hhb, cm_b); col_b = sample(crop_b, xyb[:, 0], xyb[:, 1]); cosb_ = photo_look.cos
    xy, w = photo_look(Pw, FNa); cos_ = photo_look.cos
    col_p = sample(crop, xy[:, 0], xy[:, 1])
    if cb_ is not None:                                                                  # the back photo counts as the photo where it sees better
        bb_ = wb > w; gb_ = (w > 0.9) | (wb > 0.9)
        col_p = np.where(bb_[:, None], col_b, col_p); w = np.maximum(w, wb); photo_look.seen = photo_look.seen | (wb > 0); cos_ = np.maximum(cos_, cosb_)
    src_col = 'photo where it sees the surface' + (f' (front; the back photo on {100 * (bb_ & (wb > 0.5)).mean():.0f}% of the surface)' if cb_ is not None else '')
    if a.paint and os.path.exists(a.paint):
        mp = trimesh.load(a.paint, force='mesh'); Vp = np.asarray(mp.vertices, float) - C0
        off = float(np.abs((Vp.min(0) + Vp.max(0)) / 2).max() / RAD); rel = np.ptp(Vp, 0) / np.maximum(np.ptp(V, 0), 1e-9)
        if off > 0.05 or np.abs(rel - 1).max() > 0.05: raise SystemExit(f'[soft-shape] the painted shape is not on the AI shape (centre off {off:.2f} radius, extent ratio {np.round(rel, 3).tolist()})')
        mt_ = mp.visual.material; tx = getattr(mt_, 'baseColorTexture', None) or getattr(mt_, 'image', None)
        tx = cv2.cvtColor(np.array(tx.convert('RGB')), cv2.COLOR_RGB2BGR); uvp = np.asarray(mp.visual.uv, float); Fp = np.asarray(mp.faces)
        SP = o3d.t.geometry.RaycastingScene(); SP.add_triangles(o3d.core.Tensor(Vp.astype(np.float32)), o3d.core.Tensor(Fp.astype(np.uint32)))
        cp = SP.compute_closest_points(o3d.core.Tensor(Pw.astype(np.float32))); pid = cp['primitive_ids'].numpy().astype(np.int64); pu = cp['primitive_uvs'].numpy()
        tq = Fp[pid]; uvq = (1 - pu.sum(1))[:, None] * uvp[tq[:, 0]] + pu[:, :1] * uvp[tq[:, 1]] + pu[:, 1:] * uvp[tq[:, 2]]
        col_a = sample(tx, uvq[:, 0] % 1 * (tx.shape[1] - 1), (1 - uvq[:, 1] % 1) * (tx.shape[0] - 1))
        both = w > 0.9
        gain = np.clip(np.median(col_p[both], 0) / np.maximum(np.median(col_a[both], 0), 1), 0.6, 1.6) if both.sum() > 500 else np.ones(3)
        col_a = np.clip(col_a * gain, 0, 255)
        # the AI texture kept to the photo's colours: what makes up >= --palette-min of the object in the photo (k-means, Lab); an AI colour
        # farther than --palette-de from all of them (a painted stripe in a hole the photo does not show) takes the nearest one
        lab = lambda c_: cv2.cvtColor(c_.astype(np.float32).reshape(-1, 1, 3) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        px_ = lab(crop[cm].astype(float)); px_ = px_[np.random.default_rng(0).choice(len(px_), min(len(px_), 200000), replace=False)]
        _, lb_, ctr_ = cv2.kmeans(px_.astype(np.float32), 16, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 2, cv2.KMEANS_PP_CENTERS)
        share_ = np.bincount(lb_.ravel(), minlength=16) / len(lb_); keep_ = ctr_[share_ >= a.palette_min]
        la_ = lab(col_a); d_ = np.linalg.norm(la_[:, None] - keep_[None], axis=2); j_ = d_.argmin(1); off_ = (d_.min(1) > a.palette_de) & (w < 1)
        if off_.any():
            lab_new = keep_[j_[off_]].astype(np.float32).reshape(-1, 1, 3); col_a[off_] = cv2.cvtColor(lab_new, cv2.COLOR_LAB2BGR).reshape(-1, 3) * 255
        src_col += f'; AI colours off the photo\'s palette ({len(keep_)} colours >= {a.palette_min:.0%} of it): {100 * off_.mean():.1f}% of the texels taken to the nearest'
        # common sense where the photo does not show a surface face-on (the AI texture fills it): (a) seen edge-on (a shelf's floor from just above)
        # and the AI colour more than --ai-de (Lab) off the photo's there: invented (a pattern painted into a hole); (b) in a recess (a shelf, a hole:
        # most rays from the surface hit the object again), seen or not: the AI cannot see in there either. Both take the photo's colour of the
        # nearest surface the photo shows facing the same way, evened out (median: the photo stretched edge-on smears what is behind into it)
        from scipy.spatial import cKDTree
        edge_ = photo_look.seen & (w < 1); dev_ = edge_ & (np.linalg.norm(lab(col_a) - lab(col_p), axis=1) > a.ai_de); n_dev = int(dev_.sum())
        ir_ = np.nonzero(w < 1)[0]; rg_ = np.random.default_rng(2); K_ = 32; dirs_ = rg_.normal(size=(K_, 3)); dirs_ /= np.linalg.norm(dirs_, axis=1, keepdims=True)
        open_ = np.zeros(len(ir_)); wsum_ = np.zeros(len(ir_))
        for d_ in dirs_:                                                                 # the hemisphere over the surface, cosine-weighted (a shallow lip that
            cs_ = FNa[ir_] @ d_; dd_ = np.where((cs_ < 0)[:, None], -d_, d_); cs_ = np.abs(cs_)   # only stops grazing rays is not a recess)
            open_ += cs_ * (SC.cast_rays(o3d.core.Tensor(np.c_[Pw[ir_] + 0.002 * RAD * FNa[ir_], dd_].astype(np.float32)))['t_hit'].numpy() > 0.5 * RAD); wsum_ += cs_
        rec_ = np.zeros(len(w), bool); rec_[ir_[open_ / np.maximum(wsum_, 1e-9) < a.recess]] = True; fix_ = dev_ | rec_
        sp_ = np.nonzero(photo_look.seen)[0]
        if fix_.any() and len(sp_):
            sp_ = sp_[np.random.default_rng(1).choice(len(sp_), min(len(sp_), 300000), replace=False)]; id_ = np.nonzero(fix_)[0]
            PN_ = lambda i_: np.c_[Pw[i_], 0.1 * RAD * FNa[i_]]                            # facing the same way (not through a thin wall)
            dn_, nb_ = cKDTree(PN_(sp_)).query(PN_(id_), k=64, workers=-1); near_ = np.median(dn_, axis=1) < 0.1 * RAD   # (none near facing that way: the AI's kept)
            col_a[id_[near_]] = np.median(col_p[sp_][nb_[near_]], axis=1); rec_[id_[~near_]] = False; dev_[id_[~near_]] = False
            w[rec_] = 0.0                                                                # and not mixed with the photo stretched into the recess
        # (c) seen by no photo well (a bag's sides between its front and back photos, a box's back; a look edge-on is dark and smeared): the AI
        # paints a design there it made up (a logo on a bag's side), and even where it agrees in colour, a ghost of it. Common sense: the surface
        # is the object's main colour as the photo shows it (the commonest of its colours, k-means above; a patch nearby is the dark curved rim
        # or the print beside it)
        un_ = np.nonzero(~rec_ & (w < 0.5))[0]; n_un = len(un_)
        main_ = cv2.cvtColor(ctr_[int(np.argmax(share_))].astype(np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2BGR).reshape(3) * 255
        col_a[un_] = main_; w[un_] = 0.0
        src_col += f'; seen by no photo well (< 0.5, {100 * n_un / len(w):.1f}% of the surface): the object\'s main colour in the photo {np.round(main_).astype(int).tolist()} (BGR, {100 * share_.max():.0f}% of it), not the AI design'
        src_col += (f'; not face-on in the photo: AI colours off the photo\'s by > {a.ai_de:.0f} (Lab) where seen edge-on ({100 * n_dev / len(w):.1f}% of the surface) and the AI '
                    f'texture in recesses (< {a.recess:.0%} open, {100 * rec_.mean():.1f}%) replaced by the photo\'s colour of the nearest surface it shows facing the same way (evened out)')
        src_col += f'; elsewhere the AI texture painted on the same shape from the same photo (Hunyuan3D-Paint), colour gain {np.round(gain, 2).tolist()} to the photo'
    else:                                                                                # no AI texture: the nearest well-seen colour
        from scipy.spatial import cKDTree
        good = np.nonzero(w > 0.5)[0]; col_a = col_p.copy(); need = np.nonzero(w < 1)[0]
        if len(good): good = good[np.random.default_rng(0).choice(len(good), min(len(good), 200000), replace=False)]; col_a[need] = col_p[good][cKDTree(Pw[good]).query(Pw[need], workers=-1)[1]]
        src_col += '; elsewhere the nearest well-seen colour (not seen, marked)'
    col = w[:, None] * col_p + (1 - w[:, None]) * col_a
    tex = np.zeros((T, T, 3), np.float32); fill = np.zeros((T, T), np.float32); tex[rr, cc] = col; fill[rr, cc] = 1
    for _ in range(12):                                                                  # pad the islands (no dark seams under mip-mapping)
        bt = cv2.blur(tex * fill[..., None], (3, 3)); bf = cv2.blur(fill, (3, 3)); nw = (fill == 0) & (bf > 0)
        tex[nw] = bt[nw] / bf[nw, None]; fill[nw] = 1
    cv2.imwrite(f'{a.out}/shape_tex.png', np.clip(tex, 0, 255).astype(np.uint8))
    seen_share = float((w > 0.5).mean()); Vr, Fr, UVr = Vs[vmap], Fa, UVa.astype(float)
    print(f'[soft-shape] texture {T} px: photo on {100 * seen_share:.0f}% of the surface; {src_col}', flush=True)
else:                                                                                    # one welded surface: the photo projected from its camera (front and back alike)
    xy, w = photo_look(V, trimesh.Trimesh(V, F, process=False).vertex_normals); UV = np.c_[xy[:, 0] / (ww - 1), 1 - xy[:, 1] / (hh - 1)]
    seen = w > 0
    if seen.any() and (~seen).any():
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        G = coo_matrix((np.r_[L, L], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V), len(V))).tocsr()
        _, _, src = dijkstra(G, indices=np.nonzero(seen)[0], min_only=True, return_predecessors=True); ok = (~seen) & (src >= 0); UV[ok] = UV[src[ok]]
    cv2.imwrite(f'{a.out}/shape_tex.png', cv2.resize(cv2.inpaint(crop, (~cm).astype(np.uint8), 5, cv2.INPAINT_TELEA), (1024, int(1024 * hh / ww))))
    seen_share = float(seen.mean()); Vr, Fr, UVr = Vs, F, UV; src_col = 'the photo projected from its camera (front and back alike: the back is not seen, marked)'
    print(f'[soft-shape] photo projected on one welded surface; seen on {100 * seen_share:.0f}% of the vertices, the rest take the nearest seen colour', flush=True)
vox = trimesh.Trimesh(Vs, F, process=False).voxelized(float(np.ptp(Vs, 0).max()) / 128).fill()   # volume by filled voxels: the AI mesh is not watertight
VOL = float(vox.volume)
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import closed_mesh
Vc, Fc = closed_mesh.closed(Vs, F)                                                       # closed outward surface: what a volume deformable is cooked from
np.savez(f'{a.out}/shape.npz', V=Vr, F=Fr, UV=UVr, volume=VOL, Vc=Vc, Fc=Fc, C0=C0, M_ai=Ry(al).T * sc)   # M_ai, C0: the AI shape's own frame -> this one: (p - C0) @ M_ai
json.dump(dict(front_back=(fb_ + bk_).lstrip('; '), camera=dict(yaw_deg=round(float(best_x[0]), 1), pitch_deg=round(float(best_x[1]), 1), roll_deg=round(float(best_x[2]), 1), perspective=round(float(best_x[3]), 3),
                           outline_iou=round(float(iou_), 3), inner_edge_px=round(float(ch_), 2)), sides_aligned_deg=round(float(np.degrees(al)), 1),
               colour=src_col, photo_share=round(seen_share, 3), size_mm=np.round(np.ptp(Vs, 0) * 1000).tolist(), scale_per_axis=np.round(sc / sc.mean(), 3).tolist(), size_source=src_,
               volume_l=round(VOL * 1e3, 1), volume_source='filled voxels (1/128 of the longest side)', vertices=len(Vr), triangles=len(Fr)), open(f'{a.out}/shape.json', 'w'), indent=1)
print(f'[soft-shape] shape {len(Vr)} vertices, {len(Fr)} triangles; size {np.round(np.ptp(Vs, 0) * 1000).tolist()} mm (x, y up, z); '
      f'axis stretch vs the AI shape {np.round(sc / sc.mean(), 2).tolist()}; volume {VOL * 1e3:.0f} L (filled voxels); {src_}', flush=True)
