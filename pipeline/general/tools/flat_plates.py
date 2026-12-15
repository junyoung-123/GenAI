"""Flat faces of ANY object as photo-textured plates instead of Gaussians (a laptop deck / screen / lid back, a camera's back
with its printing, a box side ...). Same step for every object.
Why: Gaussians fitted to a flat face average the small disagreement between the frames (a few px) and come out blurred,
wavy and blotchy (printing unreadable, glossy faces streaked by the room's reflections). A flat face is exactly what an
image can be projected onto: its texture from the sharpest frames that see it squarely is the real appearance.
  1. flat regions of the fitted mesh: faces grown from the largest ones while the normal stays within --deg of the seed's
     and the region stays planar (RMS <= --rms mm); kept if >= --min-cm2 and both sides >= --min-side mm; each region
     belongs to the body (base or moving part) most of its vertices belong to; regions of one body in one plane (within
     --below mm) are one face (a deck cut into pieces by its keyboard, a back by the relief of a label), and the plate also
     covers what lies between them where the fitted mesh of that body stays within --below / --above mm of the plane (keys,
     buttons, printing: the face with its small relief)
  2. texture on a --mm grid in the plane: the frames that see the plate within --max-angle deg, closest first (--frames),
     depth-tested against the mesh (occluded texels left out), exposure-normalised, aligned to the best frame (ECC
     homography: residual camera error), fused by the median; dark texels (luma < --dark, glossy: screens, glass) by the
     lower quartile (reflections of the room only add light)
  3. the plate's Gaussians removed, from --above mm over the plane to --below mm under it, inside the outline eroded by
     --edge-thick mm: the plate replaces them, the rim keeps its Gaussians. On a THIN body (opposite face within --thin-mm:
     a lid, a deck, a panel) the rim is seen only at grazing angles and its Gaussians come out ragged: there the cut
     reaches --edge mm past the outline and down to --keep-mm above the opposite face (the photo-baked backing shows);
     plated on BOTH faces (a lid: screen and back), the rounded rim between them lies past both outlines: the cut reaches
     --edge-both mm past them, through the whole thickness, and the backing's rim faces (the plate colour) draw the rim.
     A plate on a thick body is kept only if it shows printing (>= --min-print of it sharp contrast: labels, logos): a plain
     face there is drawn as well by its Gaussians, and the plate would only add a seam
A dark GLOSSY face (screen, glass: dark over --dark-share % of it and its points changing between all the frames facing it by >= --gloss,
the room's reflections; matte black plastic does not) is always drawn, as ONE colour with a glossy material (plates_usd.py):
the Gaussians there hold the room's reflections; the simulator reflects its own scene instead.
A PLAIN face (printing < --plain-print) whose Gaussians came out blotchy (> --blotch: reflections of a metal back, frames that
disagree on a face without texture) is drawn too: its measured colour, with the plate's own marks (a stripe, a logo: off the
face's shading in the plate texture) drawn over it, shading taken out.
Writes <out>/plates.json (+ plate_<i>.png texture, plate_<i>_mask.png) and the Gaussian files without the plates (<gs out dir>).
Usage: flat_plates.py <mesh_fit.glb> <views dir (views.npz, images/, masks/)> <parts.npz (vertex_part, names)> <gs in dir (gs_<name>.ply)>
                      <gs out dir> <out dir>"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, json, argparse, numpy as np, cv2, trimesh, torch
from collections import deque
from plyfile import PlyData, PlyElement
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('mesh', 'views', 'parts', 'gs_in', 'gs_out', 'out')]
ap.add_argument('--deg', type=float, default=10.0); ap.add_argument('--rms', type=float, default=1.0); ap.add_argument('--min-cm2', type=float, default=20.0); ap.add_argument('--min-side', type=float, default=20.0)
ap.add_argument('--mm', type=float, default=0.25); ap.add_argument('--max-px', type=int, default=2400); ap.add_argument('--max-angle', type=float, default=50.0); ap.add_argument('--frames', type=int, default=8)
ap.add_argument('--dark', type=float, default=0.18); ap.add_argument('--edge', type=float, default=-3.0); ap.add_argument('--edge-thick', type=float, default=2.0); ap.add_argument('--below', type=float, default=3.0); ap.add_argument('--above', type=float, default=8.0)
ap.add_argument('--edge-both', type=float, default=15.0, help='mm past the outline the cut reaches on a thin body plated on BOTH faces (its rim drawn by the backing)'); ap.add_argument('--max-plates', type=int, default=8); ap.add_argument('--keep-mm', type=float, default=3.0); ap.add_argument('--thin-mm', type=float, default=15.0); ap.add_argument('--min-print', type=float, default=0.005); ap.add_argument('--hull', type=float, default=0.9)
ap.add_argument('--gloss', type=float, default=0.25, help='a dark face is glossy (a screen, glass) when its points change between ALL the frames facing it by this much (luma p90 - p10): the room reflected; matte black plastic stays (laptop screen 0.34, matte black camera body 0.16)'); ap.add_argument('--plain-print', type=float, default=0.03, help='a face with less printing than this share is plain'); ap.add_argument('--blotch', type=float, default=0.08, help='a plain face whose Gaussians\' colour, smoothed over ~cm and minus its shading gradient, spreads more than this (luma) is drawn as one colour: laptop lid back 0.155; clean faces 0.007-0.025'); ap.add_argument('--dark-share', type=float, default=80, help='a plate that is dark over this %% of its area (a screen, glass) is drawn as ONE colour with a glossy material, whatever --draw: its Gaussians bake the room\'s reflections, and Isaac\'s own reflections of the scene replace them; one colour is not a fused photo texture'); ap.add_argument('--draw', type=int, default=0, help='1: the plates replace their Gaussians in the asset; 0 (default): plates are only a reference (the face small pressable parts are looked for on), the Gaussians stay (a texture fused from frames that disagree by a few px ghosts: doubled printing)'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.gs_out, exist_ok=True); dev = 'cuda'
log = lambda *s: print('[plates]', *s, flush=True)
m = trimesh.load(a.mesh, force='mesh', process=False); MV, MF = np.asarray(m.vertices), np.asarray(m.faces); fn, fa, fc = m.face_normals, m.area_faces, m.triangles_center
Zp = np.load(a.parts); vpart = np.asarray(Zp['vertex_part']); names = ['base'] + [str(x) for x in Zp['names']]
if len(vpart) < len(MV):                                                           # vertices added after the labelling (hull fill): label of the nearest
    from scipy.spatial import cKDTree; vpart = np.r_[vpart, vpart[cKDTree(MV[:len(vpart)]).query(MV[len(vpart):])[1]]]
fpart = np.array([np.bincount(r + 1).argmax() - 1 for r in vpart[MF]])
nb = [[] for _ in range(len(MF))]
for x_, y_ in m.face_adjacency: nb[x_].append(y_); nb[y_].append(x_)
# ---- 1. flat regions
taken = np.zeros(len(MF), bool); regions = []
for seed in np.argsort(-fa):
    if taken[seed]: continue
    n0 = fn[seed]; q = deque([seed]); mem = [seed]; inreg = {seed}; c_ = fc[seed]
    while q:
        f = q.popleft()
        for g in nb[f]:
            if g in inreg or taken[g] or fpart[g] != fpart[seed]: continue
            if fn[g] @ n0 < np.cos(np.radians(a.deg)) or abs((fc[g] - c_) @ n0) > 0.003: continue
            inreg.add(g); mem.append(g); q.append(g)
        if len(mem) % 200 == 0:                                                    # re-fit the plane as the region grows
            P = fc[mem]; w_ = fa[mem]; c_ = (P * w_[:, None]).sum(0) / w_.sum(); _, _, vt = np.linalg.svd((P - c_) * np.sqrt(w_)[:, None], full_matrices=False); n0 = vt[2] * np.sign(vt[2] @ fn[seed])
    mem = np.array(mem); taken[mem] = True
    if fa[mem].sum() * 1e4 < a.min_cm2: continue
    P = fc[mem]; w_ = fa[mem]; c_ = (P * w_[:, None]).sum(0) / w_.sum(); _, _, vt = np.linalg.svd((P - c_) * np.sqrt(w_)[:, None], full_matrices=False); n_ = vt[2] * np.sign(vt[2] @ fn[seed])
    rms = np.sqrt((w_ * ((P - c_) @ n_) ** 2).sum() / w_.sum()) * 1000
    e1 = vt[0] - (vt[0] @ n_) * n_; e1 /= np.linalg.norm(e1); e2 = np.cross(e1, n_)
    pv = MV[np.unique(MF[mem])]; r2 = cv2.minAreaRect(np.c_[(pv - c_) @ e1, (pv - c_) @ e2].astype(np.float32) * 1000); side = min(r2[1])
    ok = rms <= a.rms and side >= a.min_side
    log(f"region {len(regions)}: {fa[mem].sum() * 1e4:.0f} cm2, sides {r2[1][0]:.0f} x {r2[1][1]:.0f} mm, flatness RMS {rms:.2f} mm, body {names[fpart[seed] + 1]} -> {'plate' if ok else 'kept as Gaussians'}")
    if ok: regions.append(dict(faces=mem, c=c_, n=n_, e1=e1, e2=e2, body=names[fpart[seed] + 1], area=fa[mem].sum()))
    if len(regions) >= a.max_plates: break
# ---- 1b. one plate per face: coplanar regions of a body merged, plane re-fitted
merged = []
for R_ in sorted(regions, key=lambda r: -r['area']):
    for M_ in merged:
        if M_['body'] == R_['body'] and R_['n'] @ M_['n'] > np.cos(np.radians(a.deg / 2)) and abs((R_['c'] - M_['c']) @ M_['n']) < a.below / 1000:
            M_['faces'] = np.r_[M_['faces'], R_['faces']]; M_['area'] += R_['area']; M_['k'] += 1; break
    else: merged.append(dict(R_, k=1))
for M_ in merged:
    if M_['k'] == 1: continue
    P = fc[M_['faces']]; w_ = fa[M_['faces']]; c_ = (P * w_[:, None]).sum(0) / w_.sum(); _, _, vt = np.linalg.svd((P - c_) * np.sqrt(w_)[:, None], full_matrices=False)
    n_ = vt[2] * np.sign(vt[2] @ M_['n']); e1 = vt[0] - (vt[0] @ n_) * n_; e1 /= np.linalg.norm(e1); M_.update(c=c_, n=n_, e1=e1, e2=np.cross(e1, n_))
    log(f"{M_['k']} coplanar regions of {M_['body']} -> one face ({M_['area'] * 1e4:.0f} cm2)")
regions = merged
def between(c0, e1, e2, n_, nu, nv, s, body, hull):          # plane pixels (2 mm grid) inside the hull where the body's mesh is within the band
    g = max(1, int(round(2.0 / (s * 1000)))); gu, gv = np.meshgrid(np.arange(g // 2, nu, g), np.arange(g // 2, nv, g)); ins = hull[gv, gu] > 0
    out = np.zeros((nv, nu), np.uint8)
    if not ins.any(): return out
    gu, gv = gu[ins], gv[ins]; P = c0 + np.outer((gu + 0.5) * s, e1) + np.outer((gv + 0.5) * s, e2)
    loc, ri, ti = m.ray.intersects_location(P + n_ * (a.above / 1000 + 0.01), np.tile(-n_, (len(P), 1)), multiple_hits=False)
    d = (loc - P[ri]) @ n_; ok = (d > -a.below / 1000) & (d < a.above / 1000) & (fpart[ti] == names.index(body) - 1)
    for u0, v0 in zip(gu[ri[ok]], gv[ri[ok]]): out[max(0, v0 - g // 2 - 1):v0 + g // 2 + 2, max(0, u0 - g // 2 - 1):u0 + g // 2 + 2] = 1
    return out
# ---- 2. textures
V = np.load(f'{a.views}/views.npz'); fidx = [int(f) for f in V['full_idx']]; K, VM = V['K'], V['viewmat']; W, H = int(V['W']), int(V['H'])
import nvdiffrast.torch as dr
glctx = dr.RasterizeCudaContext(); Vt_ = torch.tensor(MV, device=dev, dtype=torch.float32); Ft_ = torch.tensor(MF.astype(np.int32), device=dev)
def depth(j):                                                                      # mesh depth (camera z) of frame j
    q = Vt_ @ torch.tensor(VM[j][:3, :3].T, device=dev, dtype=torch.float32) + torch.tensor(VM[j][:3, 3], device=dev, dtype=torch.float32); z = q[:, 2:3]; k = K[j]
    x = (q[:, :1] * k[0, 0] / z + k[0, 2]) / W * 2 - 1; y = (q[:, 1:2] * k[1, 1] / z + k[1, 2]) / H * 2 - 1
    clip = torch.cat([x * z, y * z, (z - 0.02) / 10 * z, z], -1)[None].contiguous(); r, _ = dr.rasterize(glctx, clip, Ft_, (H, W)); zz, _ = dr.interpolate(z[None].contiguous(), r, Ft_)
    d_ = zz[0, ..., 0].cpu().numpy(); d_[r[0, ..., 3].cpu().numpy() == 0] = np.inf; return d_
DC = {}
def view_spread(c0, e1, e2, n_, mask, mm, step_mm=4.0):                          # gloss: how much a point of the face changes between ALL the
    nv_, nu_ = mask.shape; st = max(1, int(step_mm / mm)); vv, uu = np.mgrid[st // 2:nv_:st, st // 2:nu_:st]; ok = mask[vv, uu] > 0   # frames that face it (oblique
    P = c0 + np.outer(uu[ok] * mm / 1000, e1) + np.outer(vv[ok] * mm / 1000, e2) + n_ * 0.0005; L = []                          # ones included: a mirror-like
    for j in range(len(fidx)):                                                    # face shows the room there, a matte one stays the same); luma p90 - p10
        q = P @ VM[j][:3, :3].T + VM[j][:3, 3]; z = q[:, 2]; o = -VM[j][:3, :3].T @ VM[j][:3, 3]
        u = np.round(q[:, 0] / np.maximum(z, 1e-6) * K[j][0, 0] + K[j][0, 2]).astype(int); v = np.round(q[:, 1] / np.maximum(z, 1e-6) * K[j][1, 1] + K[j][1, 2]).astype(int)
        good = (z > 0.02) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (((o - P) @ n_) > 0); col = np.full(len(P), np.nan)
        if good.any():
            d_ = DC[j] if j in DC else depth(j); i = np.nonzero(good)[0]; i = i[z[i] <= d_[v[i], u[i]] + 0.003]
            img = cv2.imread(f'{a.views}/images/{fidx[j]:06d}.jpg')
            if img is not None and len(i): g_ = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255, (0, 0), 3); col[i] = g_[v[i], u[i]]
        L.append(col)
    A = np.array(L); A = A[:, np.isfinite(A).sum(0) >= 6]
    return float(np.nanmedian(np.nanpercentile(A, 90, 0) - np.nanpercentile(A, 10, 0))) if A.shape[1] >= 20 else 0.0
def bil(img, u, v):
    n_ = len(u); w_ = 1024; r_ = (n_ + w_ - 1) // w_
    if n_ == 0: return np.zeros((0, img.shape[2] if img.ndim == 3 else 1), np.float32)
    U = np.zeros(r_ * w_, np.float32); Vv = np.zeros(r_ * w_, np.float32); U[:n_] = u; Vv[:n_] = v
    return cv2.remap(img, U.reshape(r_, w_), Vv.reshape(r_, w_), cv2.INTER_LINEAR).reshape(r_ * w_, -1)[:n_]
plates = []
for pi, R_ in enumerate(regions):
    c_, n_, e1, e2 = R_['c'], R_['n'], R_['e1'], R_['e2']; pv = MV[np.unique(MF[R_['faces']])]
    u_, v_ = (pv - c_) @ e1, (pv - c_) @ e2; mg = 0.002; lo1, hi1, lo2, hi2 = u_.min() - mg, u_.max() + mg, v_.min() - mg, v_.max() + mg
    mm = max(a.mm, (max(hi1 - lo1, hi2 - lo2) * 1000) / a.max_px); s = mm / 1000; nu, nv = int(np.ceil((hi1 - lo1) / s)), int(np.ceil((hi2 - lo2) / s))
    c0 = c_ + lo1 * e1 + lo2 * e2
    mask = np.zeros((nv, nu), np.uint8); T3 = MV[MF[R_['faces']]]
    for t in T3: cv2.fillConvexPoly(mask, np.round(np.c_[(t - c0) @ e1, (t - c0) @ e2] / s * 4).astype(np.int32), 1, shift=2)
    k_ = int(round(2.0 / mm)) * 2 + 1; mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_, k_), np.uint8))
    if R_['k'] > 1:                                                                # merged face: what lies between its pieces, where the mesh is on the plane
        hull = np.zeros_like(mask); cv2.fillConvexPoly(hull, cv2.convexHull(np.argwhere(mask > 0)[:, ::-1].astype(np.int32)), 1)
        mask = cv2.morphologyEx(mask | between(c0, e1, e2, n_, nu, nv, s, R_['body'], hull) & hull, cv2.MORPH_CLOSE, np.ones((k_, k_), np.uint8))
    nl, lab, st_, _ = cv2.connectedComponentsWithStats(mask)                       # pieces of the face kept if large enough
    if nl > 1: mask = np.isin(lab, [i_ for i_ in range(1, nl) if st_[i_, cv2.CC_STAT_AREA] * mm * mm / 100 >= a.min_cm2 or st_[i_, cv2.CC_STAT_AREA] == st_[1:, cv2.CC_STAT_AREA].max()]).astype(np.uint8)
    cn, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); mask[:] = 0
    for c in cn:                                                                   # outline: the mesh's is ragged (triangles); a nearly convex face (solidity
        h = cv2.convexHull(c)                                                      # >= --hull) is its hull, any other one its outline smoothed (2 mm)
        if cv2.contourArea(c) >= a.hull * cv2.contourArea(h): cv2.drawContours(mask, [h], -1, 1, -1); continue
        one = np.zeros_like(mask); cv2.drawContours(one, [c], -1, 1, -1); one = cv2.GaussianBlur(one.astype(np.float32), (0, 0), 2.0 / mm) > 0.5
        c2, _ = cv2.findContours(one.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(mask, [cv2.approxPolyDP(x, 0.5 / mm, True) for x in c2], -1, 1, -1)
    gu, gv = np.meshgrid(np.arange(nu), np.arange(nv)); sel = mask.ravel() > 0; G3 = c0 + np.outer((gu.ravel()[sel] + 0.5) * s, e1) + np.outer((gv.ravel()[sel] + 0.5) * s, e2)
    cand = []
    for j, f in enumerate(fidx):
        R, t, k = VM[j][:3, :3], VM[j][:3, 3], K[j]; cam = -R.T @ t; d_ = cam - c_; ang = np.degrees(np.arccos(np.clip(d_ @ n_ / np.linalg.norm(d_), -1, 1)))
        if ang > a.max_angle: continue
        sub_ = G3[::max(1, len(G3) // 2000)]; q = sub_ @ R.T + t; uu = q[:, 0] / q[:, 2] * k[0, 0] + k[0, 2]; vv = q[:, 1] / q[:, 2] * k[1, 1] + k[1, 2]
        vis = ((q[:, 2] > 0.02) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)).mean()
        if vis < 0.5: continue
        cand.append((np.linalg.norm(d_) * (1 + ang / 45) / max(vis, 0.5), j, ang))
    cand = sorted(cand)[:a.frames]
    if len(cand) < 2: log(f'plate {pi}: only {len(cand)} frames see it squarely -> kept as Gaussians'); continue
    S = []
    for _, j, _ in cand:
        R, t, k = VM[j][:3, :3], VM[j][:3, 3], K[j]; q = G3 @ R.T + t; uu = q[:, 0] / q[:, 2] * k[0, 0] + k[0, 2]; vv = q[:, 1] / q[:, 2] * k[1, 1] + k[1, 2]
        if j not in DC: DC[j] = depth(j)
        ok = (q[:, 2] > 0.02) & (uu >= 0) & (uu < W - 1) & (vv >= 0) & (vv < H - 1); zi = np.full(len(G3), np.inf); zi[ok] = DC[j][np.round(vv[ok]).astype(int).clip(0, H - 1), np.round(uu[ok]).astype(int).clip(0, W - 1)]
        ok &= (q[:, 2] <= zi + 0.003) & (q[:, 2] >= zi - 0.006)                   # occluded by another part of the object, or no object behind it (the
        # outline past the ragged mesh edge: the frame shows the background there): left out, filled from the neighbouring texels
        img = cv2.imread(f'{a.views}/images/{fidx[j]:06d}.jpg').astype(np.float32) / 255; col = np.full((len(G3), 3), np.nan, np.float32); col[ok] = bil(img, uu[ok], vv[ok])
        full = np.full((nv * nu, 3), np.nan, np.float32); full[sel] = col; S.append(full.reshape(nv, nu, 3))
    S = np.stack(S); ref_med = np.nanmedian(S[0])
    for i_ in range(len(S)):
        com = np.isfinite(S[0][..., 0]) & np.isfinite(S[i_][..., 0])
        if com.sum() > 100: S[i_] *= np.nanmedian(S[0][com]) / max(np.nanmedian(S[i_][com]), 1e-3)   # exposure
    ref = cv2.cvtColor(np.nan_to_num(S[0]).astype(np.float32), cv2.COLOR_BGR2GRAY)
    for i_ in range(1, len(S)):                                                    # residual camera error: align each projection to the best frame
        g_ = cv2.cvtColor(np.nan_to_num(S[i_]).astype(np.float32), cv2.COLOR_BGR2GRAY); Wm = np.eye(3, dtype=np.float32)
        try:
            _, Wm = cv2.findTransformECC(ref, g_, Wm, cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
            if np.abs(Wm[:2, 2]).max() > 40 / mm * 0.25: raise cv2.error('too far')
            S[i_] = cv2.warpPerspective(S[i_], Wm, (nu, nv), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=np.nan)
        except cv2.error: S[i_] = np.nan
    med = np.nanmedian(S, 0); lq = np.nanpercentile(S, 25, axis=0); luma = np.nan_to_num(med) @ [0.114, 0.587, 0.299]
    O = np.where((luma < a.dark)[..., None], lq, med); miss = ~np.isfinite(O[..., 0]) & (mask > 0); O = np.nan_to_num(O)
    O8 = (np.clip(O, 0, 1) * 255).astype(np.uint8)
    if miss.any(): O8 = cv2.inpaint(O8, miss.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    O8[mask == 0] = cv2.inpaint(O8, (mask == 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)[mask == 0]   # bleed past the outline (texture filtering at the edge)
    cv2.imwrite(f'{a.out}/plate_{pi}.png', O8); cv2.imwrite(f'{a.out}/plate_{pi}_mask.png', mask * 255)
    plates.append(dict(i=pi, body=R_['body'], origin=c0.tolist(), e1=e1.tolist(), e2=e2.tolist(), n=n_.tolist(), mm=mm, size=[nu, nv], area_cm2=round(float(mask.sum() * mm * mm / 100), 1),
                       texture=os.path.abspath(f'{a.out}/plate_{pi}.png'), mask=os.path.abspath(f'{a.out}/plate_{pi}_mask.png'), frames=[fidx[j] for _, j, _ in cand],
                       missing_pct=round(float(miss.sum() / max(mask.sum(), 1) * 100), 1), dark_pct=round(float(((luma < a.dark) & (mask > 0)).sum() / max(mask.sum(), 1) * 100), 1)))
    gloss = view_spread(c0, e1, e2, n_, mask, mm) if plates[-1]['dark_pct'] >= a.dark_share else 0.0
    plates[-1]['gloss'] = round(gloss, 3)
    if plates[-1]['dark_pct'] >= a.dark_share and gloss >= a.gloss:                                    # dark glossy face: one colour (the darkest quarter: reflections only add light)
        inn = (mask > 0) & (luma < a.dark) & np.isfinite(lq[..., 0]); plates[-1]['uniform'] = [float(x) for x in np.median(lq[inn], 0)[::-1]]; plates[-1]['drawn'] = True
    log(f"plate {pi} ({R_['body']}): {nu} x {nv} px at {mm:.2f} mm, frames {plates[-1]['frames']}, unseen {plates[-1]['missing_pct']}%, dark {plates[-1]['dark_pct']}%, gloss {gloss:.3f}"
        + (f" -> drawn as one glossy colour {np.round(plates[-1]['uniform'], 3).tolist()} (screen / glass)" if plates[-1].get('drawn') else ''))
# ---- 3. Gaussians of the plates removed: from --above mm over the plane down to --keep-mm above the opposite surface of the body
#      (measured along the normal; the sides under the outline of a tapered body go too, the backing photo mesh shows there)
def depth_below(p, cut):
    c0, e1, e2, n_ = (np.array(p[k]) for k in ('origin', 'e1', 'e2', 'n')); s = p['mm'] / 1000; nu, nv = p['size']; g = max(1, int(round(2.0 / p['mm'])))
    gu, gv = np.meshgrid(np.arange(g // 2, nu, g), np.arange(g // 2, nv, g)); P3 = c0 + np.outer((gu.ravel() + 0.5) * s, e1) + np.outer((gv.ravel() + 0.5) * s, e2)
    loc, ri, ti = m.ray.intersects_location(P3 + n_ * 0.001, np.tile(-n_, (len(P3), 1)), multiple_hits=True)
    d = (P3[ri] - loc) @ n_; T = np.full(len(P3), np.inf); far = (d > 0.002) & (fn[ti] @ n_ < -0.5)       # the opposite face (facing away from the plate): side walls under a tapered outline do not stop it
    np.minimum.at(T, ri[far], d[far]); T = T.reshape(gu.shape); ok = np.isfinite(T)
    if ok.any() and not ok.all():                                                  # past the outline (the cut reaches over the rim): the nearest measured depth
        _, (iy, ix) = __import__('scipy.ndimage', fromlist=['x']).distance_transform_edt(~ok, return_indices=True); T = T[iy, ix]
    on = cut[gv, gu] & np.isfinite(T); thin = bool(on.any() and np.median(T[on]) <= a.thin_mm / 1000)   # the body's thickness under the face
    D = np.where(np.isfinite(T), T - a.keep_mm / 1000, a.below / 1000).clip(a.below / 1000, None) if thin else np.full(T.shape, a.below / 1000)
    return cv2.resize(D.astype(np.float32), (nu, nv), interpolation=cv2.INTER_NEAREST), thin
def printing(p):                                                                  # share of the face with sharp contrast (text, labels, logos, keys)
    t = cv2.imread(p['texture']).astype(np.float32) / 255; mk = cv2.imread(p['mask'], 0) > 127; g = cv2.GaussianBlur(t @ [0.114, 0.587, 0.299], (0, 0), 2)
    k = max(1, int(round(1.0 / p['mm']))); gm = np.maximum(np.abs(np.roll(g, -k, 1) - np.roll(g, k, 1)), np.abs(np.roll(g, -k, 0) - np.roll(g, k, 0)))
    inn = cv2.erode(mk.astype(np.uint8), np.ones((int(6 / p['mm']),) * 2, np.uint8)) > 0; return float((gm[inn] > 0.15).mean()) if inn.any() else 0.0
def print_mask(p):                                                                # where the face shows printing (sharp contrast), 2 mm wider
    t = cv2.imread(p['texture']).astype(np.float32) / 255; g = cv2.GaussianBlur(t @ [0.114, 0.587, 0.299], (0, 0), 2); k = max(1, int(round(1.0 / p['mm'])))
    gm = np.maximum(np.abs(np.roll(g, -k, 1) - np.roll(g, k, 1)), np.abs(np.roll(g, -k, 0) - np.roll(g, k, 0))); r = int(round(2.0 / p['mm']))
    return cv2.dilate((gm > 0.15).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
def marks(p, t, mk):                                                               # marks on a plain face (a stripe, a logo, even faint or light ones) from the
    mm = p['mm']; g = t @ [0.114, 0.587, 0.299]; f = max(1, int(round(2 / mm))); k = int(15 / 2) | 1   # plate texture: off the face's own shading (median
    sm = lambda x: cv2.resize(cv2.medianBlur((cv2.resize(x, (x.shape[1] // f, x.shape[0] // f), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8), k).astype(np.float32) / 255,
                              (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)   # over ~15 mm) or with an edge; joined, 2 mm wider
    bgc = np.dstack([sm(np.ascontiguousarray(t[..., c])) for c in range(3)]); dev = np.abs(cv2.GaussianBlur(g, (0, 0), 1 / mm) - bgc @ [0.114, 0.587, 0.299])
    g2 = cv2.GaussianBlur(g, (0, 0), 0.5 / mm); kk = max(1, int(round(1 / mm))); gm = np.maximum(np.abs(np.roll(g2, -kk, 1) - np.roll(g2, kk, 1)), np.abs(np.roll(g2, -kk, 0) - np.roll(g2, kk, 0)))
    inn = cv2.erode(mk.astype(np.uint8), np.ones((int(6 / mm),) * 2, np.uint8)) > 0; m = ((dev > 0.02) | (gm > 0.05)) & inn
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8); keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] * mm * mm >= 4; r = int(round(2 / mm))
    m = cv2.dilate(keep[lab].astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)); m = (cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(12 / mm),) * 2)) > 0) & mk
    return m, bgc
def blotches(p):                                                                   # large-scale blotches of the face's Gaussians: their colour smoothed over
    gi = f"{a.gs_in}/gs_{p['body']}.ply"                                           # ~400 neighbours (cm), minus a plane fit (the shading gradient), spread
    if not os.path.exists(gi): return 0.0                                          # (reflections and frame disagreement baked in; a clean face is flat)
    v = PlyData.read(gi)['vertex'].data; P = np.c_[v['x'], v['y'], v['z']]; op = 1 / (1 + np.exp(-v['opacity']))
    c0, e1, e2, n_ = (np.array(p[k]) for k in ('origin', 'e1', 'e2', 'n')); s = p['mm'] / 1000; nu, nv = p['size']
    mk = (cv2.erode((cv2.imread(p['mask'], 0) > 127).astype(np.uint8), np.ones((int(6 / p['mm']),) * 2, np.uint8)) > 0) & ~print_mask(p)
    ug = np.floor((P - c0) @ e1 / s).astype(int); vg = np.floor((P - c0) @ e2 / s).astype(int); ins = (ug >= 0) & (ug < nu) & (vg >= 0) & (vg < nv)
    on = np.zeros(len(P), bool); on[ins] = mk[vg[ins], ug[ins]]; on &= (np.abs((P - c0) @ n_) < 0.002) & (op > 0.3)
    if on.sum() < 200: return 0.0
    from scipy.spatial import cKDTree
    L = (0.5 + 0.28209479 * np.c_[v['f_dc_0'], v['f_dc_1'], v['f_dc_2']][on]) @ [0.299, 0.587, 0.114]; Q = P[on]; _, nb = cKDTree(Q).query(Q, k=min(400, len(Q)))
    Ls = np.median(L[nb], 1); A = np.c_[Q @ e1, Q @ e2, np.ones(len(Q))]; return float(np.std(Ls - A @ np.linalg.lstsq(A, Ls, rcond=None)[0]))
LO = {}
for p in list(plates):                                                             # a plate on a THICK body is kept only where it shows printing: a plain
    lo, thin = depth_below(p, cv2.imread(p['mask'], 0) > 127); pr = printing(p)   # face there is drawn as well by its Gaussians, and a plate would only add a seam
    if not p.get('drawn') and pr < a.plain_print:                                  # a PLAIN face whose Gaussians came out blotchy: one measured colour (PBR),
        b_ = blotches(p); p['blotches'] = round(b_, 3)                             # its printing (a stripe, a logo) stays as Gaussians through holes in the plate
        if b_ > a.blotch:
            mk = cv2.imread(p['mask'], 0) > 127; tex = cv2.imread(p['texture']).astype(np.float32) / 255; pm, bgc = marks(p, tex, mk); col = np.median(tex[mk & ~pm], 0)
            w = cv2.GaussianBlur(pm.astype(np.float32), (0, 0), 0.5 / p['mm'])[..., None]; dr = np.clip(col + w * (tex - bgc), 0, 1)   # the marks over the face's one colour
            p['texture'] = p['texture'].replace('.png', '_drawn.png'); cv2.imwrite(p['texture'], (dr * 255).astype(np.uint8)); p['colour'] = [float(x) for x in col[::-1]]; p['drawn'] = True
            log(f"plate {p['i']}: plain face (printing {pr * 100:.1f}%), its Gaussians blotchy ({b_:.3f} > {a.blotch}) -> drawn: one colour {np.round(p['colour'], 3).tolist()} "
                f"with the plate's own marks (stripe, logo: {pm[mk].mean() * 100:.1f}% of it, shading taken out)")
    if not thin and pr < a.min_print and not p.get('drawn'):
        log(f"plate {p['i']}: thick body, plain face (printing {pr * 100:.2f}% < {a.min_print * 100:.1f}%) -> kept as Gaussians"); plates.remove(p); continue
    LO[p['i']] = (lo, thin); p['printing_pct'] = round(pr * 100, 2); p['thin_body'] = thin
for nm in names:
    gi = f'{a.gs_in}/gs_{nm}.ply'
    if not os.path.exists(gi): continue
    v = PlyData.read(gi)['vertex'].data; P = np.c_[v['x'], v['y'], v['z']]; drop = np.zeros(len(P), bool)
    for p in plates:
        if p['body'] != nm or not (a.draw or p.get('drawn')): continue
        c0, e1, e2, n_ = (np.array(p[k]) for k in ('origin', 'e1', 'e2', 'n')); s = p['mm'] / 1000; nu, nv = p['size']
        mk = cv2.imread(p['mask'], 0) > 127; lo, thin = LO[p['i']]
        both = thin and any(q is not p and q['body'] == nm and float(np.dot(q['n'], p['n'])) < -0.9 and (a.draw or q.get('drawn')) for q in plates)
        ed = -a.edge_both if both else a.edge if thin else a.edge_thick; er = int(round(abs(ed) / p['mm']))   # both faces plated (a lid: screen + back): the
        # rounded rim between them lies past the flat regions' outlines, its Gaussians seen only at grazing angles came out as a ragged black / white band
        pd = er if ed < 0 else 0; mk = np.pad(mk, pd); lo_ = np.pad(lo, pd, mode='edge')   # a cut past the outline reaches past the plate's raster too (the rim lies there)
        cut = (cv2.erode if ed > 0 else cv2.dilate)(mk.astype(np.uint8), np.ones((2 * er + 1, 2 * er + 1), np.uint8)) > 0
        dg = (P - c0) @ n_; ug = np.floor((P - c0) @ e1 / s).astype(int) + pd; vg = np.floor((P - c0) @ e2 / s).astype(int) + pd; ins = (ug >= 0) & (ug < nu + 2 * pd) & (vg >= 0) & (vg < nv + 2 * pd)
        hit = np.zeros(len(P), bool); hit[ins] = cut[vg[ins], ug[ins]]; dl = np.zeros(len(P)); dl[ins] = lo_[vg[ins], ug[ins]]
        if p.get('holes'):                                                          # printing shows through the plate's holes: its Gaussians stay
            pm_ = np.pad(cv2.imread(p['mask_plain'], 0) > 127, pd, constant_values=True); keep = np.zeros(len(P), bool); keep[ins] = ~pm_[vg[ins], ug[ins]]; hit &= ~keep
        drop |= hit & (dg > -dl) & (dg < a.above / 1000)
        if p.get('drawn'):                                                          # an opaque glossy plate: Gaussians behind it whose 2-sigma
            sc_ = np.exp(np.c_[v['scale_0'], v['scale_1'], v['scale_2']]); q_ = np.c_[v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']]; q_ = q_ / np.linalg.norm(q_, axis=1, keepdims=True)   # extent pokes
            w_, x_, y_, z_ = q_.T                                                    # through it show as streaks on the screen
            Rm = np.stack([np.c_[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)], np.c_[2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)],
                           np.c_[2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)]], 1)
            sig = np.sqrt(((np.einsum('nji,j->ni', Rm, n_) * sc_) ** 2).sum(1)); poke = hit & ~drop & (dg + 2 * sig > -0.0005); drop |= poke
            log(f"plate {p['i']}: {poke.sum()} Gaussians behind it reaching its surface (2 sigma) removed")
        log(f"plate {p['i']}: {('thin body plated on both faces: its rim Gaussians go up to ' + str(a.edge_both) + ' mm past the outline (the backing draws the rim)') if both else 'thin body (<= ' + str(a.thin_mm) + ' mm): its rim Gaussians go too' if thin else 'thick body: the rim keeps its Gaussians'}")
    PlyData([PlyElement.describe(v[~drop], 'vertex')]).write(f'{a.gs_out}/gs_{nm}.ply'); log(f'{nm}: {drop.sum()} of {len(P)} Gaussians replaced by plates' if drop.any() else f'{nm}: Gaussians kept (plates are a reference only)')
json.dump(dict(plates=plates, draw=bool(a.draw), source='measured: flat regions of the fitted mesh, textures from the real frames'), open(f'{a.out}/plates.json', 'w'), indent=1)
log(f'{len(plates)} plates -> {a.out}/plates.json')
