"""Ortho image of a flat face of a fitted object from the real frames, and per-part height from multi-view photo-consistency.
  ortho : the largest up-facing flat face of the fitted mesh (e.g. a laptop deck, a cabinet top) is gridded at --mm per px;
          every frame that sees it within --max-angle deg is projected onto the grid, robust (median) colour per texel
  height: given part masks on the ortho grid (sam3_parts.py on ortho.png), each part is swept along the face normal
          (--range mm) and the height where the frames agree best (lowest normalised colour variance) is kept,
          relative to the face itself (swept the same way on the part-free area)
Usage: plate_ortho.py ortho <views dir> <mesh_fit.glb> <out_dir> [--mm 0.25]
       plate_ortho.py height <views dir> <out_dir> <parts.npz> [--range 4]"""
import os, sys, json, argparse, numpy as np, cv2, torch, trimesh
from collections import deque
ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('views'); ap.add_argument('a2'); ap.add_argument('a3', nargs='?')
ap.add_argument('--mm', type=float, default=0.25); ap.add_argument('--max-angle', type=float, default=45); ap.add_argument('--range', type=float, default=4.0); ap.add_argument('--step', type=float, default=0.2)
ap.add_argument('--max-frames', type=int, default=6); a = ap.parse_args(); dev = 'cuda'
V = np.load(f'{a.views}/views.npz'); fidx = [int(f) for f in V['full_idx']]; K, VM = V['K'], V['viewmat']; W, H = int(V['W']), int(V['H'])
def bil(img, u, v):                                                             # bilinear lookup of many points (cv2.remap needs < 32k rows)
    n_ = len(u); w_ = 1024; r_ = (n_ + w_ - 1) // w_
    if n_ == 0: return np.zeros((0, img.shape[2]), np.float32)
    U = np.zeros(r_ * w_, np.float32); Vv = np.zeros(r_ * w_, np.float32); U[:n_] = u; Vv[:n_] = v
    return cv2.remap(img, U.reshape(r_, w_), Vv.reshape(r_, w_), cv2.INTER_LINEAR).reshape(r_ * w_, -1)[:n_]
def frames_seeing(c, n, corners=None):
    out = []
    for j, f in enumerate(fidx):
        R, t, k = VM[j][:3, :3], VM[j][:3, 3], K[j]; cam = -R.T @ t; d = cam - c; ang = np.degrees(np.arccos(np.clip(d @ n / np.linalg.norm(d), -1, 1)))
        if ang >= a.max_angle: continue
        if corners is not None:                                                 # the WHOLE face must be in the image (no cut-off frames)
            q = corners @ R.T + t; u = q[:, 0] / q[:, 2] * k[0, 0] + k[0, 2]; v = q[:, 1] / q[:, 2] * k[1, 1] + k[1, 2]
            if not ((q[:, 2] > 0.02).all() and (u >= 0).all() and (u < W).all() and (v >= 0).all() and (v < H).all()): continue
        out.append((np.linalg.norm(d), j))
    return [j for _, j in sorted(out)[:a.max_frames]]                              # closest first (most detail)
def sample(j, P):                                                               # colours of world points P (N,3) in frame j, NaN outside
    R, t, k = VM[j][:3, :3], VM[j][:3, 3], K[j]; q = P @ R.T + t; u = q[:, 0] / q[:, 2] * k[0, 0] + k[0, 2]; v = q[:, 1] / q[:, 2] * k[1, 1] + k[1, 2]
    img = cv2.imread(f'{a.views}/images/{fidx[j]:06d}.jpg').astype(np.float32) / 255
    ok = (q[:, 2] > 0.02) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1); out = np.full((len(P), 3), np.nan, np.float32)
    out[ok] = bil(img, u[ok], v[ok]); return out
if a.cmd == 'ortho':
    mesh, out = a.a2, a.a3; os.makedirs(out, exist_ok=True); m = trimesh.load(mesh, force='mesh'); up = np.array([0, 1., 0])
    fn, fa, fc = m.face_normals, m.area_faces, m.triangles_center; nb_ = [[] for _ in range(len(m.faces))]
    for x_, y_ in m.face_adjacency: nb_[x_].append(y_); nb_[y_].append(x_)
    lab = -np.ones(len(m.faces), int); best = None
    for seed in np.argsort(-fa):
        if lab[seed] >= 0 or fn[seed] @ up < 0.9: continue
        q = deque([seed]); lab[seed] = seed; mem = [seed]
        while q:
            f = q.popleft()
            for g in nb_[f]:
                if lab[g] < 0 and fn[g] @ fn[seed] > np.cos(np.radians(8)): lab[g] = seed; q.append(g); mem.append(g)
        if best is None or fa[mem].sum() > fa[best].sum(): best = np.array(mem)
    P = fc[best]; w_ = fa[best]; c = (P * w_[:, None]).sum(0) / w_.sum(); _, _, vt = np.linalg.svd((P - c) * np.sqrt(w_)[:, None], full_matrices=False); n = vt[2] * np.sign(vt[2] @ up)
    e1 = vt[0] - (vt[0] @ n) * n; e1 /= np.linalg.norm(e1); e2 = np.cross(e1, n)
    Vm = m.vertices; on = np.abs((Vm - c) @ n) < 0.012                         # the whole part around the face (up to its edges / hinge), not only the flat region
    P = Vm[on] if on.sum() > 100 else P
    a1, a2 = P @ e1, P @ e2; mg = 0.004; lo1, hi1, lo2, hi2 = np.percentile(a1, 0.5) - mg, np.percentile(a1, 99.5) + mg, np.percentile(a2, 0.5) - mg, np.percentile(a2, 99.5) + mg   # margin: parts reach the face edge
    s = a.mm / 1000; nu, nv = int((hi1 - lo1) / s), int((hi2 - lo2) / s); c0 = c - (c @ e1 - lo1) * e1 - (c @ e2 - lo2) * e2
    uu, vv = np.meshgrid(np.arange(nu) * s, np.arange(nv) * s); G = c0 + uu.reshape(-1, 1) * e1 + vv.reshape(-1, 1) * e2
    ci = [c0 + mg * e1 + mg * e2, c0 + (nu * s - mg) * e1 + mg * e2, c0 + mg * e1 + (nv * s - mg) * e2, c0 + (nu * s - mg) * e1 + (nv * s - mg) * e2]
    corners = np.array(ci); J = frames_seeing(c, n, corners); print(f'[ortho] face {nu}x{nv} px ({(hi1 - lo1) * 1000:.0f} x {(hi2 - lo2) * 1000:.0f} mm), {len(J)} frames see the whole face within {a.max_angle} deg: {[fidx[j] for j in J]}', flush=True)
    S = np.stack([sample(j, G) for j in J]); S = S / np.nanmedian(S.reshape(len(J), -1), axis=1)[:, None, None] * np.nanmedian(S)   # exposure normalise
    S = S.reshape(len(J), nv, nu, 3)                                            # align every frame's projection to the first (residual camera error) before fusing
    ref = cv2.cvtColor(np.nan_to_num(S[0]).astype(np.float32), cv2.COLOR_BGR2GRAY)
    for i_ in range(1, len(J)):
        g_ = cv2.cvtColor(np.nan_to_num(S[i_]).astype(np.float32), cv2.COLOR_BGR2GRAY); Wm = np.eye(3, dtype=np.float32)
        try:
            _, Wm = cv2.findTransformECC(ref, g_, Wm, cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
            S[i_] = cv2.warpPerspective(S[i_], Wm, (nu, nv), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=np.nan)
        except cv2.error: S[i_] = np.nan
    O = np.nanmedian(S, 0); O = np.nan_to_num(O)
    cv2.imwrite(f'{out}/ortho.png', (np.clip(O, 0, 1) * 255).astype(np.uint8))
    json.dump(dict(origin=c0.tolist(), e1=e1.tolist(), e2=e2.tolist(), n=n.tolist(), mm=a.mm, size=[nu, nv], frames=[fidx[j] for j in J]), open(f'{out}/ortho.json', 'w'), indent=1)
    print('[ortho] ->', out)
else:
    out, pz = a.a2, a.a3; G_ = json.load(open(f'{out}/ortho.json')); c0, e1, e2, n = (np.array(G_[k]) for k in ('origin', 'e1', 'e2', 'n')); nu, nv = G_['size']; s = G_['mm'] / 1000
    Z = np.load(pz); masks, labels = Z['masks'], Z['labels']
    ctr_ = c0 + nu * s / 2 * e1 + nv * s / 2 * e2; a.max_frames = 400; Jall = frames_seeing(ctr_, n)   # height needs parallax: spread over viewing angles
    dirs = []
    for j in Jall:
        cam = -VM[j][:3, :3].T @ VM[j][:3, 3]; d_ = cam - ctr_; dirs.append(d_ / np.linalg.norm(d_))
    dirs = np.array(dirs); J = [Jall[0]]                                        # farthest-point sampling of viewing directions
    while len(J) < min(24, len(Jall)):
        dd = np.min(1 - dirs @ dirs[[Jall.index(j) for j in J]].T, axis=1); J.append(Jall[int(np.argmax(dd))])
    print(f'[height] {len(J)} frames: {[fidx[j] for j in J]}', flush=True)
    imgs = {j: cv2.imread(f'{a.views}/images/{fidx[j]:06d}.jpg').astype(np.float32) / 255 for j in J}
    hs = np.arange(-a.range, a.range + 1e-6, a.step) / 1000
    def cost(pix, step=3):                                                       # photo-consistency over heights for ortho pixels pix (N,2 = row, col)
        pix = pix[::step]; base = c0 + pix[:, 1:2] * s * e1 + pix[:, 0:1] * s * e2; out_ = []
        for h in hs:
            P = base + h * n; cols = []
            for j in J:
                R, t, k = VM[j][:3, :3], VM[j][:3, 3], K[j]; q = P @ R.T + t; u = q[:, 0] / q[:, 2] * k[0, 0] + k[0, 2]; v = q[:, 1] / q[:, 2] * k[1, 1] + k[1, 2]
                ok = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1); c_ = np.full((len(P), 3), np.nan, np.float32)
                c_[ok] = bil(imgs[j], u[ok], v[ok])
                c_ = (c_ - np.nanmean(c_)) / (np.nanstd(c_) + 1e-6); cols.append(c_)            # per-frame normalised (exposure, contrast)
            out_.append(np.nanmean(np.nanvar(np.stack(cols), 0)))
        return np.array(out_)
    allm = masks.any(0) if len(masks) else np.zeros((nv, nu), bool); deck = np.argwhere(~cv2.dilate(allm.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool))
    cd = cost(deck, step=max(1, len(deck) // 6000)); h0 = hs[np.argmin(cd)]; print(f'[height] face itself at {h0 * 1000:+.2f} mm (sweep of the part-free area)', flush=True)
    res = []; Hmap = np.zeros((nv, nu), np.float32)
    for i, m_ in enumerate(masks):
        pix = np.argwhere(cv2.erode(m_.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if len(pix) < 50: continue
        cc = cost(pix, step=max(1, len(pix) // 1500)); h = hs[np.argmin(cc)] - h0; conf = float((np.median(cc) - cc.min()) / (np.median(cc) + 1e-9))
        res.append(dict(i=i, label=str(labels[i]), area_mm2=float(m_.sum() * G_['mm'] ** 2), height_mm=round(float(h) * 1000, 2), conf=round(conf, 3))); Hmap[m_] = h * 1000
    json.dump(dict(face_offset_mm=float(h0 * 1000), parts=res), open(f'{out}/heights.json', 'w'), indent=1)
    vis = cv2.applyColorMap(np.clip((Hmap + 2) / 4 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET); vis[~allm] = 0; cv2.imwrite(f'{out}/heights.png', vis)
    from collections import defaultdict; agg = defaultdict(list)
    for r in res: agg[r['label']].append(r['height_mm'])
    print('[height] ' + '; '.join(f'{k}: n={len(v)} median {np.median(v):+.2f} mm (IQR {np.percentile(v, 25):+.2f}..{np.percentile(v, 75):+.2f})' for k, v in agg.items()))
