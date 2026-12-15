"""Complete the per-frame object masks where the text prompt left out a whole part of the object (any object).
SAM3 asked for 'zed camera on a tripod' segmented only the camera in 28 of 98 frames; the fit then could not see that the tripod
part of the shape was right or wrong there, and those frames looked like broken cameras. Here, after the AI shape is placed
(stage 8):
  1. per frame, the placed shape's silhouette E, shifted in 2D onto the mask M (best overlap within --shift-px: the cameras are
     still coarse here); where E has a large piece the mask lacks (> --miss of E, inside E eroded by --erode-px), SAM3 is asked
     again with a BOX around E and M (the whole object) and a point on M
  2. of each answer that keeps >= 95 % of M, only the added pieces that are large (>= --min-piece of M), attached to M and
     mostly (>= --in-e) inside E dilated by --tol-px and solid (>= --solid) are added: a mask that grows into the table, a shadow or a chair behind
     does not count (a white laptop on a white table)
  3. otherwise the old mask stays
The placed shape, not a consensus of the masks themselves: a hull voted from the masks also fills space no view sees empty
(under a laptop lid, around a camera body) and let the table in.
Writes the masks in place (old ones to <masks>_text/), and <masks>/complete.json (per frame: miss before, decision).
Usage (env simfoundry, server): masks_complete.py <ingest dir> <cams.npz> <masks dir> <placed mesh.glb (camera frame)>"""
import os, sys, json, argparse, shutil, numpy as np, cv2, torch, trimesh
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('cams'); ap.add_argument('masks'); ap.add_argument('mesh')
ap.add_argument('--miss', type=float, default=0.06); ap.add_argument('--tol-px', type=int, default=40); ap.add_argument('--shift-px', type=int, default=100)
ap.add_argument('--erode-px', type=int, default=3, help='E is shrunk this much before judging what the mask lacks (thin parts: tripod legs are 10-15 px wide)'); ap.add_argument('--min-piece', type=float, default=0.03); ap.add_argument('--in-e', type=float, default=0.8); ap.add_argument('--only', default='', help='comma list of frames (test)')
ap.add_argument('--solid', type=float, default=0.93); ap.add_argument('--dry', type=int, default=0); a = ap.parse_args()
C = np.load(a.cams); fl = [int(f) for f in C['full_idx']]; m = trimesh.load(a.mesh, force='mesh', process=False); V, Fc = np.asarray(m.vertices), np.asarray(m.faces)
J = [j for j, f in enumerate(fl) if os.path.exists(f'{a.masks}/{f:06d}.png') and (not a.only or str(f) in a.only.split(','))]
def silhouette(j, H, W):
    q = V @ C['viewmat'][j][:3, :3].T + C['viewmat'][j][:3, 3]; k = C['K'][j]; ok = q[:, 2] > 0.02; z = np.maximum(q[:, 2], 1e-6)
    uv = np.c_[q[:, 0] / z * k[0, 0] + k[0, 2], q[:, 1] / z * k[1, 1] + k[1, 2]]; S = np.zeros((H, W), np.uint8); t = Fc[ok[Fc].all(1)]
    P_ = np.round(uv[t] * 4).astype(np.int32); a_ = P_[:, 1] - P_[:, 0]; b_ = P_[:, 2] - P_[:, 0]; ccw = a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0]
    for tri in P_[ccw < 0] if (ccw < 0).sum() > (ccw > 0).sum() else P_[ccw > 0]: cv2.fillConvexPoly(S, tri, 1, shift=2)   # front faces one by one (fillPoly of many
    return S > 0                                                                  # overlapping triangles cancels them out, even-odd)
def align(E, M):                                                                  # 2D shift of E onto M (coarse cameras), by overlap at 1/4 resolution
    s = 4; r = a.shift_px // s; e = cv2.resize(E.astype(np.float32), (E.shape[1] // s, E.shape[0] // s), interpolation=cv2.INTER_AREA)
    mm = cv2.copyMakeBorder(cv2.resize(M.astype(np.float32), (e.shape[1], e.shape[0]), interpolation=cv2.INTER_AREA), r, r, r, r, cv2.BORDER_CONSTANT)
    res = cv2.matchTemplate(mm, e, cv2.TM_CCORR); _, _, _, (x, y) = cv2.minMaxLoc(res); dx, dy = (x - r) * s, (y - r) * s
    return cv2.warpAffine(E.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (E.shape[1], E.shape[0])) > 0, (dx, dy)
sys.path.insert(0, os.environ['SF_SIMFOUNDRY']); from simfoundry.models.sam_v3 import SAM3
sam = None; rep = []; nfix = 0
def sam_box(img, box, pts):                                                      # SAM3's interactive predictor with a box and positive points (as SAM3.predict_segmentation_with_point)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        st = sam.model.set_image(img); pr = sam.model.model.inst_interactive_predictor; bo = st['backbone_out']['sam2_backbone_out']
        _, vf, _, _ = pr.model._prepare_backbone_features(bo); vf[-1] = vf[-1] + pr.model.no_mem_embed
        feats = [x.permute(1, 2, 0).view(1, -1, *s) for x, s in zip(vf[::-1], pr._bb_feat_sizes[::-1])][::-1]
        pr._features = {'image_embed': feats[-1], 'high_res_feats': feats[:-1]}; pr._is_image_set = True; pr._orig_hw = [(st['original_height'], st['original_width'])]
        m_, s_, _ = pr.predict(point_coords=np.array(pts, np.float32), point_labels=np.ones(len(pts), np.int32), box=np.array(box, np.float32), multimask_output=True)
        pr._features = None; pr._is_image_set = False
    return m_ > 0.5, s_
def pieces(A, M, Ed):                                                             # added pieces that are a missing PART: large, attached to the old mask, inside the shape
    A = cv2.morphologyEx(A.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(A)
    Mb = cv2.dilate(M.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    def solid(pc):                                                                # share of the piece's outline (closed, holes filled) it covers: a part of the object is
        cl = cv2.morphologyEx(pc.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)); ff = cl.copy()   # solid (0.94-1.0), a stretch of the table
        cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 2); return pc.sum() / max((ff != 2).sum(), 1)   # around a white laptop is speckled (0.84-0.92)
    keep = [c for c in range(1, n) if st[c, 4] >= a.min_piece * M.sum() and Ed[lab == c].mean() >= a.in_e and Mb[lab == c].any() and solid(lab == c) >= a.solid]
    return np.isin(lab, keep) if keep else np.zeros_like(M)
ker = np.ones((2 * a.tol_px + 1,) * 2, np.uint8)
for j in J:
    f = fl[j]; M = cv2.imread(f'{a.masks}/{f:06d}.png', 0) > 127; H, W = M.shape
    if not M.any(): continue
    E, sh = align(silhouette(j, H, W), M); Ein = cv2.erode(E.astype(np.uint8), np.ones((2 * a.erode_px + 1,) * 2, np.uint8)) > 0
    miss = (Ein & ~M).sum() / max(Ein.sum(), 1); r = dict(frame=f, miss=round(float(miss), 3), shift_px=[int(sh[0]), int(sh[1])])
    if miss > a.miss:
        if sam is None: sam = SAM3(enable_inst_interactivity=True)
        U = E | M; ys, xs = np.nonzero(U); pad = int(0.03 * np.hypot(H, W)); box = [max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, W - 1), min(ys.max() + pad, H - 1)]
        dt = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5); py, px = np.unravel_index(np.argmax(dt), dt.shape)
        cands, sc = sam_box(Image.open(f'{a.cap}/frames_full/{f:06d}.jpg').convert('RGB'), box, [(px, py)])
        Ed = cv2.dilate(E.astype(np.uint8), ker) > 0; best = None
        for c_ in cands:
            c_ = c_[0] if c_.ndim == 3 else c_
            if (c_ & M).sum() < 0.95 * M.sum(): continue                            # the new mask must keep the old one
            add = pieces(c_ & ~M, M, Ed)
            if add.sum() and (best is None or add.sum() > best.sum()): best = add
        if best is not None:
            r.update(fixed=True, added=round(float(best.sum() / M.sum()), 3)); nfix += 1
            if not a.dry:
                os.makedirs(f'{a.masks}_text', exist_ok=True); shutil.copy(f'{a.masks}/{f:06d}.png', f'{a.masks}_text/{f:06d}.png')
                cv2.imwrite(f'{a.masks}/{f:06d}.png', (best | M).astype(np.uint8) * 255)
            else: cv2.imwrite(f'{a.masks}/cand_{f:06d}.png', (best | M).astype(np.uint8) * 255)
        else: r.update(fixed=False)
        print(f'[mask-complete] frame {f}: {miss:.0%} of the placed shape outside the mask -> ' + (f'part added ({r["added"]:.0%} of the mask)' if r.get('fixed') else 'no part found, kept'), flush=True)
    rep.append(r)
json.dump(rep, open(f'{a.masks}/complete.json', 'w'), indent=1)
print(f'[mask-complete] {sum(r["miss"] > a.miss for r in rep)} of {len(rep)} masks lacked part of the placed shape; {nfix} completed', flush=True)
