"""Object masks for every view (orbit AND close-ups) with SAM3, no reconstruction needed.
SAM3 text prompt per frame; among the instances keep the one that contains the projected object centre (frame_select.json,
point closest to all optical axes) with the best score, so the right object is picked when several look alike.
Optional --ref-mesh: a mesh already placed in the camera frame; then the instance with the best IoU to its silhouette wins.
Usage (env simfoundry, server): masks_sam3.py <ingest dir> <cams.npz> <out_dir> --prompt laptop [--ref-mesh m.glb]
Writes <out_dir>/NNNNNN.png (full-frame index, 255 = object) and sheet.jpg"""
import os, sys, json, argparse, numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])   # SimFoundry package (SAM3 wrapper ...), set by sf_config.sh
from simfoundry.models.sam_v3 import SAM3
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('cams'); ap.add_argument('out'); ap.add_argument('--prompt', required=True)
ap.add_argument('--ref-mesh', default=None); ap.add_argument('--frames', default=None, help="with cams = odo: key of frame_select.json whose video frames to segment (e.g. usable), AR poses from the odometry"); ap.add_argument('--conf', type=float, default=0.3); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
if a.cams == 'odo':                                                             # raw AR poses (before bundle adjustment) for candidate frames
    from scipy.spatial.transform import Rotation as Rot
    v2f = json.load(open(f'{a.cap}/capture.json'))['video_frame_to_full']; ks = json.load(open(f'{a.cap}/frame_select.json'))[a.frames]
    odo = np.genfromtxt(f'{a.cap}/odometry_full.csv', delimiter=',', skip_header=1); byf = {int(r[1]): r for r in odo}
    fidx = [v2f[k] for k in ks]; K = []; VM = []
    for f in fidx:
        r = byf[f]; Rc = Rot.from_quat(r[5:9]).as_matrix(); V_ = np.eye(4); V_[:3, :3] = Rc.T; V_[:3, 3] = -Rc.T @ r[2:5]; VM.append(V_)
        K.append(np.array([[r[9], 0, r[11]], [0, r[10], r[12]], [0, 0, 1]]))
    K, VM = np.array(K), np.array(VM)
else:
    C = np.load(a.cams); fidx, K, VM = list(C['full_idx']), C['K'], C['viewmat']
ctr = np.array(json.load(open(f'{a.cap}/frame_select.json'))['centre'])
ref = None
if a.ref_mesh:
    import trimesh; ref = trimesh.load(a.ref_mesh, force='mesh')
def ref_sil(j, W, H):
    R, t, k = VM[j][:3, :3], VM[j][:3, 3], K[j]; P = ref.vertices @ R.T + t; ok = P[:, 2] > 0.02
    uv = (P[:, :2] / np.maximum(P[:, 2:], 1e-6)) * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]; out = np.zeros((H, W), np.uint8)
    for f in ref.faces:
        if ok[f].all(): cv2.fillConvexPoly(out, uv[f].astype(np.int32), 1)
    return out > 0
def clean(mk):                                                                  # largest component, close small gaps, fill holes (white object on white table)
    m8 = mk.astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m8)
    if n > 1: m8 = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    k = max(3, int(0.012 * np.hypot(*mk.shape)) | 1); m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    pad = cv2.copyMakeBorder(m8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0); ff = pad.copy(); cv2.floodFill(ff, None, (0, 0), 1)
    return ((m8 > 0) | (ff[1:-1, 1:-1] == 0))
sam = SAM3(confidence_threshold=a.conf); thumbs = []; rep = []
for j, f in enumerate(fidx):
    img = Image.open(f'{a.cap}/frames_full/{f:06d}.jpg').convert('RGB'); W, H = img.size
    masks, boxes, scores = sam.predict_segmentation(img, a.prompt)
    p = VM[j][:3, :3] @ ctr + VM[j][:3, 3]; u, v = p[0] / p[2] * K[j][0, 0] + K[j][0, 2], p[1] / p[2] * K[j][1, 1] + K[j][1, 2]
    sil = ref_sil(j, W, H) if ref is not None else None; best, bi = -1, -1
    for i in range(len(masks)):
        mk = masks[i, 0] > 0.5
        if sil is not None: s = (mk & sil).sum() / max((mk | sil).sum(), 1)
        else:
            inside = 0 <= int(v) < H and 0 <= int(u) < W and mk[int(v), int(u)]
            s = float(scores[i]) + (1.0 if inside else 0.0)
        if s > best: best, bi = s, i
    mk = masks[bi, 0] > 0.5 if bi >= 0 else np.zeros((H, W), bool)
    mk = clean(mk)
    cv2.imwrite(f'{a.out}/{f:06d}.png', mk.astype(np.uint8) * 255); rep.append(dict(frame=int(f), instances=len(masks), score=round(float(best), 3), area=round(float(mk.mean()), 4)))
    t = np.array(img.resize((W // 8, H // 8))).astype(float); mm = cv2.resize(mk.astype(np.uint8), (W // 8, H // 8)) > 0; t[~mm] *= 0.3; thumbs.append(t.astype(np.uint8))
    print(f'[sam3] {j + 1}/{len(fidx)} frame {f}: {len(masks)} instances, pick score {best:.2f}, area {mk.mean():.3f}', flush=True)
cols = 12; rows = [np.hstack(thumbs[r * cols:(r + 1) * cols] + [np.zeros_like(thumbs[0])] * (cols - len(thumbs[r * cols:(r + 1) * cols]))) for r in range((len(thumbs) + cols - 1) // cols)]
Image.fromarray(np.vstack(rows)).save(f'{a.out}/sheet.jpg'); json.dump(rep, open(f'{a.out}/report.json', 'w'), indent=1); print('[sam3] done ->', a.out)
