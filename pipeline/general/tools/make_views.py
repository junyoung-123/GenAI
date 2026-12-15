"""Training views for the appearance layer from the unified + drift-corrected cameras: every frame (orbit and close-up) gets
its corrected camera and a mask = silhouette of the fitted mesh (dilated a little), so far and close frames are consistent.
Close-ups cut by the image border: a large block inside the fitted shape that the SAM3 mask leaves out -> weights/NNNNNN.png (0 there:
unknown, not background). Hold-out frames: the per-direction hold-out set of frame_select.json. Output dir: images/NNNNNN.jpg (links), masks/NNNNNN.png,
views.npz {full_idx, K (full res), viewmat (object frame -> camera), holdout, W, H}
Usage: make_views.py <ingest dir> <cameras_corrected.npz> <fitted_mesh.glb> <out_dir> [--dilate-px 4]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, json, argparse, numpy as np, torch, trimesh, cv2
import nvdiffrast.torch as dr
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('cams'); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--dilate-px', type=int, default=4); ap.add_argument('--masks', default=None, help='use these object masks (masks_sam3.py) instead of the mesh silhouette'); ap.add_argument('--unknown-erode', type=int, default=8); ap.add_argument('--unknown-open', type=int, default=25); ap.add_argument('--unknown-area', type=int, default=3000, help='close-ups: a block of at least this many px inside the fitted shape that the mask leaves out is unknown (weight 0), not background'); ap.add_argument('--bad', default=None, help='bad_frames.json from fit_object.py: frames to leave out'); a = ap.parse_args()
os.makedirs(f'{a.out}/images', exist_ok=True); os.makedirs(f'{a.out}/masks', exist_ok=True); dev = 'cuda'
info = json.load(open(f'{a.cap}/capture.json')); v2f = info['video_frame_to_full']; W, H = info['image_size']
C = np.load(a.cams); fidx, K, VM = list(C['full_idx']), C['K'], C['viewmat']
bad = set(json.load(open(a.bad))['bad_camera_frames']) if a.bad else set(); keep = [j for j, f in enumerate(fidx) if f not in bad and (not a.masks or os.path.exists(f'{a.masks}/{f:06d}.png'))]
fidx, K, VM = [fidx[j] for j in keep], K[keep], VM[keep]; whole = []; unknown = []
sel = json.load(open(f'{a.cap}/frame_select.json')) if os.path.exists(f'{a.cap}/frame_select.json') else {'holdout': []}
hold_full = {v2f[k] for k in sel['holdout']}
m = trimesh.load(a.mesh, force='mesh'); V = torch.tensor(m.vertices, device=dev, dtype=torch.float32); F = torch.tensor(m.faces.astype(np.int32), device=dev); g = dr.RasterizeCudaContext()
for j, f in enumerate(fidx):
    R, t, k = VM[j][:3, :3], VM[j][:3, 3], K[j]
    q = V @ torch.tensor(R.T, device=dev, dtype=torch.float32) + torch.tensor(t, device=dev, dtype=torch.float32); z = q[:, 2:3]
    clip = torch.cat([2 * (q[:, :1] * k[0, 0] / z + k[0, 2]) / W - 1, 2 * (q[:, 1:2] * k[1, 1] / z + k[1, 2]) / H - 1, (z - 0.02) / 10 * 2 - 1, torch.ones_like(z)], 1) * z
    r, _ = dr.rasterize(g, clip[None].contiguous(), F, (H, W)); s = (r[0, ..., 3] > 0).cpu().numpy().astype(np.uint8) * 255
    if a.masks:
        ms = s; s = cv2.imread(f'{a.masks}/{f:06d}.png', 0); mk = s > 127
        if mk[:4].any() or mk[-4:].any() or mk[:, :4].any() or mk[:, -4:].any():    # object cut by the image border (close-up): SAM3 can leave a large piece out
            a_ = cv2.resize(ms, (W // 4, H // 4), interpolation=cv2.INTER_AREA) > 127; b_ = cv2.resize(mk.astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA) > 0
            best = max(((dx, dy) for dx in range(-16, 17) for dy in range(-16, 17)), key=lambda d: (np.roll(a_, d, (1, 0)) & b_).sum() / max((np.roll(a_, d, (1, 0)) | b_).sum(), 1))
            ms_ = np.roll(ms > 127, (best[0] * 4, best[1] * 4), (1, 0)).astype(np.uint8)   # camera not registered yet (close-ups are, in the Gaussian fit): outline shifted onto the mask
            miss = cv2.erode(ms_, np.ones((2 * a.unknown_erode + 1,) * 2, np.uint8)) & ~mk     # well inside the fitted shape, yet not in the mask
            miss = cv2.morphologyEx(miss.astype(np.uint8), cv2.MORPH_OPEN, np.ones((a.unknown_open,) * 2, np.uint8))   # blocks, not the thin strips a camera offset leaves
            n_, lab, st_, _ = cv2.connectedComponentsWithStats(miss, 8); big = [k for k in range(1, n_) if st_[k, cv2.CC_STAT_AREA] >= a.unknown_area]
            if big:                                                                  # unknown, not background: weight 0 in the Gaussian fit (else that piece of the object
                wt = np.isin(lab, big).astype(np.uint8); wt = cv2.dilate(wt, np.ones((2 * a.unknown_erode + 1,) * 2, np.uint8))   # is trained to be empty: a see-through, smeared corner)
                os.makedirs(f'{a.out}/weights', exist_ok=True); cv2.imwrite(f'{a.out}/weights/{f:06d}.png', ((1 - wt) * 255).astype(np.uint8)); unknown.append((f, int(wt.sum())))
    whole.append(bool(s.max() > 0 and not (s[:4].any() or s[-4:].any() or s[:, :4].any() or s[:, -4:].any())))
    if a.dilate_px: s = cv2.dilate(s, np.ones((2 * a.dilate_px + 1,) * 2, np.uint8))
    cv2.imwrite(f'{a.out}/masks/{f:06d}.png', s)
    d = f'{a.out}/images/{f:06d}.jpg'
    if not os.path.exists(d): os.symlink(os.path.abspath(f'{a.cap}/frames_full/{f:06d}.jpg'), d)
np.savez(f'{a.out}/views.npz', full_idx=np.array(fidx), K=K, viewmat=VM, holdout=np.array([f in hold_full for f in fidx]), whole=np.array(whole), W=W, H=H)
print(f'[views] close-ups whose mask leaves out a piece of the fitted shape (weight 0 there, not background): {len(unknown)} {unknown}')
print(f'[views] {len(fidx)} views ({sum(f in hold_full for f in fidx)} hold-out, {sum(whole)} whole-object, {len(bad)} bad-camera frames left out) -> {a.out}')
