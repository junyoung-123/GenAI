"""AI shape candidates for the object with Hunyuan3D 2.1, each from one real frame (no reconstruction needed).
A single view can hide parts (e.g. a thumb behind the palm, the space between tripod legs seen from above), so --candidates N
frames are taken from viewpoints spread evenly over the captured directions, around the object and from the table up to 60 deg
(farthest point sampling on the direction sphere, whole object in view); one
shape is generated per frame. The pipeline then keeps the candidate that fits the masks of ALL frames best (place_init).
RGBA crop: alpha = SAM3 mask, square, 10% margin, 1024 px.
Usage (env hunyuan, server): gen_hunyuan.py <ingest dir> <cams.npz> <masks dir> <out_dir> [--candidates 4] [--seed 0]
Writes <out_dir>/cand_K/{input_rgba.png, shape.glb} and <out_dir>/candidates.json"""
import os, sys, json, argparse, numpy as np, cv2, torch
ap = argparse.ArgumentParser(); ap.add_argument('cap'); ap.add_argument('cams'); ap.add_argument('masks'); ap.add_argument('out')
ap.add_argument('--candidates', type=int, default=5); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--frames', default='', help='comma list: generate from exactly these frames (test)'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
info = json.load(open(f'{a.cap}/capture.json')); v2f = info['video_frame_to_full']; sel = json.load(open(f'{a.cap}/frame_select.json'))
hold = {v2f[k] for k in sel['holdout']}; orbit = [v2f[k] for k in sel['extra']]; ctr = np.array(sel['centre'])
C = np.load(a.cams); fidx = list(C['full_idx']); VM = C['viewmat']
cands = []                                                                       # whole-object views: (unit direction object -> camera, mask area, frame)
for f in orbit:
    if f in hold or f not in fidx or not os.path.exists(f'{a.masks}/{f:06d}.png'): continue
    mk = cv2.imread(f'{a.masks}/{f:06d}.png', 0) > 127
    if mk.sum() == 0 or mk[:8].any() or mk[-8:].any() or mk[:, :8].any() or mk[:, -8:].any(): continue
    cpos = -VM[fidx.index(f)][:3, :3].T @ VM[fidx.index(f)][:3, 3]; d = cpos - ctr; d = d / np.linalg.norm(d); el = np.degrees(np.arcsin(d[1]))
    if 0 <= el <= 60: cands.append((d, float(mk.mean()), f))
picks, dirs = [], []                                                             # viewpoints spread evenly over the captured directions (around AND
if cands:                                                                        # up/down: from above the generator cannot see between and under parts,
    big = max(c[1] for c in cands)                                               # e.g. tripod legs, and fills them with guesses): farthest point sampling
    first = max(cands, key=lambda c: c[1] - 0.02 * abs(np.degrees(np.arcsin(c[0][1])) - 30)); picks.append(first[2]); dirs.append(first[0])   # on the direction sphere
    while len(picks) < min(a.candidates, len(cands)):                            # (ties: the larger mask = closer, sharper view)
        sc = [(min(np.degrees(np.arccos(np.clip(c[0] @ d_, -1, 1))) for d_ in dirs) + 5 * c[1] / big, c) for c in cands if c[2] not in picks]
        c = max(sc, key=lambda x: x[0])[1]; picks.append(c[2]); dirs.append(c[0])
if a.frames: picks = [int(x) for x in a.frames.split(',')]
print(f'[hunyuan] {len(picks)} candidate frames: {picks}', flush=True)
REPO = os.path.join(os.environ['SF_SIMFOUNDRY'], 'deps', 'Hunyuan3D-2.1'); sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])
from simfoundry.models.mesh_generator import Hunyuan
Hunyuan.set_repo_path(REPO); sys.path.insert(0, REPO)
from torchvision_fix import apply_fix; apply_fix()
out = os.path.abspath(a.out); cap = os.path.abspath(a.cap); masks = os.path.abspath(a.masks); cwd = os.getcwd(); os.chdir(REPO)
gen = Hunyuan(create_shape_pipeline=True, create_texture_pipeline=False); rec = []
for k, f in enumerate(picks):
    d_ = f'{out}/cand_{k}'; os.makedirs(d_, exist_ok=True)
    img = cv2.imread(f'{cap}/frames_full/{f:06d}.jpg'); mk = cv2.imread(f'{masks}/{f:06d}.png', 0) > 127
    ys, xs = np.nonzero(mk); cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; s = int(max(np.ptp(xs), np.ptp(ys)) * 1.2 / 2)
    rgba = np.dstack([img, mk.astype(np.uint8) * 255]); pad = cv2.copyMakeBorder(rgba, s, s, s, s, cv2.BORDER_CONSTANT, value=0)
    crop = cv2.resize(pad[int(cy):int(cy) + 2 * s, int(cx):int(cx) + 2 * s], (1024, 1024), interpolation=cv2.INTER_AREA); crop[crop[..., 3] < 128, :3] = 255
    cv2.imwrite(f'{d_}/input_rgba.png', crop)
    gen.generate_shape(out_fpath=f'{d_}/shape.glb', image_path=f'{d_}/input_rgba.png', generator=torch.Generator('cuda').manual_seed(a.seed))
    rec.append(dict(k=k, frame=int(f), mask_area=float(mk.mean()))); print(f'[hunyuan] candidate {k} from frame {f} -> {d_}/shape.glb', flush=True)
json.dump(rec, open(f'{out}/candidates.json', 'w'), indent=1)
