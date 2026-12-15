"""Back face of a hinged panel (lid_plate.py plate.json: the panel rectangle, normal, thickness) as a texture from the
real frames, for any object with such a panel: Gaussians are drawn through meshes in Isaac, so Gaussians on the back of
a thin panel show through its front (a laptop's lid back seen through its screen). The back becomes a textured plate.
The back rectangle (panel rectangle moved back by the thickness) is gridded at --mm per px; every frame that sees it
from behind within --max-angle deg and inside the object mask gives a colour per texel; the median is kept.
Writes <out>/back.png and adds "back": {polygon, texture} to plate.json.
Usage: panel_back_ortho.py <plate.json> <views dir (views.npz, images/, masks/)> <out dir> [--mm 0.5] [--max-angle 50]"""
import os, json, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('plate', 'views', 'out')]; ap.add_argument('--mm', type=float, default=0.5); ap.add_argument('--max-angle', type=float, default=50); ap.add_argument('--max-frames', type=int, default=12); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
Pl = json.load(open(a.plate)); q = np.array(Pl['polygon']); n = np.array(Pl['normal']); th = Pl.get('thickness', 0.004)
qb = q - n * (th + 0.0003)                                                          # back face, a hair outside the slab
eu, ev = qb[1] - qb[0], qb[3] - qb[0]; Nu, Nv = int(np.linalg.norm(eu) * 1000 / a.mm), int(np.linalg.norm(ev) * 1000 / a.mm)
s, t = np.meshgrid((np.arange(Nu) + 0.5) / Nu, (np.arange(Nv) + 0.5) / Nv); X = qb[0] + s.reshape(-1, 1) * eu + t.reshape(-1, 1) * ev
V = np.load(f'{a.views}/views.npz'); ctr = qb.mean(0); use = []
for j, f in enumerate(V['full_idx']):
    Vm = V['viewmat'][j]; C = -Vm[:3, :3].T @ Vm[:3, 3]; d = C - ctr; cosang = (d @ -n) / np.linalg.norm(d)
    if cosang > np.cos(np.radians(a.max_angle)) and os.path.exists(f"{a.views}/images/{int(f):06d}.jpg"): use.append((cosang, j, int(f)))
use = sorted(use, reverse=True)[:a.max_frames]; S = []
for _, j, f in use:                                                                 # colour of every texel in this frame (NaN off the image / off the object)
    img = cv2.imread(f'{a.views}/images/{f:06d}.jpg').astype(np.float32); mk = cv2.imread(f'{a.views}/masks/{f:06d}.png', 0)
    Vm, K = V['viewmat'][j], V['K'][j]; P = X @ Vm[:3, :3].T + Vm[:3, 3]; z = P[:, 2]
    u = P[:, 0] / z * K[0, 0] + K[0, 2]; v = P[:, 1] / z * K[1, 1] + K[1, 2]; H, W = img.shape[:2]
    ok = (z > 0.05) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    if mk is not None: ok &= np.where(ok, mk[np.clip(v, 0, H - 1).astype(int), np.clip(u, 0, W - 1).astype(int)] > 127, False)
    c = np.full((len(X), 3), np.nan, np.float32); uu, vv = u[ok], v[ok]; x0, y0 = np.floor(uu).astype(int), np.floor(vv).astype(int); fx, fy = (uu - x0)[:, None], (vv - y0)[:, None]   # bilinear
    c[ok] = img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy; S.append(c)
if not S: print('[panel-back] no frame sees the back face: kept as Gaussians', flush=True); raise SystemExit
S = np.array(S); med = np.nanmedian(S, 0); seen = np.isfinite(med).all(1)
fill = np.nanmedian(med[seen], 0) if seen.any() else np.array([200, 200, 200.])
med[~seen] = fill; tex = med.reshape(Nv, Nu, 3).clip(0, 255).astype(np.uint8)
cv2.imwrite(f'{a.out}/back.png', tex[::-1])                                         # image row 0 = far edge (v = 1)
Pl['back'] = dict(polygon=qb.tolist(), texture=os.path.abspath(f'{a.out}/back.png'), frames=[f for _, _, f in use], seen=round(float(seen.mean()), 3))
json.dump(Pl, open(a.plate, 'w'), indent=1)
print(f'[panel-back] {Nu} x {Nv} texels from {len(use)} frames, {seen.mean() * 100:.0f} % seen -> {a.out}/back.png', flush=True)
