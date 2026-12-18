"""Render a 3DGS (.ply, metric frame, y up) from virtual cameras on a sphere around it: RGB + alpha PNGs + cams.npz.
Used to bake the Gaussian appearance into a mesh texture (gs_bake_pbr.py), so the views can cover every side evenly.
Usage (env with gsplat): gs_render_views.py <splat.ply> <mesh.glb (for centre/size)> <out_dir> [--n 60] [--res 1024]
  --orbit DEG: the n views on one ring DEG above the object instead (a 360-degree turn, to look at), white behind it"""
import os, argparse, numpy as np, torch, torch.nn.functional as Fn, cv2, trimesh
from gsplat import rasterization
ap = argparse.ArgumentParser(); ap.add_argument('ply'); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=60); ap.add_argument('--res', type=int, default=1024); ap.add_argument('--orbit', type=float, default=None); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = 'cuda'
raw = open(a.ply, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); names = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(names)); col = {n: i for i, n in enumerate(names)}; T = lambda c: torch.tensor(X[:, [col[x] for x in c]], device=dev)
means = T(['x', 'y', 'z']); quats = Fn.normalize(T(['rot_0', 'rot_1', 'rot_2', 'rot_3']), dim=-1); scales = torch.exp(T(['scale_0', 'scale_1', 'scale_2'])); opac = torch.sigmoid(T(['opacity'])[:, 0])
nrest = sum(n.startswith('f_rest_') for n in names) // 3; deg = int(round(np.sqrt(nrest + 1))) - 1; sh = T(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]
if nrest: sh = torch.cat([sh, T([f'f_rest_{j}' for j in range(3 * nrest)]).reshape(-1, 3, nrest).transpose(1, 2)], 1)
m = trimesh.load(a.mesh, force='mesh'); c = (m.bounds[0] + m.bounds[1]) / 2; r = np.linalg.norm(m.extents) / 2; dist = r / np.tan(np.radians(22)); f_ = a.res / 2 / np.tan(np.radians(25))
K = np.array([[f_, 0, a.res / 2], [0, f_, a.res / 2], [0, 0, 1]]); up = np.array([0, 1., 0]); VMs = []
gold = np.pi * (3 - np.sqrt(5))
for i in range(a.n):                                                            # Fibonacci sphere, upper 85 % (the floor side is never seen)
    y = 1 - (i + 0.5) / a.n * 1.7; rr = np.sqrt(max(0, 1 - y * y)); th = gold * i; d = np.array([np.cos(th) * rr, y, np.sin(th) * rr])
    if a.orbit is not None: el, th = np.radians(a.orbit), 2 * np.pi * i / a.n; d = np.array([np.sin(th) * np.cos(el), np.sin(el), np.cos(th) * np.cos(el)])
    eye = c + d * dist; z = (c - eye) / np.linalg.norm(c - eye); xa = np.cross(z, -up if abs(z @ up) < 0.99 else np.array([0, 0, 1.])); xa /= np.linalg.norm(xa)
    if a.orbit is not None: xa = -xa                                            # a picture to look at: right-handed camera (x right, y down), not mirrored
    ya = np.cross(z, xa)
    R = np.stack([xa, ya, z]); V = np.eye(4); V[:3, :3] = R; V[:3, 3] = -R @ eye; VMs.append(V)
    with torch.no_grad():
        out, alpha, _ = rasterization(means, quats, scales, opac, sh, torch.tensor(V, device=dev, dtype=torch.float32)[None], torch.tensor(K, device=dev, dtype=torch.float32)[None], a.res, a.res, sh_degree=deg, packed=False)
    rgb = (out[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8); al = (alpha[0, ..., 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(f'{a.out}/{i:03d}.png', np.dstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), al]))
    if a.orbit is not None: k_ = al[..., None] / 255.0; cv2.imwrite(f'{a.out}/w{i:03d}.jpg', (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) * k_ + 255 * (1 - k_)).astype(np.uint8))
np.savez(f'{a.out}/cams.npz', K=np.tile(K, (a.n, 1, 1)), viewmat=np.array(VMs), W=a.res, H=a.res); print(f'[gsviews] {a.n} views -> {a.out}')
