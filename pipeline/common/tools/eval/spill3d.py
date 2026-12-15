"""red-spill pixels (render alpha>0.5 outside the photo mask) unprojected with the render depth: where are they relative to the fitted mesh"""
import sys, numpy as np, cv2, torch, torch.nn.functional as Fn, trimesh
from gsplat import rasterization
wd = sys.argv[1]; dev = 'cuda'; vdir = f'{wd}/views_r'
raw = open(f'{wd}/gs.ply', 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(nm)); c = {n: i for i, n in enumerate(nm)}; g = lambda k: torch.tensor(X[:, [c[x] for x in k]].copy(), device=dev)
nr = len([n for n in nm if n.startswith('f_rest')]) // 3; deg = int(np.sqrt(nr + 1)) - 1
means = g(['x', 'y', 'z']); sc = torch.exp(g(['scale_0', 'scale_1', 'scale_2'])); q = Fn.normalize(g(['rot_0', 'rot_1', 'rot_2', 'rot_3']), dim=-1); op = torch.sigmoid(g(['opacity'])[:, 0])
dc = g(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]; rest = g([f'f_rest_{j}' for j in range(3 * nr)]).view(-1, 3, nr).transpose(1, 2); col = torch.cat([dc, rest], 1)
V = np.load(f'{vdir}/views.npz'); VM, K, fids = V['viewmat'], V['K'], V['full_idx']; H, W = int(V['H']), int(V['W'])
m = trimesh.load(f'{wd}/fit/mesh_fit.glb', force='mesh'); pq = trimesh.proximity.ProximityQuery(m)
print('mesh bounds', np.round(m.bounds, 3).tolist(), 'gs bounds', np.round(X[:, :3].min(0), 3).tolist(), np.round(X[:, :3].max(0), 3).tolist())
allP = []
for j in range(len(fids)):
    mk = cv2.imread(f'{vdir}/masks/{fids[j]:06d}.png', 0)
    if mk is None: continue
    mk = cv2.dilate((mk > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    o, al, _ = rasterization(means, q, sc, op, col, torch.tensor(VM[j], device=dev, dtype=torch.float32)[None], torch.tensor(K[j], device=dev, dtype=torch.float32)[None], W, H, sh_degree=deg, render_mode='RGB+ED')
    a_ = al[0, ..., 0].cpu().numpy(); D = o[0, ..., 3].cpu().numpy(); sp = (a_ > 0.5) & ~mk
    if sp.sum() < 50: continue
    ys, xs = np.nonzero(sp); sel = np.random.default_rng(0).choice(len(ys), min(400, len(ys)), replace=False); ys, xs = ys[sel], xs[sel]; d = D[ys, xs]
    Kj = K[j]; pc = np.c_[(xs - Kj[0, 2]) / Kj[0, 0] * d, (ys - Kj[1, 2]) / Kj[1, 1] * d, d]; T = np.linalg.inv(VM[j]); pw = pc @ T[:3, :3].T + T[:3, 3]; allP.append(pw)
np.save('spillP.npy', np.concatenate(allP)); print('saved')
