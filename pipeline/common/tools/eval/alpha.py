import sys, numpy as np, cv2, torch, torch.nn.functional as Fn
from gsplat import rasterization
ply, vdir, out = sys.argv[1:4]; dev = 'cuda'
raw = open(ply, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(nm)); c = {n: i for i, n in enumerate(nm)}; g = lambda k: torch.tensor(X[:, [c[x] for x in k]].copy(), device=dev)
nr = len([n for n in nm if n.startswith('f_rest')]) // 3; deg = int(np.sqrt(nr + 1)) - 1
means = g(['x', 'y', 'z']); sc = torch.exp(g(['scale_0', 'scale_1', 'scale_2'])); q = Fn.normalize(g(['rot_0', 'rot_1', 'rot_2', 'rot_3']), dim=-1); op = torch.sigmoid(g(['opacity'])[:, 0])
dc = g(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]; rest = g([f'f_rest_{j}' for j in range(3 * nr)]).view(-1, 3, nr).transpose(1, 2); col = torch.cat([dc, rest], 1)
V = np.load(f'{vdir}/views.npz'); VM, K, fids = V['viewmat'], V['K'], V['full_idx']; H, W = int(V['H']), int(V['W']); ho = np.nonzero(V['holdout'].astype(bool))[0]
rows = []
for j in ho[[3, 9]] if len(ho) > 9 else ho[:2]:
    o, al, _ = rasterization(means, q, sc, op, col, torch.tensor(VM[j], device=dev, dtype=torch.float32)[None], torch.tensor(K[j], device=dev, dtype=torch.float32)[None], W, H, sh_degree=deg)
    a_ = al[0, ..., 0].cpu().numpy(); mk = cv2.imread(f'{vdir}/masks/{fids[j]:06d}.png', 0) > 127; mk = cv2.erode(mk.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    print('frame', fids[j], 'alpha inside mask: <0.9 %.1f%%, <0.98 %.1f%%' % (100 * (a_[mk] < 0.9).mean(), 100 * (a_[mk] < 0.98).mean()))
    v = (np.clip(a_, 0, 1) * 255).astype(np.uint8); ys, xs = np.nonzero(mk); v = v[ys.min():ys.max(), xs.min():xs.max()]; rows.append(cv2.resize(v, (600, int(600 * v.shape[0] / v.shape[1]))))
cv2.imwrite(out, np.vstack(rows))
