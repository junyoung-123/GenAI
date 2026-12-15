"""where the gs.ply render covers pixels the photo mask calls background (hold-out views): overlay + which Gaussians (3D) do it"""
import sys, numpy as np, cv2, torch, torch.nn.functional as Fn, json
from gsplat import rasterization
wd, out = sys.argv[1:3]; dev = 'cuda'; vdir = f'{wd}/views_r'
raw = open(f'{wd}/gs.ply', 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(nm)); c = {n: i for i, n in enumerate(nm)}; g = lambda k: torch.tensor(X[:, [c[x] for x in k]].copy(), device=dev)
nr = len([n for n in nm if n.startswith('f_rest')]) // 3; deg = int(np.sqrt(nr + 1)) - 1
means = g(['x', 'y', 'z']); sc = torch.exp(g(['scale_0', 'scale_1', 'scale_2'])); q = Fn.normalize(g(['rot_0', 'rot_1', 'rot_2', 'rot_3']), dim=-1); op = torch.sigmoid(g(['opacity'])[:, 0])
dc = g(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]; rest = g([f'f_rest_{j}' for j in range(3 * nr)]).view(-1, 3, nr).transpose(1, 2); col = torch.cat([dc, rest], 1)
V = np.load(f'{vdir}/views.npz'); VM, K, fids = V['viewmat'], V['K'], V['full_idx']; H, W = int(V['H']), int(V['W']); ho = np.nonzero(V['holdout'].astype(bool))[0]
rows = []; tot = []
for j in ho:
    mk = cv2.imread(f'{vdir}/masks/{fids[j]:06d}.png', 0) > 127; im = cv2.imread(f'{vdir}/images/{fids[j]:06d}.jpg')
    o, al, _ = rasterization(means, q, sc, op, col, torch.tensor(VM[j], device=dev, dtype=torch.float32)[None], torch.tensor(K[j], device=dev, dtype=torch.float32)[None], W, H, sh_degree=deg)
    a_ = al[0, ..., 0].cpu().numpy() > 0.5
    sp = a_ & ~mk; miss = mk & ~a_; tot.append((fids[j], sp.sum() / mk.sum() * 100, miss.sum() / mk.sum() * 100))
    v = im.copy(); v[sp] = (0, 0, 255); v[miss] = (255, 0, 0)
    ys, xs = np.nonzero(mk | a_); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); v = v[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20]
    rows.append(cv2.resize(v, (400, int(400 * v.shape[0] / v.shape[1]))))
for t in tot: print('frame %d  render outside mask %.2f%%  mask not rendered %.2f%% (of mask area)' % t)
h = max(r.shape[0] for r in rows); rows = [cv2.copyMakeBorder(r, 0, h - r.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
cv2.imwrite(out, np.vstack([np.hstack(rows[i:i + 4]) for i in range(0, len(rows) - len(rows) % 4, 4)]))
