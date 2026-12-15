"""photo vs gs.ply render on 3 hold-out views (views_r cameras), cropped to the object. usage: gsreg.py <wd> <out.jpg>"""
import sys, numpy as np, cv2, torch, torch.nn.functional as Fn
from gsplat import rasterization
wd, out = sys.argv[1:3]; dev = 'cuda'; vdir = f'{wd}/views_r'
raw = open(f'{wd}/gs.ply', 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(nm)); c = {n: i for i, n in enumerate(nm)}; g = lambda k: torch.tensor(X[:, [c[x] for x in k]].copy(), device=dev)
nr = len([n for n in nm if n.startswith('f_rest')]) // 3; deg = int(np.sqrt(nr + 1)) - 1
means = g(['x', 'y', 'z']); sc = torch.exp(g(['scale_0', 'scale_1', 'scale_2'])); q = Fn.normalize(g(['rot_0', 'rot_1', 'rot_2', 'rot_3']), dim=-1); op = torch.sigmoid(g(['opacity'])[:, 0])
dc = g(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]; rest = g([f'f_rest_{j}' for j in range(3 * nr)]).view(-1, 3, nr).transpose(1, 2); col = torch.cat([dc, rest], 1)
V = np.load(f'{vdir}/views.npz'); VM, K, fids = V['viewmat'], V['K'], V['full_idx']; H, W = int(V['H']), int(V['W']); ho = np.nonzero(V['holdout'].astype(bool))[0]
ious = []
for j in ho:
    mk = cv2.imread(f'{vdir}/masks/{fids[j]:06d}.png', 0) > 127
    _, al, _ = rasterization(means, q, sc, op, col, torch.tensor(VM[j], device=dev, dtype=torch.float32)[None], torch.tensor(K[j], device=dev, dtype=torch.float32)[None], W, H, sh_degree=deg)
    a_ = al[0, ..., 0].cpu().numpy() > 0.5; ious.append((a_ & mk).sum() / max((a_ | mk).sum(), 1))
ious = np.array(ious); pick = ho[np.argsort(np.abs(ious - np.median(ious)))[:3]]; print('hold-out IoU median %.3f, picked' % np.median(ious), np.sort(ious)[[0, -1]])
rows = []
for j in sorted(pick):
    f = fids[j]; im = cv2.imread(f'{vdir}/images/{f:06d}.jpg'); mk = cv2.imread(f'{vdir}/masks/{f:06d}.png', 0) > 127
    o, al, _ = rasterization(means, q, sc, op, col, torch.tensor(VM[j], device=dev, dtype=torch.float32)[None], torch.tensor(K[j], device=dev, dtype=torch.float32)[None], W, H, sh_degree=deg)
    r = ((o[0] + (1 - al[0])).clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    ph = im.copy(); ph[~mk] = 255
    ys, xs = np.nonzero(mk); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); m = int(0.08 * max(y1 - y0, x1 - x0))
    y0, x0 = max(0, y0 - m), max(0, x0 - m); y1, x1 = min(H, y1 + m), min(W, x1 + m); s = max(y1 - y0, x1 - x0); cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    pad = lambda a: cv2.copyMakeBorder(a, s, s, s, s, cv2.BORDER_CONSTANT, value=(255, 255, 255))[cy + s - s // 2: cy + s + s // 2, cx + s - s // 2: cx + s + s // 2]
    rows.append(np.hstack([cv2.resize(pad(ph), (480, 480)), np.full((480, 8, 3), 255, np.uint8), cv2.resize(pad(r), (480, 480))]))
cv2.imwrite(out, np.vstack([np.vstack([r_, np.full((8, r_.shape[1], 3), 255, np.uint8)]) for r_ in rows]), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out)
