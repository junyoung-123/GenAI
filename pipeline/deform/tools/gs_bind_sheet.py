"""Gaussians that follow a deforming sheet. Each Gaussian is bound to its nearest triangle of the rest sheet (sheet_mesh.py):
barycentric position, offset along the normal, and its rotation in the triangle's own frame (edge, normal x edge, normal).
For any deformed vertex set the triangle frames give every Gaussian its new centre and rotation (scales unchanged: cloth and
paper bend, they hardly stretch). This is how the photo-real appearance follows the simulated cloth.
  bind:   gs_bind_sheet.py bind <gs.ply> <sheet.npz> <binding.npz> [--max-mm 5]      Gaussians farther than --max-mm from the sheet are dropped
  render: gs_bind_sheet.py render <gs.ply> <binding.npz> <traj.npz> <out.mp4>        traj.npz from cloth_demo.py: per frame the sheet's
          vertices (scene frame) and the cameras (viewmat world->camera OpenCV, K, W, H); renders with gsplat, side by side per camera
(env da3: gsplat)"""
import sys, argparse, numpy as np, torch
from scipy.spatial import cKDTree
def read_ply(p):
    raw = open(p, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
    return np.frombuffer(body, np.float32).reshape(-1, len(nm)).copy(), {n: i for i, n in enumerate(nm)}
def frames(V, F):                                                                       # per triangle: rotation (columns e1, e2, n)
    a, b, c = V[..., F[:, 0], :], V[..., F[:, 1], :], V[..., F[:, 2], :]
    n = np.cross(b - a, c - a); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    e1 = (b - a) / (np.linalg.norm(b - a, axis=-1, keepdims=True) + 1e-12); e2 = np.cross(n, e1)
    return np.stack([e1, e2, n], -1)
def qmat(q):                                                                            # wxyz -> rotation matrix
    q = q / np.linalg.norm(q, axis=-1, keepdims=True); w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
def matq(R):                                                                            # rotation matrix -> wxyz (robust branch per element)
    t = np.trace(R, axis1=-2, axis2=-1); q = np.zeros(R.shape[:-2] + (4,))
    w = np.sqrt(np.clip(1 + t, 0, None)) / 2; q[..., 0] = w; d = 4 * np.maximum(w, 1e-8)
    q[..., 1] = (R[..., 2, 1] - R[..., 1, 2]) / d; q[..., 2] = (R[..., 0, 2] - R[..., 2, 0]) / d; q[..., 3] = (R[..., 1, 0] - R[..., 0, 1]) / d
    bad = w < 0.1                                                                       # near 180 deg: from the largest diagonal
    if bad.any():
        Rb = R[bad]; i = np.argmax(np.stack([Rb[:, 0, 0], Rb[:, 1, 1], Rb[:, 2, 2]], 1), 1); qb = np.zeros((len(Rb), 4))
        for k_ in range(3):
            s = i == k_; j, l = (k_ + 1) % 3, (k_ + 2) % 3; r = np.sqrt(np.clip(1 + Rb[s, k_, k_] - Rb[s, j, j] - Rb[s, l, l], 1e-12, None)) * 2
            qb[s, 0] = (Rb[s, l, j] - Rb[s, j, l]) / r; qb[s, 1 + k_] = r / 4; qb[s, 1 + j] = (Rb[s, j, k_] + Rb[s, k_, j]) / r; qb[s, 1 + l] = (Rb[s, l, k_] + Rb[s, k_, l]) / r
        q[bad] = qb
    return q / np.linalg.norm(q, axis=-1, keepdims=True)
def bind(X, c, V, F, max_mm):
    P = X[:, [c['x'], c['y'], c['z']]].astype(float); cen = V[F].mean(1); _, cand = cKDTree(cen).query(P, k=8)
    best = np.full(len(P), np.inf); tri = np.zeros(len(P), int); bc = np.zeros((len(P), 3)); off = np.zeros(len(P))
    for j in range(cand.shape[1]):                                                       # exact closest point on each of the 8 nearest triangles
        t = cand[:, j]; a, b, cc = V[F[t, 0]], V[F[t, 1]], V[F[t, 2]]; n = np.cross(b - a, cc - a); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        d = ((P - a) * n).sum(1); q = P - d[:, None] * n; v0, v1, v2 = b - a, cc - a, q - a
        d00, d01, d11, d20, d21 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1), (v2 * v0).sum(1), (v2 * v1).sum(1); den = d00 * d11 - d01 * d01 + 1e-18
        r1 = (d11 * d20 - d01 * d21) / den; r2 = (d00 * d21 - d01 * d20) / den           # barycentric of the projection (may lie outside: a Gaussian past the sheet's edge)
        w1 = np.clip(r1, 0, 1); w2 = np.clip(r2, 0, 1); s = w1 + w2; w1, w2 = np.where(s > 1, w1 / s, w1), np.where(s > 1, w2 / s, w2)
        on = a + w1[:, None] * v0 + w2[:, None] * v1; dist = np.linalg.norm(P - on, axis=1); better = dist < best   # nearest triangle by the clamped point
        best[better] = dist[better]; tri[better] = t[better]; bc[better] = np.c_[1 - r1 - r2, r1, r2][better]; off[better] = d[better]   # unclamped: rest pose exact
    keep = best < max_mm / 1000; E = frames(V, F)[tri]
    R = qmat(X[:, [c['rot_0'], c['rot_1'], c['rot_2'], c['rot_3']]].astype(float)); Rl = np.einsum('nji,njk->nik', E, R)   # rotation in the triangle frame
    return dict(keep=keep, tri=tri, bc=bc, off=off, rot_local=Rl, F=F, V0=V)
def deform(B, Vn):
    t = B['tri']; F = B['F']; E = frames(Vn, F)[t]; P = (B['bc'][..., None] * Vn[F[t]]).sum(1) + B['off'][:, None] * E[:, :, 2]
    return P, matq(np.einsum('nij,njk->nik', E, B['rot_local']))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('args', nargs='+'); ap.add_argument('--max-mm', type=float, default=5.0); ap.add_argument('--size', type=int, default=0); a = ap.parse_args()
    if a.cmd == 'bind':
        gs, sheet, out = a.args; X, c = read_ply(gs); S = np.load(sheet); B = bind(X, c, S['V'], S['F'], a.max_mm)
        P, q = deform(B, S['V']); k = B['keep']; e = np.linalg.norm(P[k] - X[k][:, [c['x'], c['y'], c['z']]], axis=1) * 1000
        np.savez(out, **B); print(f'[gs-bind] {k.sum()} of {len(X)} Gaussians bound (within {a.max_mm} mm of the sheet; normal offset median {np.median(np.abs(B["off"][k])) * 1000:.2f} mm); '
                                  f'rest pose reproduced to {e.max():.4f} mm -> {out}', flush=True)
    elif a.cmd == 'render':
        gs, binding, traj, out = a.args; import cv2, torch.nn.functional as Fn
        from gsplat import rasterization
        X, c = read_ply(gs); B = dict(np.load(binding, allow_pickle=True)); k = B['keep']; X = X[k]; B = {n: (v[k] if n in ('tri', 'bc', 'off', 'rot_local') else v) for n, v in B.items()}
        T = np.load(traj); dev = 'cuda'; g = lambda ks: torch.tensor(X[:, [c[x] for x in ks]], device=dev)
        nr = len([n for n in c if n.startswith('f_rest')]) // 3; deg = int(np.sqrt(nr + 1)) - 1
        col = g(['f_dc_0', 'f_dc_1', 'f_dc_2'])[:, None]
        if nr: col = torch.cat([col, g([f'f_rest_{j}' for j in range(3 * nr)]).view(-1, 3, nr).transpose(1, 2)], 1)
        sc = torch.exp(g(['scale_0', 'scale_1', 'scale_2'])); op = torch.sigmoid(g(['opacity'])[:, 0]); VM = torch.tensor(T['viewmat'], device=dev, dtype=torch.float32); K = torch.tensor(T['K'], device=dev, dtype=torch.float32)
        W, H = int(T['W']), int(T['H']); vw = None
        for f_ in range(len(T['verts'])):
            P, q = deform(B, T['verts'][f_]); ims = []
            for ci in range(len(VM)):
                o, al, _ = rasterization(torch.tensor(P, device=dev, dtype=torch.float32), torch.tensor(q, device=dev, dtype=torch.float32), sc, op, col, VM[ci:ci + 1], K[ci:ci + 1], W, H, sh_degree=deg); o = o + (1 - al)              # white background
                ims.append((o[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1])
            fr = np.hstack(ims)
            if vw is None: vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), float(T['fps']) if 'fps' in T else 20.0, (fr.shape[1], fr.shape[0]))
            vw.write(fr)
        vw.release(); print(f'[gs-bind] {len(T["verts"])} frames, {len(X)} Gaussians -> {out}', flush=True)
if __name__ == '__main__': main()
