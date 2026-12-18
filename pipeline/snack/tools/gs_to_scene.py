"""TRELLIS internal-frame Gaussians (variant_gs_internal.ply + variant_to_scene.npz) -> standard 3DGS ply in the target frame.
Usage: gs_to_scene.py <variant_dir> <out.ply>"""
import sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
D, out = sys.argv[1], sys.argv[2]
raw = open(f'{D}/variant_gs_internal.ply', 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); names = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(names)).copy(); col = {n: i for i, n in enumerate(names)}
T = np.load(f'{D}/variant_to_scene.npz'); M, b = T['M'], T['b']; s = np.cbrt(abs(np.linalg.det(M))); R = (M / s).T
xyz = [col['x'], col['y'], col['z']]; X[:, xyz] = X[:, xyz] @ M + b
sk = [col['scale_0'], col['scale_1'], col['scale_2']]; rc = [col['rot_0'], col['rot_1'], col['rot_2'], col['rot_3']]; q = X[:, rc]
if np.allclose(M.T @ M / s ** 2, np.eye(3), atol=1e-3):                                  # a similarity (rotation x one scale): rotate, scale
    X[:, sk] += np.log(s)
    qq = (Rot.from_matrix(R) * Rot.from_quat(np.c_[q[:, 1:], q[:, :1]])).as_quat(); X[:, rc] = np.c_[qq[:, 3:], qq[:, :3]]
else:                                                                                    # per-axis scale too (a shape scaled to its measured W, D, H):
    Rq = Rot.from_quat(np.c_[q[:, 1:], q[:, :1]]).as_matrix(); S2 = np.exp(2 * X[:, sk])  # each covariance carried exactly: S' = M^T S M (points are
    Sg = np.einsum('nij,nj,nkj->nik', Rq, S2, Rq); Sg = np.einsum('ji,njk,kl->nil', M, Sg, M)   # rows: p' = p M + b), then its axes and lengths again
    w, U = np.linalg.eigh(Sg); U[np.linalg.det(U) < 0, :, 0] *= -1
    X[:, sk] = 0.5 * np.log(np.maximum(w, 1e-20)); qq = Rot.from_matrix(U).as_quat(); X[:, rc] = np.c_[qq[:, 3:], qq[:, :3]]
keep = [n for n in names if n not in ('nx', 'ny', 'nz')]; Y = X[:, [col[n] for n in keep]].astype(np.float32)
with open(out, 'wb') as f:
    f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(Y) + ''.join(f'property float {n}\n' for n in keep) + 'end_header\n').encode()); f.write(Y.tobytes())
print(f'[gs2scene] {len(Y)} Gaussians, scale {s:.4f}, bounds {X[:, xyz].min(0).round(3)} .. {X[:, xyz].max(0).round(3)} -> {out}')
