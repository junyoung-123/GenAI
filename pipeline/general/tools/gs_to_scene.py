"""TRELLIS internal-frame Gaussians (variant_gs_internal.ply + variant_to_scene.npz) -> standard 3DGS ply in the target frame.
Usage: gs_to_scene.py <variant_dir> <out.ply>"""
import sys, numpy as np
from scipy.spatial.transform import Rotation as Rot
D, out = sys.argv[1], sys.argv[2]
raw = open(f'{D}/variant_gs_internal.ply', 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); names = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
X = np.frombuffer(body, np.float32).reshape(-1, len(names)).copy(); col = {n: i for i, n in enumerate(names)}
T = np.load(f'{D}/variant_to_scene.npz'); M, b = T['M'], T['b']; s = np.cbrt(abs(np.linalg.det(M))); R = (M / s).T
xyz = [col['x'], col['y'], col['z']]; X[:, xyz] = X[:, xyz] @ M + b
for k in ('scale_0', 'scale_1', 'scale_2'): X[:, col[k]] += np.log(s)
rc = [col['rot_0'], col['rot_1'], col['rot_2'], col['rot_3']]; q = X[:, rc]
qq = (Rot.from_matrix(R) * Rot.from_quat(np.c_[q[:, 1:], q[:, :1]])).as_quat(); X[:, rc] = np.c_[qq[:, 3:], qq[:, :3]]
keep = [n for n in names if n not in ('nx', 'ny', 'nz')]; Y = X[:, [col[n] for n in keep]].astype(np.float32)
with open(out, 'wb') as f:
    f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n' % len(Y) + ''.join(f'property float {n}\n' for n in keep) + 'end_header\n').encode()); f.write(Y.tobytes())
print(f'[gs2scene] {len(Y)} Gaussians, scale {s:.4f}, bounds {X[:, xyz].min(0).round(3)} .. {X[:, xyz].max(0).round(3)} -> {out}')
