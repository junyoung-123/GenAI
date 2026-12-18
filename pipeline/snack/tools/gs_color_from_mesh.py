"""Gaussians coloured from the textured mesh they sit on (any object, one-photo path): TRELLIS paints its own appearance from the
photo(s) without knowing where each photo was taken from, so with a front and a back photo it blends them (the back's label on the
front). The mesh texture puts each photo where its camera saw (soft_shape.py), so each Gaussian takes the colour of the texture at
the nearest surface point (base colour, view-dependent terms cleared): the Gaussians and the mesh look the same.
Usage: gs_color_from_mesh.py <shape.npz (V, F, UV)> <shape_tex.png> <in.ply> <out.ply>"""
import sys, numpy as np, cv2, open3d as o3d
from plyfile import PlyData, PlyElement
sn, tx, gi, go = sys.argv[1:5]; S = np.load(sn); V, F, UV = S['V'].astype(np.float32), S['F'].astype(np.int64), S['UV'].astype(float)
T = cv2.cvtColor(cv2.imread(tx), cv2.COLOR_BGR2RGB).astype(np.float32) / 255; H, W = T.shape[:2]
v = PlyData.read(gi)['vertex'].data.copy(); P = np.c_[v['x'], v['y'], v['z']].astype(np.float32)
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(F.astype(np.uint32)))
cp = sc.compute_closest_points(o3d.core.Tensor(P)); pid = cp['primitive_ids'].numpy().astype(np.int64); pu = cp['primitive_uvs'].numpy()
t = F[pid]; uv = (1 - pu.sum(1))[:, None] * UV[t[:, 0]] + pu[:, :1] * UV[t[:, 1]] + pu[:, 1:] * UV[t[:, 2]]
X = np.clip(uv[:, 0] % 1 * (W - 1), 0, W - 1).astype(np.float32); Y = np.clip((1 - uv[:, 1] % 1) * (H - 1), 0, H - 1).astype(np.float32)
n = len(X); m = -(-n // 4096) * 4096; Xp = np.zeros(m, np.float32); Yp = np.zeros(m, np.float32); Xp[:n] = X; Yp[:n] = Y
col = cv2.remap(T, Xp.reshape(-1, 4096), Yp.reshape(-1, 4096), cv2.INTER_LINEAR).reshape(m, 3)[:n]
C0 = 0.28209479177387814
for j in range(3): v[f'f_dc_{j}'] = (col[:, j] - 0.5) / C0
rest = [k for k in v.dtype.names if k.startswith('f_rest_')]
for k in rest: v[k] = 0.0
PlyData([PlyElement.describe(v, 'vertex')]).write(go)
print(f'[gs-colour] {n} Gaussians coloured from the mesh texture at the nearest surface point (median {np.median(np.linalg.norm(cp["points"].numpy() - P, axis=1)) * 1000:.2f} mm away); '
      f'{len(rest)} view-dependent terms cleared -> {go}', flush=True)
