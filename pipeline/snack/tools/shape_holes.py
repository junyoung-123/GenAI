"""Through-holes the AI shape (Hunyuan3D) made: rays along its thinnest side over its outline (closed: a bite out of the edge
counts), the share that misses. A bag's AI shape had a hole where the photo showed a printed figure's feet. sf_object.sh tries other seeds
while it is over 0.5 % and keeps the shape with the least (real openings, a frame's, are in every seed).
Usage (simfoundry env): shape_holes.py <shape.glb>   -> prints the share (0..1)"""
import sys, numpy as np, trimesh, open3d as o3d, cv2
m = trimesh.load(sys.argv[1], force='mesh'); V = np.asarray(m.vertices, float); F = np.asarray(m.faces); e = np.ptp(V, 0); o = np.argsort(e)
pass                                                                                     # (any shape: the least-holed seed is kept; real openings are in every seed)
ax, i1, i2 = o[0], o[2], o[1]; N = 200; lo, hi = V.min(0), V.max(0); M = max(8, int(N * e[i2] / e[i1]))
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
g1, g2 = np.meshgrid(np.linspace(lo[i1], hi[i1], N), np.linspace(lo[i2], hi[i2], M))
Q = np.zeros((N * M, 3)); Q[:, i1] = g1.ravel(); Q[:, i2] = g2.ravel(); Q[:, ax] = hi[ax] + e.max(); D = np.zeros_like(Q); D[:, ax] = -1
hit = np.isfinite(sc.cast_rays(o3d.core.Tensor(np.c_[Q, D].astype(np.float32)))['t_hit'].numpy()).reshape(M, N).astype(np.uint8)
k = max(3, N // 12) | 1; cl = cv2.morphologyEx(np.pad(hit, k), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
print(f'{float(((cl > 0) & (hit == 0)).sum() / max(1, (cl > 0).sum())):.4f}')
