"""Backing texture from the Gaussians themselves. The backing (a mesh a little inside the surface, behind each part's Gaussians)
shows through wherever the Gaussians are not fully opaque. Baked from the photos onto the AI mesh, its colours sit where the AI
mesh projects them, not where the Gaussians put them: black streaks on white plates, white squiggles on black fingers in the
simulator render. Here each texel takes the colour of the Gaussians nearest its point on the surface (opacity and distance
weighted, base colour), so what shows through is the colour already in front of it.
Writes a copy of the textured glb (same mesh and UVs) with the new texture.
Usage: gs_bake_backing.py <textured.glb (object_pbr.glb)> <gs.ply> <out.glb> [--k 8] [--size 2048]"""
import argparse, numpy as np, cv2, trimesh
from plyfile import PlyData
from scipy.spatial import cKDTree
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('glb'); ap.add_argument('gs'); ap.add_argument('out'); ap.add_argument('--k', type=int, default=8); ap.add_argument('--size', type=int, default=0)
a = ap.parse_args()
sc = trimesh.load(a.glb); gname, gm = list(sc.geometry.items())[0]
V, F, UV = np.asarray(gm.vertices, float), np.asarray(gm.faces), np.asarray(gm.visual.uv, float)
S = a.size or gm.visual.material.baseColorTexture.size[0]
v = PlyData.read(a.gs)['vertex'].data; G = np.c_[v['x'], v['y'], v['z']].astype(float)
op = 1 / (1 + np.exp(-v['opacity'].astype(float))); keep = op > 0.1; G, op = G[keep], op[keep]
col = np.clip(0.5 + 0.28209479 * np.c_[v['f_dc_0'], v['f_dc_1'], v['f_dc_2']][keep].astype(float), 0, 1)
fid = np.full((S, S), -1, np.int32); px = np.c_[UV[:, 0] * S - 0.5, (1 - UV[:, 1]) * S - 0.5]   # glTF: v down from the top
for f in range(len(F)):                                                             # which face covers each texel
    cv2.fillConvexPoly(fid, np.round(px[F[f]] * 16).astype(np.int32), f, lineType=cv2.LINE_8, shift=4)
ty, tx = np.nonzero(fid >= 0); ff = fid[ty, tx]; A_, B_, C_ = px[F[ff, 0]], px[F[ff, 1]], px[F[ff, 2]]
T = np.c_[tx, ty].astype(float); v0, v1, v2 = B_ - A_, C_ - A_, T - A_; d = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]; d[np.abs(d) < 1e-12] = 1e-12
b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / d; b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / d; b1, b2 = np.clip(b1, 0, 1), np.clip(b2, 0, 1)
b0 = np.clip(1 - b1 - b2, 0, 1); P = b0[:, None] * V[F[ff, 0]] + b1[:, None] * V[F[ff, 1]] + b2[:, None] * V[F[ff, 2]]   # texel -> surface point
dist, nn = cKDTree(G).query(P, k=a.k, workers=-1); w = op[nn] / (dist + 5e-4) ** 2; c = (col[nn] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
tex = np.zeros((S, S, 3), np.float32); tex[ty, tx] = c; filled = fid >= 0
for _ in range(16):                                                                 # pad past the UV island edges (no dark seams when sampled)
    if filled.all(): break
    blur = cv2.blur(tex * filled[..., None], (3, 3)); cnt = cv2.blur(filled.astype(np.float32), (3, 3)); grow = ~filled & (cnt > 0)
    tex[grow] = blur[grow] / cnt[grow, None]; filled |= grow
img = Image.fromarray((tex * 255 + 0.5).astype(np.uint8))
gm.visual.material.baseColorTexture = img; sc.export(a.out)
print(f'[bake-backing] {len(ty)} texels from {len(G)} Gaussians (k {a.k}), median distance {np.median(dist[:, 0]) * 1000:.2f} mm -> {a.out}', flush=True)
