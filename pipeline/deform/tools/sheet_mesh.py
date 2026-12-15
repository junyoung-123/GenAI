"""Simulation sheet of a thin deformable object (paper, card, cloth lying on the table), from the pipeline's textured mesh.
The fitted mesh of a sheet is a thin slab; the simulator wants one surface. Two orthographic renders of the textured mesh,
from straight above and straight below (gravity is -y, as everywhere in the pipeline), give per pixel the top and bottom
height and the top colour: the sheet is a regular triangle grid over the footprint (every pixel the object covers), at the
middle of the slab, textured with the top view. (Heights by ray casting at the grid points: pyrender's orthographic depth
buffer is not metric.) Thickness measured = median(top - bottom); at a few px per mm it is an upper
bound for paper, the material prior (deform_prior.py) gives the simulator's thickness.
Writes <out dir>/sheet.glb (textured, y up, scene frame), sheet.npz (V, F, UV, rest), sheet.json (size, area, thickness, spacing).
Usage: sheet_mesh.py <textured.glb (object_pbr.glb)> <out dir> [--cells 64] [--tex 1024]"""
import os, json, argparse, numpy as np, trimesh, cv2
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('glb'); ap.add_argument('out'); ap.add_argument('--cells', type=int, default=64, help='grid cells along the longer side')
ap.add_argument('--tex', type=int, default=1024); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sc = trimesh.load(a.glb); m = sc.to_geometry() if hasattr(sc, 'to_geometry') else sc
lo, hi = m.bounds; cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2; ext = max(hi[0] - lo[0], hi[2] - lo[2]) * 1.04; half = ext / 2
S = a.tex; S_ = ext / S                                                              # square view: pixel size S_ (m)
def ortho():                                                                       # top view colours (unlit), square, pixel size S_
    s_ = pyrender.Scene(ambient_light=[1.0, 1.0, 1.0], bg_color=[0, 0, 0, 0]); s_.add(pyrender.Mesh.from_trimesh(m))
    P = np.eye(4); P[:3, 3] = [cx, hi[1] + 0.05, cz]; P[:3, :3] = np.c_[[1, 0, 0], [0, 0, -1], [0, 1, 0]]   # columns: image right (+x), image up (-z), back (+y)
    s_.add(pyrender.OrthographicCamera(xmag=half, ymag=half, znear=0.01, zfar=(hi[1] - lo[1]) + 0.2), pose=P)
    r = pyrender.OffscreenRenderer(S, S); c, _ = r.render(s_, flags=pyrender.RenderFlags.FLAT | pyrender.RenderFlags.RGBA); r.delete(); return c   # row v -> z = cz - half + (v + 0.5) S_
ct = ortho(); cover = ct[..., 3] > 0
rays = trimesh.ray.ray_triangle.RayMeshIntersector(m)
def hit(O, d):                                                                        # first hit height along +-y per origin (nan: none)
    loc, ir, _ = rays.intersects_location(O, np.tile(d, (len(O), 1)), multiple_hits=False); y = np.full(len(O), np.nan); y[ir] = loc[:, 1]; return y
k = max(1, int(round(S / a.cells * (ext / max(hi[0] - lo[0], hi[2] - lo[2])))))     # pixels per grid cell
gi = np.arange(k // 2, S, k); GU, GV = np.meshgrid(gi, gi)                           # grid vertices at pixel centres
X = cx - half + (GU + 0.5) * S_; Z = cz - half + (GV + 0.5) * S_
yt = hit(np.c_[X.ravel(), np.full(X.size, hi[1] + 0.05), Z.ravel()], [0, -1, 0]).reshape(X.shape)
yb = hit(np.c_[X.ravel(), np.full(X.size, lo[1] - 0.05), Z.ravel()], [0, 1, 0]).reshape(X.shape)
ok = np.isfinite(yt) & np.isfinite(yb) & (cv2.erode(cover.astype(np.uint8), np.ones((3, 3), np.uint8))[GV, GU] > 0)   # not on the silhouette's last pixel
thick = float(np.median((yt - yb)[ok])); mid = yt - thick / 2
idx = -np.ones(ok.shape, int); idx[ok] = np.arange(ok.sum()); Y = np.where(ok, mid, 0)
V = np.c_[X[ok], Y[ok], Z[ok]]; UV = np.c_[(GU[ok] + 0.5) / S, 1 - (GV[ok] + 0.5) / S]   # glTF v up
F = []
for r in range(ok.shape[0] - 1):
    for c in range(ok.shape[1] - 1):
        q = idx[r, c], idx[r, c + 1], idx[r + 1, c + 1], idx[r + 1, c]
        if min(q) >= 0: F += [(q[0], q[2], q[1]), (q[0], q[3], q[2])]               # normals +y (top side up)
        elif sum(x >= 0 for x in q) == 3: t = [x for x in q if x >= 0]; F.append(tuple(t) if np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])[1] > 0 else (t[0], t[2], t[1]))
F = np.array(F); comp = trimesh.graph.connected_components(trimesh.Trimesh(V, F, process=False).face_adjacency, nodes=np.arange(len(F)))
F = F[np.sort(max(comp, key=len))]                                                  # one piece: the largest connected part
used = np.unique(F); ui = -np.ones(len(V), int); ui[used] = np.arange(len(used)); Vs, Fs, UVs = V[used], ui[F], UV[used]
tex = ct[..., :3].copy(); al = ct[..., 3] > 0                                         # top colours; pad past the edge so filtering does not pull in black
for _ in range(8):
    acc = cv2.blur(tex.astype(np.float32) * al[..., None], (3, 3)); w = cv2.blur(al.astype(np.float32), (3, 3)); g = ~al & (w > 0)
    tex[g] = (acc[g] / w[g][:, None]).astype(np.uint8); al |= g
mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex), metallicFactor=0.0, roughnessFactor=0.8, doubleSided=True)
out = trimesh.Trimesh(Vs, Fs, visual=trimesh.visual.TextureVisuals(uv=UVs, material=mat), process=False); out.export(f'{a.out}/sheet.glb')
np.savez(f'{a.out}/sheet.npz', V=Vs, F=Fs, UV=UVs, thickness=thick, spacing=k * S_)
sz = np.ptp(Vs[:, [0, 2]], 0); info = dict(size_mm=[round(float(x) * 1000, 1) for x in sz], area_cm2=round(float(out.area) * 1e4, 1), thickness_measured_mm=round(thick * 1000, 2),
            spacing_mm=round(k * S_ * 1000, 2), vertices=len(Vs), triangles=len(Fs), height_range_mm=round(float(np.ptp(Vs[:, 1])) * 1000, 1))
json.dump(info, open(f'{a.out}/sheet.json', 'w'), indent=1); print(f'[sheet] {info} -> {a.out}/sheet.glb', flush=True)
