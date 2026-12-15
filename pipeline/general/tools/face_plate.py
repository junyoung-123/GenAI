"""Flat face of an object as a textured surface instead of Gaussians (e.g. a laptop deck around the keys).
Gaussians fitted to a large flat, low-texture face come out as a slightly wavy, blotchy layer; the face ortho (plate_ortho.py,
sharp, from frames that see the whole face) is the real appearance of that face. This tool:
  1. finds the face region: triangles of the fitted mesh lying on the face plane (|d| < 3 mm, not on the hinged part),
     rasterised into the ortho grid -> face mask (face_mask.png)
  2. removes the Gaussians of that region (within --band mm of the plane, mask eroded by --edge mm so the rounded edges keep
     their Gaussians) -> <out ply>
The textured face mesh itself is built by build_articulated.py from the same mask.
Usage: face_plate.py <mesh_fit.glb> <hinge.npy (lid weights) or -> <ortho dir> <gs in.ply> <gs out.ply> [--band 8] [--edge 2]"""
import argparse, json, numpy as np, cv2, trimesh
from plyfile import PlyData, PlyElement
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('wl'); ap.add_argument('odir'); ap.add_argument('gs_in'); ap.add_argument('gs_out'); ap.add_argument('--also', nargs=2, action='append', default=[], metavar=('IN', 'OUT'), help='more Gaussian files to cut the same way (e.g. the hinged part)')
ap.add_argument('--band', type=float, default=8.0); ap.add_argument('--below', type=float, default=40.0); ap.add_argument('--edge', type=float, default=2.0); a = ap.parse_args()
G = json.load(open(f'{a.odir}/ortho.json')); c0, e1, e2, n = (np.array(G[k]) for k in ('origin', 'e1', 'e2', 'n')); s = G['mm'] / 1000; nu, nv = G['size']
m = trimesh.load(a.mesh, force='mesh', process=False); V = m.vertices; F = m.faces
wl = np.zeros(len(V)) if a.wl == '-' else np.load(a.wl)
d = (V - c0) @ n; uv = np.c_[(V - c0) @ e1, (V - c0) @ e2] / s
on = (np.abs(d) < 0.003) & (wl < 0.5); tri = on[F].all(1)
mask = np.zeros((nv, nu), np.uint8)
for t in F[tri]: cv2.fillConvexPoly(mask, np.round(uv[t]).astype(np.int32), 1)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))       # holes between triangles
cn, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); mask[:] = 0; cv2.drawContours(mask, [max(cn, key=cv2.contourArea)], -1, 1, -1)
# the face is light or dark against its surroundings in the ortho itself: its outline is the convex hull of the
# ortho region (Otsu split) that overlaps the mesh face most; the mesh mask only picks the region (its edge is ragged)
O = cv2.GaussianBlur(cv2.cvtColor(cv2.imread(f'{a.odir}/ortho.png'), cv2.COLOR_BGR2GRAY), (5, 5), 0); _, br = cv2.threshold(O, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
best = None
for cand in (br, 1 - br):
    nl, lab = cv2.connectedComponents(cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    for k in range(1, nl):
        ov = ((lab == k) & (mask > 0)).sum()
        if best is None or ov > best[0]: best = (ov, lab == k)
hull = cv2.convexHull(np.argwhere(best[1])[:, ::-1].astype(np.int32)); oh = np.zeros_like(mask); cv2.fillConvexPoly(oh, hull, 1)
mh = np.zeros_like(mask); cv2.fillConvexPoly(mh, cv2.convexHull(np.argwhere(mask > 0)[:, ::-1].astype(np.int32)), 1)
dl = int(round(2.0 / G['mm'])); mask = oh & cv2.dilate(mh, np.ones((2 * dl + 1, 2 * dl + 1), np.uint8))   # a white table next to a white face: the mesh limits the outline
cv2.imwrite(f'{a.odir}/face_mask.png', mask * 255)
er = int(round(a.edge / G['mm'])); cut = cv2.erode(mask, np.ones((2 * er + 1, 2 * er + 1), np.uint8)) if er else mask
for gi, go in [(a.gs_in, a.gs_out)] + a.also:
    p = PlyData.read(gi); v = p['vertex'].data; P = np.c_[v['x'], v['y'], v['z']]
    dg = (P - c0) @ n; ug = np.round((P - c0) @ e1 / s).astype(int); vg = np.round((P - c0) @ e2 / s).astype(int)
    ins = (ug >= 0) & (ug < nu) & (vg >= 0) & (vg < nv); hit = np.zeros(len(P), bool); hit[ins] = cut[vg[ins], ug[ins]] > 0
    drop = hit & (dg < a.band / 1000) & (dg > -a.below / 1000)   # also everything under the face inside the body: Gaussians are not hidden by the plate in Isaac
    PlyData([PlyElement.describe(v[~drop], 'vertex')]).write(go)
    print(f'[face] face area {mask.sum() * G["mm"] ** 2 / 100:.0f} cm2, removed {drop.sum()} of {len(P)} Gaussians -> {go}', flush=True)
