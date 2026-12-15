"""Flat dark inner panel of a hinged part (e.g. a laptop screen) instead of Gaussians, for any object with such a panel.
Gaussians on a dark reflective panel learn the room's reflections as blotches and streaks. The panel is OBSERVED: it is the
dark region of the hinged part's Gaussians (plane fitted to them, outline = their minimum-area rectangle, colour = their
median); the thin rim around it keeps its Gaussians. The surface finish is a PRIOR (dark, no specular), marked.
Writes <out>/plate.json and the Gaussians without the panel.
Usage: lid_plate.py <gs_lid.ply> <gs_lid out.ply> <mesh.glb (its centre: which side the panel faces)> <out_dir> [--dark 0.25] [--band 4]"""
import argparse, os, json, numpy as np, cv2, trimesh
from plyfile import PlyData, PlyElement
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('gs_in', 'gs_out', 'ref', 'out')]
ap.add_argument('--dark', type=float, default=0.25); ap.add_argument('--back', type=float, default=1.5, help='mm of the panel\'s back face kept'); ap.add_argument('--all-inside', type=int, default=1); ap.add_argument('--front-all', type=float, default=50); ap.add_argument('--beyond', type=float, default=5); ap.add_argument('--band', type=float, default=12.0); ap.add_argument('--front', type=float, default=15.0); ap.add_argument('--wl', default='', help='hinge weights (.npy): the panel then spans the whole hinged part (to its hinge edge), not only the dark region'); ap.add_argument('--rim', type=float, default=1.0); ap.add_argument('--thickness-mm', type=float, default=0, help='panel thickness measured elsewhere (hinge_rebuild.py); 0 = from the Gaussians here'); ap.add_argument('--hinge', default='', help='hinge.json: the panel edge nearest the hinge is carried down to the hinge line'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
ref = trimesh.load(a.ref, force='mesh').vertices.mean(0)
v = PlyData.read(a.gs_in)['vertex'].data; P = np.c_[v['x'], v['y'], v['z']]; C0 = 0.28209479177387814
col = np.clip(0.5 + C0 * np.c_[v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], 0, 1); op = 1 / (1 + np.exp(-v['opacity']))
D = P[(col.mean(1) < a.dark) & (op > 0.5)]
for _ in range(4):                                                                    # robust plane through the dark panel
    c = np.median(D, 0); ev, evec = np.linalg.eigh(np.cov((D - c).T)); n = evec[:, 0]; d = (D - c) @ n; D = D[np.abs(d - np.median(d)) < 2.5 * max(np.std(d), 1e-4)]
c = D.mean(0); ev, evec = np.linalg.eigh(np.cov((D - c).T)); n = evec[:, 0]; e1, e2 = evec[:, 2], evec[:, 1]
if n @ (ref - c) < 0: n = -n                                                          # the panel faces the rest of the object
uv = np.c_[(D - c) @ e1, (D - c) @ e2].astype(np.float32); lo, hi = np.percentile(uv, 0.5, 0), np.percentile(uv, 99.5, 0)
uv = uv[(uv >= lo).all(1) & (uv <= hi).all(1)]; (rc, rs, ang) = cv2.minAreaRect(uv); rs = (rs[0] - 0.002, rs[1] - 0.002)   # 1 mm inside the rim
if a.wl:                                                                            # the whole inner face of the hinged part (the bezel below the dark area is the panel too)
    Vm = trimesh.load(a.ref, force='mesh', process=False).vertices[np.load(a.wl) >= 0.5]; ul = np.c_[(Vm - c) @ e1, (Vm - c) @ e2].astype(np.float32)
    lo2, hi2 = np.percentile(ul, 0.5, 0), np.percentile(ul, 99.5, 0); ul = ul[(ul >= lo2).all(1) & (ul <= hi2).all(1)]
    (rc, rs, ang) = cv2.minAreaRect(ul); rs = (rs[0] - 2 * a.rim / 1000, rs[1] - 2 * a.rim / 1000)
box = cv2.boxPoints((rc, rs, ang)); front = np.percentile((D - c) @ n, 90)
def local_thickness(Vm):                                                            # front-to-back extent in 2 cm cells of the panel, median over cells
    q = np.c_[(Vm - c) @ e1, (Vm - c) @ e2]; h = (Vm - c) @ n; key = np.floor(q / 0.02).astype(int); th = []
    for k_ in np.unique(key, axis=0):
        sel = (key == k_).all(1)
        if sel.sum() >= 10: th.append(np.percentile(h[sel], 95) - np.percentile(h[sel], 5))
    return float(np.median(th)) if th else 0.004
thick = a.thickness_mm / 1000 if a.thickness_mm > 0 else (local_thickness(Vm) if a.wl else 0.004)   # measured at the hinge (hinge_rebuild.py) when given                                      # (one global extent would include the panel's curvature and the hinge)
if a.hinge:                                                                         # bottom bezel down to the hinge line (no gap to the body)
    H_ = json.load(open(a.hinge)); hp = np.array(H_['hinge_point']); h2 = np.array([(hp - c) @ e1, (hp - c) @ e2], np.float32)
    mids = [(box[i] + box[(i + 1) % 4]) / 2 for i in range(4)]; i = int(np.argmin([np.linalg.norm(m - h2) for m in mids])); j = (i + 1) % 4
    inward = (np.array(rc) - mids[i]); inward /= np.linalg.norm(inward); shift = float((h2 - mids[i]) @ inward) + 0.001
    box[i] = box[i] + inward * shift; box[j] = box[j] + inward * shift
dg = (P - c) @ n - front; pu = np.c_[(P - c) @ e1, (P - c) @ e2].astype(np.float32)
ins = np.array([cv2.pointPolygonTest(box, (float(x), float(y)), False) >= 0 for x, y in pu]); cut = ins & (dg < a.front / 1000) & ((dg > -max(thick - a.back / 1000, 0.0005)) | ((dg > -a.band / 1000) & (col.mean(1) < a.dark)))   # in front and inside the panel's own thickness: all (reflections are learnt as things behind the glass; Gaussians show through meshes); the back face (last --back mm) and beyond: only the dark screen ones (the light back of the panel stays)   # also the room reflections the Gaussians put in front of the panel
colour = np.median(col[cut], 0)                                                   # the screen's colour: from the front and dark Gaussians
if a.all_inside: cut = ins & (dg < a.front_all / 1000) & (dg > -(thick + a.beyond / 1000))   # the back becomes a textured plate too (panel_back_ortho.py): nothing inside the footprint stays a Gaussian
PlyData([PlyElement.describe(v[~cut], 'vertex')]).write(a.gs_out)
json.dump(dict(polygon=[(c + n * (front + 0.0003) + e1 * x + e2 * y).tolist() for x, y in box], normal=n.tolist(), colour_srgb=colour.tolist(), thickness=thick, rim=a.rim / 1000,
               source=dict(measured='plane, outline (dark region of the Gaussians), colour (their median)', prior='dark panel without specular reflection')), open(f'{a.out}/plate.json', 'w'), indent=1)
print(f'[panel] {rs[0] * 1000:.0f} x {rs[1] * 1000:.0f} mm, colour {np.round(colour, 3)}, removed {cut.sum()} Gaussians -> {a.gs_out}', flush=True)
