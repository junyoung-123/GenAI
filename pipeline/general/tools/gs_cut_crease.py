"""Gaussians along the crease of a hinge removed, for any object with a hinged panel. The crease (where the panel meets
the base) is hardly ever seen, so its Gaussians are learnt poorly and, cut in two by the base/panel split, render as a
wavy band; the textured base face and the panel plates (face_plate.py, lid_plate.py, panel_back_ortho.py) cover it.
A Gaussian is removed when its centre, or the end of its long axis, lies within --r-mm of the crease line (the two
panel faces' intersection, hinge.json hinge_point_planes / hinge_point, axis).
Usage: gs_cut_crease.py <hinge.json> <in.ply> <out.ply> [--r-mm 15] [--also IN OUT ...]"""
import argparse, json, numpy as np
from plyfile import PlyData, PlyElement
ap = argparse.ArgumentParser(); ap.add_argument('hinge'); ap.add_argument('gs_in'); ap.add_argument('gs_out'); ap.add_argument('--r-mm', type=float, default=15.0)
ap.add_argument('--also', nargs=2, action='append', default=[], metavar=('IN', 'OUT')); a = ap.parse_args()
H = json.load(open(a.hinge)); p0 = np.array(H.get('hinge_point_planes', H['hinge_point'])); h = np.array(H['hinge_axis']); h /= np.linalg.norm(h)
def dline(X): r = X - p0; return np.linalg.norm(r - np.outer(r @ h, h), axis=1)
for gi, go in [(a.gs_in, a.gs_out)] + a.also:
    v = PlyData.read(gi)['vertex'].data; P = np.c_[v['x'], v['y'], v['z']]; S = np.exp(np.c_[v['scale_0'], v['scale_1'], v['scale_2']])
    q = np.c_[v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']]; q /= np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T
    R = np.stack([np.c_[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], np.c_[2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], np.c_[2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]], 1)
    k = S.argmax(1); ax_ = R[np.arange(len(P)), k] * (2 * S[np.arange(len(P)), k])[:, None]
    d = np.minimum(dline(P), np.minimum(dline(P + ax_), dline(P - ax_))); keep = d > a.r_mm / 1000
    PlyData([PlyElement.describe(v[keep], 'vertex')]).write(go)
    print(f'[crease] {gi}: removed {(~keep).sum()} of {len(P)} Gaussians within {a.r_mm} mm of the hinge crease -> {go}', flush=True)
