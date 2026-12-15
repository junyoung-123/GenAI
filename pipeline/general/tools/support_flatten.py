"""Collision mesh with an observed support face, for any object that stood on a surface during capture.
The fitted mesh is aligned to the object masks, so its very bottom is often a few mm of rounded or slightly tilted surface
that touches the table at one small patch only; in simulation the object then rocks and tips over. The capture shows
the object resting on a horizontal surface (AR frame: y up from the phone's gravity), so its contact footprint lies on
one horizontal plane. The lowest vertices are snapped onto the plane at the height where the footprint reaches the
object's cross-section just above the bottom (at most --max-mm, so a truly round object stays round).
Only the collision mesh changes; the visual Gaussians keep the observed shape.
Usage: support_flatten.py <mesh_fit.glb> <out collision.ply> [--max-mm 4]"""
import argparse, json, numpy as np, trimesh
from scipy.spatial import ConvexHull
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--max-mm', type=float, default=4.0); a = ap.parse_args()
m = trimesh.load(a.mesh, force='mesh'); V = m.vertices.copy(); y0 = V[:, 1].min(); H = np.ptp(V[:, 1])
def area(h):                                                                    # footprint of the slab [y0, y0 + h] seen from above
    B = V[V[:, 1] < y0 + h][:, [0, 2]]
    return ConvexHull(B).volume if len(B) >= 4 else 0.0
ref = area(min(0.10 * H, 0.012)); hs = np.arange(0.0005, a.max_mm / 1000 + 1e-9, 0.0005)
h = next((x for x in hs if area(x) >= 0.8 * ref), hs[-1]); a0 = area(0.0005)
V[V[:, 1] < y0 + h, 1] = y0 + h
trimesh.Trimesh(V, m.faces, process=False).export(a.out)
rep = dict(flatten_mm=round(h * 1000, 1), footprint_before_cm2=round(a0 * 1e4, 2), footprint_after_cm2=round(area(h + 1e-4) * 1e4, 2), cross_section_cm2=round(ref * 1e4, 2))
print('[support]', rep, flush=True); json.dump(rep, open(a.out.rsplit('.', 1)[0] + '_support.json', 'w'))
