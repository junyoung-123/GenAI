"""Remove Gaussians that float off the object's surface (ragged edges, floaters): keep only those within --max-mm of the
fitted mesh surface. Any object; run on the final Gaussians before USDZ.
--needle 1: a long thin Gaussian can sit on the surface and still stick far out of it (spikes where the photos see little,
e.g. a hinge crease): the two ends of its long axis (+-2 sigma) are checked too, and the long axis is shortened until both
ends are within --needle-mm (2 mm) of the surface (the colour stays, the spike goes).
Usage: gs_trim_to_mesh.py <mesh_fit.glb> <in.ply> <out.ply> [--max-mm 2.5] [--needle 1] [--also IN OUT ...]"""
import argparse, numpy as np, trimesh
from plyfile import PlyData, PlyElement
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('gs_in'); ap.add_argument('gs_out'); ap.add_argument('--max-mm', type=float, default=2.5); ap.add_argument('--needle', type=int, default=0); ap.add_argument('--needle-mm', type=float, default=2.0, help='long thin Gaussians are shortened only where an end sticks out past this (twice the training anchor): shortening the many that reach just past 1 mm opens the surface and its dark under-layer shows as black fuzz')
ap.add_argument('--also', nargs=2, action='append', default=[], metavar=('IN', 'OUT')); a = ap.parse_args()
m = trimesh.load(a.mesh, force='mesh'); pq = trimesh.proximity.ProximityQuery(m)
for gi, go in [(a.gs_in, a.gs_out)] + a.also:
    v = PlyData.read(gi)['vertex'].data; P = np.c_[v['x'], v['y'], v['z']]; d = np.zeros(len(P))
    for s in range(0, len(P), 50000): d[s:s + 50000] = -pq.signed_distance(P[s:s + 50000])   # trimesh: positive inside; only OUTSIDE counts (the mesh may be thicker than the object)
    keep = d < a.max_mm / 1000; v = v[keep].copy(); P = P[keep]; d = d[keep]; ns = 0
    if a.needle:                                                                    # ends of the long axis
        S = np.exp(np.c_[v['scale_0'], v['scale_1'], v['scale_2']]); q = np.c_[v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']]; q /= np.linalg.norm(q, axis=1, keepdims=True)
        w, x, y, z = q.T; R = np.stack([np.c_[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], np.c_[2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], np.c_[2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]], 1)   # rows: local axes in world
        k = S.argmax(1); ax_ = R[np.arange(len(P)), k]; L = 2 * S[np.arange(len(P)), k]; nm_ = max(a.needle_mm, a.max_mm) / 1000; cand = np.nonzero(L > nm_)[0]
        de = np.full((len(cand), 2), -1.0)
        for sg_i, sg in enumerate((-1, 1)):
            E = P[cand] + sg * ax_[cand] * L[cand, None]
            for s_ in range(0, len(E), 50000): de[s_:s_ + 50000, sg_i] = -pq.signed_distance(E[s_:s_ + 50000])
        dmax = de.max(1); bad = dmax > nm_
        f = np.clip((nm_ - np.maximum(d[cand], 0)) / np.maximum(dmax - np.maximum(d[cand], 0), 1e-6), 0.05, 1.0)   # outside distance ~ linear along the axis
        idx = cand[bad]; col = ['scale_0', 'scale_1', 'scale_2']
        for j in range(3):
            m_ = k[idx] == j; v[col[j]][idx[m_]] = v[col[j]][idx[m_]] + np.log(f[bad][m_]); ns += int(m_.sum())
    PlyData([PlyElement.describe(v, 'vertex')]).write(go)
    print(f'[trim] {gi}: removed {(~keep).sum()} of {len(keep)} Gaussians farther than {a.max_mm} mm from the surface' + (f'; {ns} long thin ones sticking out shortened' if a.needle else '') + f' -> {go}', flush=True)
