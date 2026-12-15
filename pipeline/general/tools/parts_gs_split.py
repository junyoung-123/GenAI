"""Split an object's 3DGS into its movable parts (parts_lift.py labels on the fitted mesh): each Gaussian goes to the part of
its nearest mesh vertex. Writes <out>/gs_base.ply and <out>/gs_<part>.ply (then gs_to_usdz.py on each).
Usage: parts_gs_split.py <gs.ply> <mesh_fit.glb> <parts.npz> <out_dir>"""
import sys, os, numpy as np, trimesh
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
gs, mesh, pz, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
V = trimesh.load(mesh, force='mesh', process=False).vertices; Z = np.load(pz); part, names = Z['vertex_part'], list(Z['names'])
v = PlyData.read(gs)['vertex'].data; P = np.c_[v['x'], v['y'], v['z']]; dist, nn = cKDTree(V).query(P); lab = part[nn]; lab[(lab >= 0) & (dist > 0.005)] = -2   # stray Gaussians off a moving part would float with it: dropped
v = v.copy(); tree = cKDTree(V); S_ = np.c_[v['scale_0'], v['scale_1'], v['scale_2']].astype(float)   # a Gaussian straddling the cut between two parts
q = np.c_[v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']].astype(float); q /= np.linalg.norm(q, axis=1, keepdims=True); w_, x_, y_, z_ = q.T   # (a finger joint):
R = np.stack([np.c_[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ + w_ * z_), 2 * (x_ * z_ - w_ * y_)],            # it moves with one of them and shows as a shard or
              np.c_[2 * (x_ * y_ - w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ + w_ * x_)],            # a step on the other once the joint turns: each
              np.c_[2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)]], 1)       # end that crosses is pulled back to the cut; the other
short = 0                                                                          # end stays (halving both ends left holes on its own part)
for ax in range(3):
    d_ = R[:, ax, :] * (2 * np.exp(S_[:, ax]))[:, None]; big = (lab != -2) & (np.exp(S_[:, ax]) > 0.0005); t = np.ones((2, len(P)))
    for k, sg in enumerate((1, -1)):
        bad = big & (part[tree.query(P + sg * d_)[1]] != lab); lo, hi = np.zeros(bad.sum()), np.ones(bad.sum()); Pb, db, lb = P[bad], sg * d_[bad], lab[bad]
        for _ in range(6):                                                        # where along the axis the part changes (bisection)
            m = (lo + hi) / 2; ok = part[tree.query(Pb + m[:, None] * db)[1]] == lb; lo = np.where(ok, m, lo); hi = np.where(ok, hi, m)
        t[k, bad] = lo
    c = (t[0] < 1) | (t[1] < 1); f = np.maximum((t[0] + t[1]) / 2, 1e-3); P = P + ((t[0] - t[1]) / 2)[:, None] * d_; S_[c, ax] += np.log(f[c]); short += int(c.sum())
for ax in range(3): v[f'scale_{ax}'] = S_[:, ax].astype(v[f'scale_{ax}'].dtype)
v['x'], v['y'], v['z'] = (P[:, j].astype(v['x'].dtype) for j in range(3))
print(f'[split] {short} Gaussian axes across a part cut: the crossing end pulled back to the cut', flush=True)
import json; C0 = 0.28209479177387814; col = np.clip(0.5 + C0 * np.c_[v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], 0, 1); op = 1 / (1 + np.exp(-v['opacity'])); cols = {}
for i, n in [(-1, 'base')] + list(enumerate(names)):
    PlyData([PlyElement.describe(v[lab == i], 'vertex')]).write(f'{out}/gs_{n}.ply'); print(f'[split] {n}: {(lab == i).sum()} Gaussians', flush=True)
    k = (lab == i) & (op > 0.5); cols[n] = np.median(col[k], 0).tolist() if k.any() else [0.5, 0.5, 0.5]   # observed median colour of the part (for unseen surfaces)
json.dump(cols, open(f'{out}/colours.json', 'w'), indent=1)
