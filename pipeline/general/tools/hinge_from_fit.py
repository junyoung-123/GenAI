"""MEASURED hinge of a two-part object from its fitted mesh: the two largest flat parts (one horizontal = base, one inclined =
door/lid), hinge axis = intersection of their planes, current opening angle, and the per-vertex part split.
Usage: hinge_from_fit.py <mesh_fit.glb> <out.json> -> also <out>.npy (per-vertex weight: 0 base .. 1 moving part)"""
import sys, json, numpy as np, trimesh
from collections import deque
mesh, out = sys.argv[1], sys.argv[2]; m = trimesh.load(mesh, force='mesh', process=False); V0, Fa = np.asarray(m.vertices), np.asarray(m.faces)
wm = trimesh.Trimesh(V0, Fa, process=False); fn, fa, fc = wm.face_normals, wm.area_faces, wm.triangles_center; up = np.array([0, 1., 0])
nb_ = [[] for _ in range(len(Fa))]
for x_, y_ in wm.face_adjacency: nb_[x_].append(y_); nb_[y_].append(x_)
lab = -np.ones(len(Fa), int); regs = []
for seed in np.argsort(-fa):
    if lab[seed] >= 0: continue
    rid = len(regs); lab[seed] = rid; q = deque([seed]); ns = fn[seed] * fa[seed]; mem = [seed]
    while q:
        f = q.popleft(); mean = ns / (np.linalg.norm(ns) + 1e-12)
        for g in nb_[f]:
            if lab[g] < 0 and fn[g] @ mean > np.cos(np.radians(12)): lab[g] = rid; q.append(g); mem.append(g); ns = ns + fn[g] * fa[g]
    regs.append(np.array(mem))
def plane(mem):
    w_ = fa[mem]; P = fc[mem]; c = (P * w_[:, None]).sum(0) / w_.sum(); _, _, vt = np.linalg.svd((P - c) * np.sqrt(w_)[:, None], full_matrices=False)
    n = vt[2] * np.sign(vt[2] @ (fn[mem] * w_[:, None]).sum(0)); return c, n, w_.sum()
cand = sorted([plane(r) for r in regs if fa[r].sum() > 0.08 * fa.sum()], key=lambda x: -x[2])
(base_c, nb, _), (lid_c, nl, _) = [c for c in cand if abs(c[1] @ up) > 0.9][0], [c for c in cand if abs(c[1] @ up) < 0.8][0]; nb = nb * np.sign(nb @ up)
h = np.cross(nb, nl); h /= np.linalg.norm(h); hp = np.linalg.solve(np.stack([nb, nl, h]), np.array([nb @ base_c, nl @ lid_c, h @ V0.mean(0)]))
dl = np.cross(h, nl); dl *= np.sign(dl @ (lid_c - hp)); db = np.cross(nb, h); db *= np.sign(db @ (base_c - hp))
rel = V0 - hp; wl = 1 / (1 + np.exp(-((rel @ dl) - (rel @ db)) / 0.002)); ang = float(np.degrees(np.arccos(np.clip(db @ dl, -1, 1))))
# axis orientation: positive rotation about h opens the lid (moves dl away from db)
if np.cross(db, dl) @ h < 0: h = -h
json.dump(dict(hinge_point=hp.tolist(), hinge_axis=h.tolist(), opening_deg=round(ang, 1), base_normal=nb.tolist(), lid_normal=nl.tolist(), source='measured (fitted mesh)'), open(out, 'w'), indent=1)
np.save(out.replace('.json', '.npy'), wl.astype(np.float32)); print(f'[hinge] opening {ang:.1f} deg, base {int((wl < 0.5).sum())} / lid {int((wl >= 0.5).sum())} vertices -> {out}')
