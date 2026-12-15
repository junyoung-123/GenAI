"""Movable parts on the fitted mesh from SAM3 part instances in many views (e.g. fingers of a hand), for any object.
1. every view: visible vertices (painter's z-buffer of the fitted mesh, corrected cameras) take the label of the SAM3
   instance they fall in (sam3_parts.py output per frame)
2. class per vertex = majority vote over the views that see it ('palm' / 'finger' / 'thumb' ...; unseen -> nearest seen)
3. instances: two touching parts of one class (fingers side by side) are split where the views keep putting the two
   sides of a mesh edge into DIFFERENT instances; the connected pieces left are the parts
4. --expect N (how many moving parts the object has; VLM prior from photos): if the pieces are not N, the whole moving
   surface is split into N at once: small patches, per view the 2D instance each falls in; two patches are one part if the
   views put them in the same instance. A view cut into more instances than N (phalanges seen apart) counts its
   "different" votes less. Spectral clustering of that affinity; each part keeps one connected piece.
5. --types 'thumb=1,finger=4' (VLM): parts are named by type: SAM3 class votes, and parts of one type look alike (size,
   extents), so a single odd part takes the single type
Writes <out>/parts.npz {vertex_part (int, -1 = base), names}, parts.json, and a coloured check render parts.jpg
Usage: parts_lift.py <mesh_fit.glb> <cameras_corrected.npz> <parts dir (NNNNNN_parts.npz)> <out_dir> --base palm [--expect N] [--types a=1,b=4] [--min-verts 300]"""
import argparse, os, glob, json, numpy as np, cv2, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('cams'); ap.add_argument('pdir'); ap.add_argument('out')
ap.add_argument('--base', required=True, help='prompt class that belongs to the fixed base (the VLM\'s answer, object_profile.py)'); ap.add_argument('--objmasks', default=''); ap.add_argument('--part-share', type=float, default=0.5, help='share of a vertex\'s votes a part class needs (0.5 = plain majority over the base)'); ap.add_argument('--max-frac', type=float, default=0.35); ap.add_argument('--min-verts', type=int, default=300); ap.add_argument('--split', type=float, default=0.35); ap.add_argument('--types', default='', help="part types and counts (VLM prior from photos), e.g. 'thumb=1,finger=4': parts named by type"); ap.add_argument('--expect', type=int, default=0, help='moving parts the object has (VLM prior from photos): the cut threshold is tightened until there are this many'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
m = trimesh.load(a.mesh, force='mesh', process=False); V, F = m.vertices, m.faces; nV = len(V)
C = np.load(a.cams); fidx = [int(f) for f in C['full_idx']]
files = sorted(glob.glob(f'{a.pdir}/*_parts.npz')); classes = ['base']; votes = {}; E = m.edges_unique; same = np.zeros(len(E)); diff = np.zeros(len(E)); INST = []
for fp in files:
    f = int(os.path.basename(fp)[:6]);
    if f not in fidx: continue
    Z = np.load(fp); M, L = Z['masks'], [str(x) for x in Z['labels']]
    om = f'{a.objmasks}/{f:06d}.png'; oa = (cv2.imread(om, 0) > 127).sum() if os.path.exists(om) else None
    if oa and len(M): keep_ = [k for k in range(len(M)) if M[k].sum() < a.max_frac * oa and L[k] != a.base]; M, L = M[keep_], [L[k] for k in keep_]   # one blob over the whole object is not a part
    if not len(M): continue
    H, W = M.shape[1:]; j = fidx.index(f); Vm, K = C['viewmat'][j], C['K'][j]; X = V @ Vm[:3, :3].T + Vm[:3, 3]
    uv = X[:, :2] / X[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]; sc = 0.25; buf = -np.ones((int(H * sc), int(W * sc)), np.int32)
    for t in np.argsort(-X[F, 2].mean(1)): cv2.fillConvexPoly(buf, np.round(uv[F[t]] * sc).astype(np.int32), int(t))   # far to near: nearest face wins
    vis = np.zeros(nV, bool); ft = np.unique(buf[buf >= 0]); vis[F[ft].ravel()] = True
    # a vertex is visible if one of its faces is the frontmost somewhere; then read its instance at full resolution
    iu = np.clip(np.round(uv[:, 0]).astype(int), 0, W - 1); iv = np.clip(np.round(uv[:, 1]).astype(int), 0, H - 1); inst = -np.ones(nV, int)
    for k in np.argsort([m_.sum() for m_ in M])[::-1]: hit = vis & M[k][iv, iu]; inst[hit] = k   # smaller instances drawn last (win)
    for k, lab in enumerate(L):
        if lab not in classes: classes.append(lab)
    cl = np.array([classes.index(L[k]) if k >= 0 else 0 for k in inst])          # visible but in no part instance: base
    for v_ in np.nonzero(vis)[0]: votes.setdefault(v_, np.zeros(16))[cl[v_]] += 1
    both = (inst[E[:, 0]] >= 0) & (inst[E[:, 1]] >= 0) & (cl[E[:, 0]] == cl[E[:, 1]])
    same[both & (inst[E[:, 0]] == inst[E[:, 1]])] += 1; diff[both & (inst[E[:, 0]] != inst[E[:, 1]])] += 1
    INST.append(inst.copy()); print(f'[lift] frame {f}: {vis.sum()} visible vertices, {len(M)} instances', flush=True)
lab = -np.ones(nV, int); seen = np.array(sorted(votes))
def vote(vv):                                                                      # a thin part (a tripod leg) a few mm off in the fit falls outside its masks in
    pv = vv[1:]; k = int(np.argmax(pv))                                            # many views, so the base wins plain majority: a part class with --part-share of
    return k + 1 if pv[k] >= a.part_share * vv.sum() else 0                        # the votes takes the vertex
lab[seen] = [vote(votes[v_]) for v_ in seen]
from scipy.spatial import cKDTree
un = lab < 0; lab[un] = lab[seen][cKDTree(V[seen]).query(V[un])[1]]
base = 0
def components(th):                                                                # cut the mesh edges the views keep putting into different instances
    keep = (lab[E[:, 0]] == lab[E[:, 1]]) & (diff <= th * np.maximum(same + diff, 1))
    G = coo_matrix((np.ones(keep.sum()), (E[keep, 0], E[keep, 1])), shape=(nV, nV)); nc, comp = connected_components(G, directed=False)
    part = -np.ones(nV, int); names = []
    for c in np.unique(comp):
        idx = np.nonzero(comp == c)[0]
        if lab[idx[0]] == base or len(idx) < a.min_verts: continue
        names.append(f'{classes[lab[idx[0]]]}_{sum(n.startswith(classes[lab[idx[0]]]) for n in names)}'); part[idx] = len(names) - 1
    return part, names
th = a.split; part, names = components(th)
small = (part < 0) & (lab != base)                                                 # small leftover pieces of a part class: nearest part
if small.any() and (part >= 0).any(): ok = np.nonzero(part >= 0)[0]; part[small] = part[ok][cKDTree(V[ok]).query(V[small])[1]]
# a part much larger than the typical one is two touching parts the mesh joins (fingers pressed together): split it by
# how the views group its vertices (spectral clustering of instance co-membership)
IN = np.array(INST).T; out_names = list(names)
def split(i, k, why):                                                               # touching parts joined on the mesh: follow the views that DO show them apart
    idx = np.nonzero(part == i)[0]; Ii = IN[idx]; nvw = Ii.shape[1]
    inst_sets = []                                                                  # per view: the part's vertices in each 2D instance (big enough to matter)
    for v in range(nvw):
        u_, c_ = np.unique(Ii[:, v][Ii[:, v] >= 0], return_counts=True); inst_sets.append([np.nonzero(Ii[:, v] == q)[0] for q, c in zip(u_, c_) if c >= 30])
    order = sorted(range(nvw), key=lambda v: (-min(len(inst_sets[v]), k), -sum(len(x) for x in inst_sets[v])))   # views showing the most separate parts first
    votes = np.zeros((len(idx), k)); nl = 0
    for v in order:
        cur = votes.argmax(1); has = votes.sum(1) > 0; claims = []
        for S in inst_sets[v]:
            if has[S].mean() < 0.3:                                                 # mostly unlabelled: a part no earlier view separated
                if nl < k: claims.append((1.0, nl, S)); nl += 1
                continue
            sh = np.bincount(cur[S][has[S]], minlength=k) / max(has[S].sum(), 1); j = int(sh.argmax())
            if sh[j] >= 0.7: claims.append((float(sh[j]), j, S))                     # one 2D instance over two labels = parts merged in this view: not used
        used = set()
        for sc, j, S in sorted(claims, key=lambda t: -t[0]):
            if j in used: continue
            used.add(j); votes[S, j] += 1
    lab_ = votes.argmax(1); has = votes.sum(1) > 0
    if (~has).any() and has.any(): lab_[~has] = lab_[has][cKDTree(V[idx[has]]).query(V[idx[~has]])[1]]   # never in a usable instance: nearest labelled vertex
    cls = out_names[i].rsplit('_', 1)[0]; got = [q for q in range(nl) if (lab_ == q).sum() >= a.min_verts]   # labels that really hold a part
    if len(got) < 2: print(f'[lift] {out_names[i]}: the views do not separate it further', flush=True); return 0
    for q in got[1:]: part[idx[lab_ == q]] = len(out_names); out_names.append(f'{cls}_{len(out_names)}')
    print(f'[lift] {out_names[i]} ({len(idx)} vertices) split into {len(got)} by multi-view instance matching: {[int((lab_ == q).sum()) for q in got]} ({why})', flush=True); return len(got) - 1
sizes = np.bincount(part[part >= 0]); med = np.median(sizes)
def coassign(K):                                                                    # all moving vertices into K parts at once, by how the views group them
    from sklearn.cluster import KMeans, SpectralClustering
    mov = np.nonzero(lab != base)[0]; NP = min(400, max(K * 20, len(mov) // 25))
    if len(mov) < 2 * NP:                                                         # the views mark too little of the mesh as moving (thin parts the shape misses)
        raise SystemExit(f'[lift] only {len(mov)} vertices of the fitted mesh fall in the moving-part masks ({K} parts expected): not enough to split them')
    pl = KMeans(NP, n_init=1, random_state=0).fit(V[mov]).labels_                 # small surface patches
    S = np.zeros((NP, NP)); D = np.zeros((NP, NP))
    for v in range(IN.shape[1]):                                                    # per view: the 2D instance holding most of each visible patch
        iv = IN[mov, v]; pi = -np.ones(NP, int)
        for q in range(NP):
            x = iv[pl == q]; x = x[x >= 0]
            if len(x) >= 5:
                u_, c_ = np.unique(x, return_counts=True)
                if c_.max() >= 0.6 * len(x): pi[q] = u_[c_.argmax()]
        o = np.nonzero(pi >= 0)[0]; n_i = len(np.unique(pi[o]))
        if not n_i: continue
        same = pi[o][:, None] == pi[o][None]; S[np.ix_(o, o)] += same
        D[np.ix_(o, o)] += min(1.0, K / n_i) * ~same                                # a view cutting more pieces than the object has parts (phalanges as separate
                                                                                    # instances): its "different" votes count less, its "same" votes fully
    A = (S + 0.5) / (S + D + 1.0); A[(S + D) == 0] = 0; np.fill_diagonal(A, 1)
    pk = SpectralClustering(K, affinity='precomputed', random_state=0).fit(A ** 2).labels_
    seen = (S + D).sum(1) > 0; Pc = np.array([V[mov[pl == q]].mean(0) for q in range(NP)])
    if (~seen).any() and seen.any(): pk[~seen] = pk[seen][cKDTree(Pc[seen]).query(Pc[~seen])[1]]   # patches no view labelled: nearest labelled patch
    out = -np.ones(nV, int); out[mov] = pk[pl]
    E2 = E[(out[E[:, 0]] >= 0) & (out[E[:, 0]] == out[E[:, 1]])]                       # each part keeps its largest connected piece; stray pieces join the part they touch most
    G = coo_matrix((np.ones(len(E2)), (E2[:, 0], E2[:, 1])), shape=(nV, nV)); _, comp = connected_components(G, directed=False)
    for k in range(K):
        cs, cn = np.unique(comp[out == k], return_counts=True)
        for c in cs[cn < cn.max()]:
            idx = np.nonzero((comp == c) & (out == k))[0]; e = E[np.isin(E[:, 0], idx) ^ np.isin(E[:, 1], idx)]; nb_ = out[e.ravel()]; nb_ = nb_[(nb_ >= 0) & (nb_ != k)]
            if len(nb_): out[idx] = np.bincount(nb_).argmax()
    return out
out_names = list(names)
if a.expect and len(names) != a.expect:
    part = coassign(a.expect); out_names = [f'{classes[np.bincount(lab[part == k]).argmax()]}_{k}' for k in range(a.expect)]
    print(f'[lift] {len(names)} connected parts, {a.expect} expected: all moving surface split by multi-view instance co-membership: {np.bincount(part[part >= 0]).tolist()}', flush=True)
if not a.expect:
    for i, sz in enumerate(sizes):
        if int(round(sz / med)) >= 2: split(i, int(round(sz / med)), f'typical part {med:.0f} vertices')
TY = [(t.split('=')[0].strip(), int(t.split('=')[1])) for t in a.types.split(',') if '=' in t]
if TY and sum(c for _, c in TY) == len(out_names):                                  # part types (VLM: 'thumb=1,finger=4'): SAM3 class votes + parts of one type look alike
    import itertools
    K = len(out_names); desc = []
    for k in range(K):
        X = V[part == k]; ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((X - X.mean(0)).T)), 1e-12))[::-1]
        desc.append(np.r_[np.log(len(X)), np.log(ev)])                                # size and shape (extents along its own axes)
    desc = np.array(desc); desc = (desc - desc.mean(0)) / (desc.std(0) + 1e-9)
    vote = np.array([[np.mean(lab[part == k] == (classes.index(t) if t in classes else -9)) for t, _ in TY] for k in range(K)])
    best = None
    def assign(i, left, cur):
        global best
        if i == K:
            sc = sum(vote[k, cur[k]] for k in range(K)) - sum(((desc[[k for k in range(K) if cur[k] == j]] - desc[[k for k in range(K) if cur[k] == j]].mean(0)) ** 2).sum(1).mean() for j in range(len(TY)) if sum(c == j for c in cur) > 1) / 4
            if best is None or sc > best[0]: best = (sc, list(cur))
            return
        for j in range(len(TY)):
            if left[j]: left[j] -= 1; assign(i + 1, left, cur + [j]); left[j] += 1
    assign(0, [c for _, c in TY], [])
    cnt_ = {}; out_names = []
    for k in range(K): t = TY[best[1][k]][0]; out_names.append(f'{t}_{cnt_.get(t, 0)}'); cnt_[t] = cnt_.get(t, 0) + 1
    print(f'[lift] part types (VLM counts {a.types}; SAM3 votes + parts of one type alike): {out_names}', flush=True)
names = out_names
nb = m.vertex_neighbors                                                             # smooth ragged borders: majority of the 1-ring, a few passes
for _ in range(8):
    new = part.copy()
    for v_ in range(nV):
        r = np.r_[part[v_], part[nb[v_]]]; u_, c_ = np.unique(r, return_counts=True); new[v_] = u_[np.argmax(c_)]
    part = new
keep_ = [i for i in range(len(names)) if (part == i).sum() >= a.min_verts // 2]     # parts emptied by the border smoothing are dropped (renumbered)
remap = -np.ones(len(names) + 1, int); remap[keep_] = np.arange(len(keep_)); part = np.where(part >= 0, remap[np.maximum(part, 0)], -1); names = [names[i] for i in keep_]
np.savez(f'{a.out}/parts.npz', vertex_part=part, names=np.array(names)); json.dump(dict(classes=classes, parts={n: int((part == i).sum()) for i, n in enumerate(names)}), open(f'{a.out}/parts.json', 'w'), indent=1)
cols = np.array([[200, 200, 200]] + [[int(x) for x in np.random.default_rng(i).integers(40, 255, 3)] for i in range(len(names))])
mc = trimesh.Trimesh(V, F, vertex_colors=np.c_[cols[part + 1], np.full(nV, 255)], process=False); mc.export(f'{a.out}/parts_colored.ply')
print(f'[lift] classes {classes}; parts', {n: int((part == i).sum()) for i, n in enumerate(names)}, flush=True)
