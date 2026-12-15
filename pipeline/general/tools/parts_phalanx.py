"""Split jointed parts into their segments with PartField features (e.g. a curled finger into its phalanges), and derive
the joints MEASURED from the captured pose, for any chain-like part:
  segments : PartField per-face features of the part, agglomerative clustering with face connectivity; the number of
             segments from the part's length along its surface (--seg-mm per segment, at most 3)
  order    : by surface distance from the part's joint (joints.json of build_parts_articulated.py)
  joints   : pivot = centre of the contact between consecutive segments; axis = the part's bend axis;
             opening = the measured angle that makes the segment line up with the previous one (a straight finger);
             the root joint lines its first segment up with the object's long axis (base -> part roots), except for the
             odd one out (a thumb), which opens by --odd-deg (prior, marked)
Writes <out>/parts.npz (vertex_part, names) and <out>/joints_hint.json.
Usage: parts_phalanx.py <mesh_fit.glb> <parts.npz> <face_feats.npy> <joints.json> <out_dir> [--seg-mm 22] [--odd-deg 40]"""
import argparse, os, json, numpy as np, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.cluster import AgglomerativeClustering
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('mesh', 'parts', 'feats', 'joints', 'out')]; ap.add_argument('--seg-mm', type=float, default=22); ap.add_argument('--odd-deg', type=float, default=40); ap.add_argument('--bend-max', type=float, default=150, help='a cut bent further than this is two pieces lying side by side (a strip of the body taken into the part), not a joint'); ap.add_argument('--bend-min', type=float, default=20); ap.add_argument('--seg-min-mm', type=float, default=8); ap.add_argument('--max-open', type=float, default=120, help='measured opening above this (deg) is not trusted')
ap.add_argument('--stray-mm', type=float, default=5, help='a disconnected piece of a part this close to its main piece stays with it'); ap.add_argument('--pivot-mm', type=float, default=5, help='a joint pivot farther than this from its part is measured again on the contact'); ap.add_argument('--counts', default='', help="segments per part type (VLM prior from the photos), e.g. 'finger=2,thumb=3' or 'finger=2|5' (disagreeing answers: the observed bends pick); types not listed: from the observed bends"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
m = trimesh.load(a.mesh, force='mesh', process=False); V, F = m.vertices, m.faces; E = m.edges_unique
Z = np.load(a.parts); part, names = Z['vertex_part'], [str(x) for x in Z['names']]; FF = np.load(a.feats); J = {j['name']: j for j in json.load(open(a.joints))}
def main_piece(part):                                                               # a part keeps its largest connected piece before it is split: a stray patch
    from scipy.sparse.csgraph import connected_components                         # (a bit of the base lifted with the part) would become a link of its own,
    part = part.copy(); n_ = 0                                                     # away from the rest, and the chain would turn about it
    for k in range(part.max() + 1):
        e = E[(part[E[:, 0]] == k) & (part[E[:, 1]] == k)]; idx = np.nonzero(part == k)[0]
        if len(idx) == 0: continue
        _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(part), len(part))), directed=False)
        big_ = lab[idx] == np.bincount(lab[idx]).argmax(); stray = idx[~big_]
        if len(stray):
            from scipy.spatial import cKDTree as _KD0; tr_ = _KD0(V[idx[big_]])
            for c_ in np.unique(lab[stray]):                                         # a fragment within --stray-mm of its part's main piece is part of it
                pc_ = idx[lab[idx] == c_]                                            # (a split-off bit of a fingertip would stay behind as a ghost); farther: base
                if tr_.query(V[pc_])[0].min() > a.stray_mm / 1000: part[pc_] = -1; n_ += len(pc_)
    return part, n_
part, n_stray = main_piece(part); print(f'[phalanx] {n_stray} vertices of stray pieces of the parts given to the base before splitting', flush=True)
from scipy.sparse.csgraph import dijkstra as _dij
def geo_ends(k):                                                                   # a part's two ends along its own surface
    vk_ = np.nonzero(part == k)[0]; loc_ = -np.ones(len(V), int); loc_[vk_] = np.arange(len(vk_)); e_ = E[(part[E[:, 0]] == k) & (part[E[:, 1]] == k)]
    G_ = coo_matrix((np.linalg.norm(V[e_[:, 0]] - V[e_[:, 1]], axis=1), (loc_[e_[:, 0]], loc_[e_[:, 1]])), shape=(len(vk_), len(vk_)))
    d0_ = _dij(G_, False, int(np.argmin(np.linalg.norm(V[vk_] - V[vk_].mean(0), axis=1)))); e1_ = int(np.argmax(np.where(np.isfinite(d0_), d0_, -1)))
    d1_ = _dij(G_, False, e1_); e2_ = int(np.argmax(np.where(np.isfinite(d1_), d1_, -1)))
    end_piv = lambda q: V[vk_][np.linalg.norm(V[vk_] - q, axis=1) < 0.008].mean(0)    # the joint inside the part, at that end
    return end_piv(V[vk_[e1_]]), end_piv(V[vk_[e2_]])
for k, n in enumerate(names):                                                      # the joint must sit at the end of the part that meets its parent: a pivot
    vk_ = np.nonzero(part == k)[0]; pv_ = np.array(J[n]['pivot'])                 # off the part (found on a stray piece) is measured again: of the part's two
    if len(vk_) == 0 or np.linalg.norm(V[vk_] - pv_, axis=1).min() <= a.pivot_mm / 1000: continue   # ends along its surface, the one nearer the parent
    loc_ = -np.ones(len(V), int); loc_[vk_] = np.arange(len(vk_)); e_ = E[(part[E[:, 0]] == k) & (part[E[:, 1]] == k)]   # (a thumb lying along the palm touches it
    G_ = coo_matrix((np.linalg.norm(V[e_[:, 0]] - V[e_[:, 1]], axis=1), (loc_[e_[:, 0]], loc_[e_[:, 1]])), shape=(len(vk_), len(vk_)))   # over its whole length:
    d0_ = _dij(G_, False, int(np.argmin(np.linalg.norm(V[vk_] - V[vk_].mean(0), axis=1)))); e1_ = int(np.argmax(np.where(np.isfinite(d0_), d0_, -1)))   # the contact's
    d1_ = _dij(G_, False, e1_); e2_ = int(np.argmax(np.where(np.isfinite(d1_), d1_, -1)))                   # centre would be mid-thumb, not its root)
    pc_ = V[part < 0].mean(0) if J[n]['parent'] == 'base' else V[part == names.index(J[n]['parent'])].mean(0)
    jend = min((V[vk_[e1_]], V[vk_[e2_]]), key=lambda q: np.linalg.norm(q - pc_)); newp = V[vk_][np.linalg.norm(V[vk_] - jend, axis=1) < 0.008].mean(0)
    print(f'[phalanx] {n}: pivot {np.linalg.norm(V[vk_] - pv_, axis=1).min() * 1000:.0f} mm off the part -> its end nearer {J[n]["parent"]}', flush=True)
    J[n]['pivot'] = newp.tolist()
import re as _re1                                                                  # parts of one type on the base (fingers) have their joints in a row (the
_tg = {}                                                                           # knuckles): a part whose pivot sits at its other end (the tip of a curled
for n in names:                                                                    # finger tucked into the palm) would open the wrong way round; its pivot
    if J[n]['parent'] == 'base': _tg.setdefault(_re1.sub(r'_\d+$', '', n), []).append(n)   # moves to the end that lies with the others' joints
for t_, ns_ in _tg.items():
    if len(ns_) < 3: continue
    EN = {n: geo_ends(names.index(n)) for n in ns_}
    for _ in range(2):
        for n in ns_:
            oth = np.median([np.array(J[q]['pivot']) for q in ns_ if q != n], 0); e_ = min(EN[n], key=lambda q: np.linalg.norm(q - oth))
            if np.linalg.norm(e_ - np.array(J[n]['pivot'])) > 0.01:
                print(f"[phalanx] {n}: pivot {np.linalg.norm(np.array(J[n]['pivot']) - oth) * 1000:.0f} mm from the other {t_} joints -> its end in their row ({np.linalg.norm(e_ - oth) * 1000:.0f} mm)", flush=True)
                J[n]['pivot'] = e_.tolist()
flab = np.array([np.bincount(part[f] + 1).argmax() - 1 for f in F]); fadj = m.face_adjacency
base_low = V[part < 0][np.argsort(V[part < 0] @ np.array([0, 1., 0]))[:max(10, (part < 0).sum() // 10)]].mean(0)   # the bottom of the base (gravity: AR y up)
roots = [n for n in names if J[n]['parent'] == 'base']; up_ = np.mean([np.array(J[r]['pivot']) for r in roots], 0) - base_low; up_ /= np.linalg.norm(up_)
pv = {r: np.array(J[r]['pivot']) for r in roots}; odd = max(roots, key=lambda r: np.mean([np.linalg.norm(pv[r] - pv[q]) for q in roots if q != r])) if len(roots) > 2 else None
import re as _re0; _ty = {r: _re0.sub(r'_\d+$', '', r) for r in roots}                # the odd one out by its type when the types tell (one thumb among
_one = [r for r in roots if sum(t == _ty[r] for t in _ty.values()) == 1]           # several fingers); the farthest root only when they do not
if len(roots) > 2 and len(_one) == 1: odd = _one[0]
def chain_root(n):
    while J[n]['parent'] != 'base': n = J[n]['parent']
    return n
def sangle(d0, d1, ax):                                                             # signed angle rotating d1 onto d0 about ax
    d0 = d0 - ax * (d0 @ ax); d1 = d1 - ax * (d1 @ ax); return float(np.degrees(np.arctan2(ax @ np.cross(d1, d0), d1 @ d0)))
def part_geo(k, piv):
    fk = np.nonzero(flab == k)[0]; vk = np.unique(F[fk]); loc = -np.ones(len(V), int); loc[vk] = np.arange(len(vk)); e = E[(part[E[:, 0]] == k) & (part[E[:, 1]] == k)]
    G = coo_matrix((np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), (loc[e[:, 0]], loc[e[:, 1]])), shape=(len(vk), len(vk)))
    geo = dijkstra(G, False, int(np.argmin(np.linalg.norm(V[vk] - piv, axis=1)))); geo[~np.isfinite(geo)] = np.nan; return fk, vk, loc, geo
NSEG = {}
cnt = {kv.split('=')[0].strip(): sorted({int(x) for x in kv.split('=')[1].split('|')}) for kv in a.counts.split(',') if '=' in kv}   # 'finger=2|5': candidates (VLM answers that disagree)
NCAND = {}
for r in roots:                                                                     # a chain's segments shared out over its parts by their lengths
    tot = cnt.get(r.rsplit('_', 1)[0], [0])
    ch = [n for n in names if chain_root(n) == r]
    if len(tot) > 1 and len(ch) == 1: NCAND[r] = tot                               # one part, several VLM answers: the observed bends pick (below)
    tot = tot[0]
    if not tot: continue
    L = np.array([np.nanpercentile(part_geo(names.index(n), np.array(J[n]['pivot']))[3], 98) for n in ch])
    sh = np.maximum(1, np.floor(tot * L / L.sum()).astype(int))
    while sh.sum() < tot: sh[np.argmax(tot * L / L.sum() - sh)] += 1
    while sh.sum() > tot: sh[np.argmax(sh)] -= 1
    for n, c in zip(ch, sh): NSEG[n] = max(int(c), 1)
def run(FORCE):                                                                    # FORCE: part -> link count (from its siblings, below)
    global new_part, new_names, hints, lastdir, last_seg
    new_part = -np.ones(len(V), int); new_names = []; hints = []; lastdir = {}; last_seg = {}
    depth = lambda n: 0 if J[n]['parent'] == 'base' else 1 + depth(J[n]['parent'])
    for k, n in sorted(enumerate(names), key=lambda kn: depth(kn[1])):                # parents first
        fk = np.nonzero(flab == k)[0]; vk = np.unique(F[fk]); piv = np.array(J[n]['pivot']); ax = np.array(J[n]['axis']); ax /= np.linalg.norm(ax)
        loc = -np.ones(len(V), int); loc[vk] = np.arange(len(vk)); e = E[(part[E[:, 0]] == k) & (part[E[:, 1]] == k)]
        G = coo_matrix((np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), (loc[e[:, 0]], loc[e[:, 1]])), shape=(len(vk), len(vk)))
        geo = dijkstra(G, False, int(np.argmin(np.linalg.norm(V[vk] - piv, axis=1)))); geo[~np.isfinite(geo)] = np.nan
        length = np.nanpercentile(geo, 98)
        fl = -np.ones(len(F), int); fl[fk] = np.arange(len(fk)); fa = fadj[(flab[fadj[:, 0]] == k) & (flab[fadj[:, 1]] == k)]
        C = coo_matrix((np.ones(len(fa)), (fl[fa[:, 0]], fl[fa[:, 1]])), shape=(len(fk), len(fk)))
        X = np.c_[FF[fk], 3.0 * (np.nan_to_num(geo[loc[F[fk]]].mean(1)) / max(length, 1e-6))[:, None]]   # features + position along the part keep segments in order
        def contact(s0, s1):                                                           # centre of the contact between two segments (closest points if they share no edge)
            b = E[(np.isin(E[:, 0], s0) & np.isin(E[:, 1], s1)) | (np.isin(E[:, 0], s1) & np.isin(E[:, 1], s0))]
            if len(b): return V[np.unique(b)].mean(0)
            from scipy.spatial import cKDTree; d_, j_ = cKDTree(V[s1]).query(V[s0]); c_ = np.argsort(d_)[:max(5, len(d_) // 50)]; return (V[s0][c_].mean(0) + V[s1][j_[c_]].mean(0)) / 2
        def segment(ns):                                                               # PartField features + face connectivity inside the part -> ns ordered segments
            lab = AgglomerativeClustering(ns, connectivity=C + C.T, linkage='ward').fit_predict(X) if ns > 1 else np.zeros(len(fk), int)
            vlab = np.zeros(len(vk), int)
            for c in range(ns): vlab[np.unique(loc[F[fk[lab == c]]])] = c               # vertices take their faces' segment
            order = np.argsort([np.nanmedian(geo[vlab == c]) for c in range(ns)])       # proximal -> distal
            segs = [vk[vlab == c] for c in order]; pivots = [piv] + [contact(segs[i], segs[i + 1]) for i in range(ns - 1)]
            tip = V[vk[np.nanargmax(geo)]]; ends = pivots[1:] + [tip]; return segs, pivots, [ends[i] - pivots[i] for i in range(ns)]
        bend = lambda d0, d1: float(np.degrees(np.arccos(np.clip(d0 @ d1 / max(np.linalg.norm(d0) * np.linalg.norm(d1), 1e-9), -1, 1))))
        joint_ok = lambda bs: min(bs) >= a.bend_min and max(bs) <= a.bend_max
        def strip_off():                                                               # two pieces side by side (bend ~180 deg): the one at the pivot is a strip of the body
            r2 = segment(2); b2 = bend(r2[2][0], r2[2][1])                             # (a thumb's mask taking in the palm beside it); it stays with the body and the
            if b2 <= a.bend_max: return None                                           # other is the part, one link, its joint at its own end nearest the pivot
            s1 = r2[0][1]; pv = V[s1][np.argsort(np.linalg.norm(V[s1] - piv, axis=1))[:30]].mean(0); tip = V[s1][np.argmax(np.linalg.norm(V[s1] - pv, axis=1))]
            return [s1], [pv], [tip - pv], b2
        if n in NCAND:                                                                  # VLM candidates: the most links whose cuts all sit at real bends of the captured pose
            ok_ = []
            for c in NCAND[n]:
                r_ = segment(c); bs = [bend(r_[2][i], r_[2][i + 1]) for i in range(c - 1)]
                if c == 1 or (joint_ok(bs) and min(np.linalg.norm(d) for d in r_[2]) >= a.seg_min_mm / 1000): ok_.append((c, r_, bs))
            c, r_, bs = ok_[-1] if ok_ else (NCAND[n][0], segment(NCAND[n][0]), [])
            ns, (segs, pivots, dirs) = c, r_; how = f'prior (VLM candidates {NCAND[n]}; observed bends {[round(b) for b in bs]} deg pick {c})'
        elif n in NSEG:                                                                 # the VLM's count is the most links: a cut where the captured pose does not
            ns, (segs, pivots, dirs), how = 1, segment(1), 'prior (VLM, photos): one link, no bend seen'   # bend is no joint (the VLM may count a human hand's)
            if n in FORCE: ns, (segs, pivots, dirs), how = FORCE[n], segment(FORCE[n]), f'prior (VLM, photos: {NSEG[n]}); its siblings of the same type have {FORCE[n]} links -> {FORCE[n]}'
            for c in (range(NSEG[n], 1, -1) if n not in FORCE else []):
                r_ = segment(c); bs = [bend(r_[2][i], r_[2][i + 1]) for i in range(c - 1)]
                if joint_ok(bs): ns, (segs, pivots, dirs), how = c, r_, f'prior (VLM, photos: {NSEG[n]}), cuts at observed bends {[round(b) for b in bs]} deg -> {c}'; break
        else:                                                                          # observed: the most segments such that every cut sits at a real bend
            ns, (segs, pivots, dirs), how = 1, segment(1), 'observed (no bend)'
            for c in (4, 3, 2):
                r_ = segment(c); bs = [bend(r_[2][i], r_[2][i + 1]) for i in range(c - 1)]
                if joint_ok(bs) and min(np.linalg.norm(d) for d in r_[2]) >= a.seg_min_mm / 1000: ns, (segs, pivots, dirs), how = c, r_, f'observed (bends {[round(b) for b in bs]} deg)'; break
        if ns == 1 and len(fk) > 50:
            st_ = strip_off()
            if st_: segs, pivots, dirs, b2 = st_; how += f'; a piece beside it (bend {b2:.0f} deg: side by side, not a joint) stays with the body'
        seg_names = [f'{n}_s{i}' for i in range(ns)]
        for i, s_ in enumerate(segs): new_part[s_] = len(new_names) + i
        for i in range(ns):
            if i == 0:
                if J[n]['parent'] != 'base': ang = sangle(lastdir[J[n]['parent']], dirs[0], ax)   # chained part: straighten against its parent's last segment
                elif n == odd: ang = a.odd_deg                                         # the odd root (a thumb): prior opening
                else: ang = sangle(up_, dirs[0], ax)                                    # finger root: line up with the hand's long axis
                par = J[n]['parent'] if J[n]['parent'] == 'base' else f"{J[n]['parent']}_s{last_seg[J[n]['parent']]}"
            else: ang = sangle(dirs[i - 1], dirs[i], ax); par = seg_names[i - 1]           # straighten against the previous segment
            hints.append(dict(name=seg_names[i], parent=par, pivot=pivots[i].tolist(), axis=ax.tolist(), open_deg=ang, chain_root=chain_root(n),
                              source='measured (captured pose -> straight)' if not (i == 0 and n == odd) else f'prior ({a.odd_deg} deg opening of the odd part)'))
        mine = hints[-ns:]; okv = [h['open_deg'] for h in mine if 0 < abs(h['open_deg']) <= a.max_open]   # a link bent back past --max-open: segmentation/axis error, not the pose
        for h in mine:
            if not 0 < abs(h['open_deg']) <= a.max_open:
                rep_ = float(np.median(okv)) if okv else a.odd_deg
                h['source'] = f"prior (measured {h['open_deg']:.0f} deg not credible: median of the part's measured links)" if okv else f"prior (measured {h['open_deg']:.0f} deg not credible: {a.odd_deg} deg)"; h['open_deg'] = rep_
        lastdir[n] = dirs[-1]; new_names += seg_names; last_seg[n] = ns - 1
        print(f"[phalanx] {n}: {ns} segments ({how}), opening {[round(h['open_deg'], 1) for h in hints[-ns:]]} deg", flush=True)
run({})
# parts of one type are alike: a part cut into fewer links than most of its siblings of the same type (a straight middle joint
# in the captured pose shows no bend) takes their count, up to the VLM's
from collections import Counter
tp_ = lambda n: n.rsplit('_', 1)[0]; nl_ = {n: sum(1 for x in new_names if x.startswith(n + '_s')) for n in NSEG if chain_root(n) == n and sum(chain_root(m) == n for m in names) == 1}
FORCE = {}
for t in {tp_(n) for n in nl_}:
    sib = [n for n in nl_ if tp_(n) == t]
    if len(sib) < 3: continue
    c_, k_ = Counter(nl_[n] for n in sib).most_common(1)[0]
    if k_ * 2 <= len(sib): continue
    FORCE.update({n: c_ for n in sib if nl_[n] < c_ <= NSEG[n]})
if FORCE: print(f'[phalanx] links as the siblings of the same type: {FORCE}', flush=True); run(FORCE)
def one_piece(part, E):                                                             # every segment keeps its largest connected piece; stray pieces go to the segment
    from scipy.sparse.csgraph import connected_components                         # (or the base) they touch most: a stray patch would make a hull across the hand
    moved = 0
    for _ in range(3):
        for k in [-1] + list(range(part.max() + 1)):                              # the base too: a patch of base inside a part (left behind when the part moves)
            e = E[(part[E[:, 0]] == k) & (part[E[:, 1]] == k)]; idx = np.nonzero(part == k)[0]
            if len(idx) == 0: continue
            _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(part), len(part))), directed=False)
            big = np.bincount(lab[idx]).argmax()
            for c in np.unique(lab[idx]):
                if c == big: continue
                pc = idx[lab[idx] == c]; b = E[np.isin(E[:, 0], pc) ^ np.isin(E[:, 1], pc)].ravel(); nb = part[b[~np.isin(b, pc)]]; nb = nb[nb != k]
                if k < 0 and len(pc) > 0.02 * len(idx): continue                     # a real second piece of the base, not a speck
                if len(nb): part[pc] = np.bincount(nb + 1).argmax() - 1; moved += len(pc)
                elif np.min(np.linalg.norm(V[pc][:, None] - V[idx[lab[idx] == big]][None, ::7], axis=2)) > a.stray_mm / 1000: part[pc] = -1; moved += len(pc)   # touches nothing: stays with its segment when near it
    return part, moved
new_part, moved_ = one_piece(new_part, E); print(f'[phalanx] {moved_} vertices of stray pieces moved to the segment they touch', flush=True)
# check the opening on the whole chain: opened, a part straightens along the object's long axis (base -> part roots), as each
# measured angle was meant to. A link whose angle was replaced (a bend past --max-open, an odd sign) or whose axis came out
# reversed can turn the chain sideways; the signs of its links are chosen so the opened chain lines up best (marked)
from itertools import product
from scipy.spatial.transform import Rotation as _Rot
HJ = {h['name']: h for h in hints}
def opened_dir(seq):
    T = np.eye(4)
    for s_ in seq:
        h = HJ[s_]; ax_ = np.array(h['axis']) / np.linalg.norm(h['axis']); R_ = _Rot.from_rotvec(np.radians(h['open_deg']) * ax_).as_matrix(); pv_ = np.array(h['pivot'])
        L_ = np.eye(4); L_[:3, :3] = R_; L_[:3, 3] = pv_ - R_ @ pv_; T = T @ L_
    q_ = V[new_part == new_names.index(seq[-1])].mean(0) @ T[:3, :3].T + T[:3, 3]; d_ = q_ - np.array(HJ[seq[0]]['pivot']); return d_ / max(np.linalg.norm(d_), 1e-9)
for r0 in [h['name'] for h in hints if h['parent'] == 'base' and h['chain_root'] != odd]:
    seq = [r0]
    while True:
        kid = [h['name'] for h in hints if h['parent'] == seq[-1]]
        if not kid: break
        seq.append(kid[0])
    ang = lambda: float(np.degrees(np.arccos(np.clip(opened_dir(seq) @ up_, -1, 1))))
    cur = [HJ[s_]['open_deg'] for s_ in seq]; a0 = ang(); best = (a0, cur)
    for sg in product((1, -1), repeat=len(seq)):
        for s_, v_, g_ in zip(seq, cur, sg): HJ[s_]['open_deg'] = g_ * abs(v_)
        if ang() < best[0] - 5: best = (ang(), [HJ[s_]['open_deg'] for s_ in seq])
    for s_, v_, v0_ in zip(seq, best[1], cur):
        HJ[s_]['open_deg'] = v_
        if v_ != v0_: HJ[s_]['source'] = f"{HJ[s_]['source']}; sign turned so the opened chain lines up with the long axis"
    print(f"[phalanx] {r0[:-3]}: opened, off the long axis {a0:.0f} deg -> {best[0]:.0f} deg {[round(v) for v in best[1]]}", flush=True)
np.savez(f'{a.out}/parts.npz', vertex_part=new_part, names=np.array(new_names)); json.dump(hints, open(f'{a.out}/joints_hint.json', 'w'), indent=1)
print(f'[phalanx] {len(new_names)} segments -> {a.out}', flush=True)
