"""Items SAM3 missed in a regular layout of like items (a key of a keyboard, a button of a row), for any object: inside
the region the found items of one kind cover, a gap enclosed by them and the size of one item (--min/--max times the
median item) is such an item too. It is added as that kind, marked 'filled gap of the layout' (found, not seen by SAM3).
Writes the parts file again with the added masks (labels, scores = 0 for the added ones).
Usage: parts_fill_gaps.py <ortho_parts.npz> <out.npz> [--min 0.5] [--max 4] [--enclosed 0.6]"""
import argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('parts'); ap.add_argument('out'); ap.add_argument('--min', type=float, default=0.5); ap.add_argument('--max', type=float, default=4.0)
ap.add_argument('--enclosed', type=float, default=0.6, help='share of the gap border that must touch items of the kind'); ap.add_argument('--min-items', type=int, default=10); a = ap.parse_args()
Z = np.load(a.parts); M, L, S = Z['masks'].astype(bool), [str(x) for x in Z['labels']], list(Z['scores']); H, W = M.shape[1:]
add_m, add_l = [], []
for kind in sorted(set(L)):
    idx = [i for i, l in enumerate(L) if l == kind]
    if len(idx) < a.min_items: continue
    U = M[idx].any(0).astype(np.uint8); area = np.median([M[i].sum() for i in idx]); side = int(np.sqrt(area))
    gap = max(3, side // 6)                                                        # the gap between neighbouring items
    region = cv2.morphologyEx(U, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))   # the layout's area: items and the gaps between them
    occ = cv2.dilate(M.any(0).astype(np.uint8), np.ones((gap, gap), np.uint8))   # anything already found (any kind), with its gap
    free = (region > 0) & (occ == 0); n, lab, st, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8))
    for c in range(1, n):
        cm = lab == c; ar = cm.sum()
        if not (a.min * area <= ar <= a.max * area): continue
        ring = (cv2.dilate(cm.astype(np.uint8), np.ones((2 * gap + 3, 2 * gap + 3), np.uint8)) > 0) & ~cm
        touch = (ring & (cv2.dilate(U, np.ones((3, 3), np.uint8)) > 0)).sum() / max(ring.sum(), 1)
        if touch < a.enclosed: continue
        mk = cv2.dilate(cm.astype(np.uint8), np.ones((gap // 2 * 2 + 1,) * 2, np.uint8)) > 0   # back to the item's size (its gap was taken off above)
        add_m.append(mk & ~M.any(0)); add_l.append(kind)
        print(f'[gaps] {kind}: gap of {ar / area:.1f} items, enclosed {touch:.0%} -> added', flush=True)
if add_m: M = np.concatenate([M, np.array(add_m)]); L = L + add_l; S = S + [0.0] * len(add_m)
np.savez(a.out, masks=M, labels=np.array(L), scores=np.array(S, float), filled=np.array([False] * (len(L) - len(add_l)) + [True] * len(add_l)))
print(f'[gaps] {len(add_l)} items added -> {a.out}', flush=True)
