"""Hinge region of a two-panel object (fit mode 'parts': a base and a panel on a hinge, e.g. laptop, box with lid, door
in a frame) rebuilt from the MEASURED panels, for any such object. Silhouettes never see the crease between the panels
(concave), so the shape there is the generator's guess (a filled crease, a block under the base). Here:
  1. panels : each panel's two faces are fitted away from the hinge (> --far-mm), where the fitted shape follows the
              photos, as lines across the hinge (offset + slope: wedge-shaped panels), carried to the hinge
  2. rebuild: nothing of a panel lies more than --tol-mm beyond its own outer face (depth beyond it squeezed smoothly into --tol-mm) (the base's bottom rests on the support,
              the panel's back is flat): a block the generator put under the hinge, or a sag of a face the support hides, is moved back
              onto that face (--r-mm > 0: only that close to the hinge). The inner
              faces (the crease) are left as fitted: a raised rear edge and a filled crease cannot be told apart
  3. pivot  : the hinge line is moved (in the plane across it, within --search-mm) to where the panel, turned from its
              captured angle down to closed, never passes through the base and lies closest on it when closed
  4. panel thickness from the photos: frames looking along the hinge with the panel edge-on (within --edge-deg) show
              the panel as a thin band; its width at 60-90 % of the panel length, in mm (median), if any such frame exists
  5. check  : silhouette IoU of the trusted whole-object frames before/after; the rebuilt mesh is kept only if the mean
              drops by less than --max-drop (the pivot and thickness are written in any case)
Usage: hinge_rebuild.py <mesh_fit.glb> <hinge.json (hinge_from_fit.py on the plate fit; .npy beside it)> <cameras.npz>
       <masks dir> <out mesh.glb> <out hinge json> [--tol-mm 3] [--r-mm 0] [--blend-mm 30] [--far-mm 30] [--search-mm 25]"""
import os, json, argparse, numpy as np, cv2, trimesh
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('mesh', 'hinge', 'cams', 'masks', 'out_mesh', 'out_json')]
ap.add_argument('--tol-mm', type=float, default=3); ap.add_argument('--r-mm', type=float, default=0, help='0: the whole panel (an outer face the support hides is never seen: the generator\'s sag goes too)'); ap.add_argument('--blend-mm', type=float, default=30); ap.add_argument('--far-mm', type=float, default=30)
ap.add_argument('--search-mm', type=float, default=25); ap.add_argument('--edge-deg', type=float, default=8); ap.add_argument('--max-drop', type=float, default=0.005)
ap.add_argument('--iou-frames', type=int, default=30); a = ap.parse_args()
m = trimesh.load(a.mesh, force='mesh', process=False); V0 = np.asarray(m.vertices, float); F = np.asarray(m.faces)
H = json.load(open(a.hinge)); wl = np.load(a.hinge.replace('.json', '.npy')); hp, h = np.array(H['hinge_point']), np.array(H['hinge_axis']); h /= np.linalg.norm(h)
nb, nl = np.array(H['base_normal']), np.array(H['lid_normal']); lid = wl >= 0.5
if nl @ (V0[~lid].mean(0) - V0[lid].mean(0)) < 0: nl = -nl                       # the panel normal points to its inner face (towards the base): its outer face is then the lower one
log = lambda *s: print('[hinge-rebuild]', *s, flush=True)
def axis_dist(X, p): r = X - p; return np.linalg.norm(r - np.outer(r @ h, h), axis=1)
tm = trimesh.Trimesh(V0, F, process=False); fn, fc = tm.face_normals, tm.triangles_center; flid = lid[F].mean(1) >= 0.5
panels = {}
def lfit(u, v, s):                                                                  # s = a + b u + c v (u across, v along the hinge), robust: panels may be wedge-shaped or tilted
    k = np.ones(len(u), bool)
    for _ in range(3):
        A = np.c_[np.ones(k.sum()), u[k], v[k]]; c = np.linalg.lstsq(A, s[k], rcond=None)[0]; r = np.abs(s - (c[0] + c[1] * u + c[2] * v)); k = r < max(np.percentile(r, 80), 2e-4)
    return c
fv = lambda c, u, v: c[0] + c[1] * u + c[2] * v
for name, sel, n, d in (('base', ~flid, nb, np.cross(nb, h)), ('panel', flid, nl, np.cross(h, nl))):   # the two faces of each panel, measured away from the hinge
    far = sel & (axis_dist(fc, hp) > a.far_mm / 1000); s = (fc - hp) @ n; c = fn @ n; u = (fc - hp) @ d; vv = (fc - hp) @ h
    tk, bk = far & (c > 0.95), far & (c < -0.95)
    if tk.sum() < 20 or bk.sum() < 20: log(f'{name}: faces not found away from the hinge; nothing changed'); raise SystemExit
    ct, cb = lfit(u[tk], vv[tk], s[tk]), lfit(u[bk], vv[bk], s[bk]); panels[name] = dict(n=n, d=d, top=ct, bot=cb, top_at0=float(ct[0]), bot_at0=float(cb[0]))
    t_near, t_far = (ct[0] - cb[0]) * 1000, (fv(ct, np.percentile(u[far], 90), 0) - fv(cb, np.percentile(u[far], 90), 0)) * 1000
    log(f"{name}: two faces fitted away from the hinge (> {a.far_mm:.0f} mm); thickness {t_near:.1f} mm at the hinge, {t_far:.1f} mm at the far end")
V = V0.copy()
for name, sel in (('base', ~lid), ('panel', lid)):
    # nothing of a panel lies more than --tol-mm beyond its own outer face (the base's bottom rests on the support, the
    # panel's back is flat): the depth beyond it is squeezed into --tol-mm continuously (no step). The inner faces (the
    # crease) are left as fitted. Only on the panel's own side of the hinge: where the two meet, which panel a point
    # belongs to is unsure, and moving it along the wrong normal would tear the surface.
    P_ = panels[name]; u = (V0[sel] - hp) @ P_['d']; s = (V0[sel] - hp) @ P_['n']
    bt = fv(P_['bot'], u, (V0[sel] - hp) @ h); t_ = a.tol_mm / 1000; ex = np.maximum(bt - s, 0); ds = ex - t_ * np.tanh(ex / t_)
    ds[u < (0.02 if name == 'panel' else -0.005)] = 0
    if a.r_mm > 0: wr = np.clip(1 - (axis_dist(V0[sel], hp) - a.r_mm / 1000) / (a.blend_mm / 1000), 0, 1); ds *= wr * wr * (3 - 2 * wr)   # optional: only by the hinge
    V[sel] += ds[:, None] * P_['n']
mv = np.linalg.norm(V - V0, axis=1) * 1000; log(f'{int((mv > 0.5).sum())} vertices beyond their panel\'s outer face moved back (max {mv.max():.1f} mm, p95 of moved {np.percentile(mv[mv > 0.5], 95) if (mv > 0.5).any() else 0:.1f} mm)')
# pivot: the closing panel must not pass through the base, and should lie on it when closed
db = np.cross(nb, h); dl = np.cross(h, nl)
lidV = V[lid]; baseV = V[~lid]; bu = (baseV - hp) @ db; bh = (baseV - hp) @ h; Pb = panels['base']; btop = lambda u, v: fv(Pb['top'], u, v); bbot = lambda u, v: fv(Pb['bot'], u, v)
def rot(X, p, ang):                                                                 # turn about the line (p, h) by ang (rad)
    r = X - p; c, s_ = np.cos(ang), np.sin(ang); return p + r * c + np.cross(h, r) * s_ + np.outer(r @ h, h) * (1 - c)
ang0 = np.radians(H['opening_deg']); sgn = -1.0                                     # closing = turning back by the opening angle (hinge_from_fit: + opens)
def cost(p):
    pen, gap = 0, None; far_ = axis_dist(lidV, p) > 0.02                           # points next to the hinge barely move and touch the base at every angle: not counted
    for f in np.linspace(0.1, 1.0, 10):
        X = rot(lidV[far_], p, sgn * ang0 * f); s = (X - hp) @ nb; u = (X - hp) @ db; v = (X - hp) @ h
        inside = (u > bu.min()) & (u < bu.max()) & (v > bh.min()) & (v < bh.max()) & (s < btop(u, v) - 0.001) & (s > bbot(u, v))
        pen += int(inside.sum())
        if f == 1.0: over = (u > bu.min() + 0.02) & (u < bu.max()) & (v > bh.min()) & (v < bh.max()); gap = float(np.percentile(s[over] - btop(u[over], v[over]), 5)) if over.any() else 1.0
    return pen, abs(gap), gap
best = None; sm = a.search_mm / 1000; e1 = db; e2 = nb
for x in np.linspace(-sm, sm, 41):
    for y in np.linspace(-sm, sm, 41):
        p = hp + x * e1 + y * e2; pen, ag, gap = cost(p); key = (pen > 20, ag if pen <= 20 else pen)
        if best is None or key < best[0]: best = (key, p, pen, gap)
_, piv, pen, gap = best; pen0, _, gap0 = cost(hp)
log(f'pivot: plane intersection {pen0} panel points through the base while closing, closed gap {gap0 * 1000:+.1f} mm -> moved {np.linalg.norm(piv - hp) * 1000:.1f} mm: {pen} points, gap {gap * 1000:+.1f} mm')
# panel thickness from edge-on frames
C = np.load(a.cams); thick_obs = []; Lr = (lidV - hp) @ dl; L = np.percentile(Lr, 98)
band = lidV[(Lr > 0.6 * L) & (Lr < 0.9 * L)]; mid = band.mean(0); Pp = panels['panel']; uu, vh = (lidV - hp) @ Pp['d'], (lidV - hp) @ h; midp = lidV - np.outer((lidV - hp) @ nl - (fv(Pp['top'], uu, vh) + fv(Pp['bot'], uu, vh)) / 2, nl)
for j, f in enumerate(C['full_idx']):
    mp = f'{a.masks}/{int(f):06d}.png'
    if not os.path.exists(mp): continue
    Vm, K = C['viewmat'][j], C['K'][j]; cam = -Vm[:3, :3].T @ Vm[:3, 3]; vd = mid - cam; vd /= np.linalg.norm(vd)
    if abs(vd @ nl) > np.sin(np.radians(a.edge_deg)) or abs(vd @ h) < np.cos(np.radians(35)): continue   # panel edge-on, looking roughly along the hinge
    mk = cv2.imread(mp, 0) > 127; Hh, Ww = mk.shape
    def px(X): q = X @ Vm[:3, :3].T + Vm[:3, 3]; return q[..., :2] / q[..., 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], q[..., 2]
    ws = []
    for t in np.linspace(0.62, 0.88, 6):
        c0 = hp + dl * (t * L) + h * ((band - hp) @ h).mean(); c0 = c0 + nl * ((mid - c0) @ nl)
        (p0, p1), z = px(np.stack([c0, c0 + nl * 0.01]))[0], px(c0[None])[1][0]
        d2 = (p1 - p0) / np.linalg.norm(p1 - p0); ppmm = np.linalg.norm(p1 - p0) / 10
        ts = np.arange(-60, 61); pts = np.round(p0 + ts[:, None] * d2).astype(int); ok = (pts[:, 0] >= 0) & (pts[:, 0] < Ww) & (pts[:, 1] >= 0) & (pts[:, 1] < Hh)
        if not ok.all() or not mk[pts[60, 1], pts[60, 0]]: continue
        row = mk[pts[:, 1], pts[:, 0]]; lo_ = 60; hi_ = 60
        while lo_ > 0 and row[lo_ - 1]: lo_ -= 1
        while hi_ < 120 and row[hi_ + 1]: hi_ += 1
        if not (lo_ > 0 and hi_ < 120): continue
        sl = midp[np.abs((midp - hp) @ dl - t * L) < 0.004]                      # the panel's mid-plane (no thickness) seen the same way: its band is the tilt, not thickness
        if len(sl) < 10: continue
        q2, _ = px(sl); spread = np.ptp((q2 - p0) @ d2)
        ws.append(((hi_ - lo_ + 1) - spread) / ppmm)
    ws = [x for x in ws if x > 0.3]
    if len(ws) >= 3: thick_obs.append(float(np.median(ws)))
tfit = (panels['panel']['top_at0'] - panels['panel']['bot_at0']) * 1000
tobs = float(np.median(thick_obs)) if len(thick_obs) >= 2 and np.ptp(thick_obs) < 0.5 * np.median(thick_obs) and 1.0 < np.median(thick_obs) <= 1.2 * tfit else None   # >= 2 frames that agree, not above the fitted shape
log(f'panel thickness from edge-on frames {[round(x, 1) for x in thick_obs]} mm: ' + (f'{tobs:.1f} mm used (fitted shape {tfit:.1f} mm at the hinge)' if tobs else f'not enough agreeing frames (fitted shape {tfit:.1f} mm kept)'))
# check: silhouettes before / after
def iou_all(Vx):
    out = []
    for j in np.linspace(0, len(C['full_idx']) - 1, a.iou_frames).astype(int):
        mp = f"{a.masks}/{int(C['full_idx'][j]):06d}.png"
        if not os.path.exists(mp): continue
        mk = cv2.imread(mp, 0) > 127
        if mk[:4].any() or mk[-4:].any() or mk[:, :4].any() or mk[:, -4:].any(): continue
        Vm, K = C['viewmat'][j], C['K'][j]; q = Vx @ Vm[:3, :3].T + Vm[:3, 3]; uv = np.round(q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(np.int32)
        S = np.zeros(mk.shape, np.uint8)
        for t_ in uv[F]: cv2.fillConvexPoly(S, t_, 1)
        S = S > 0; out.append((S & mk).sum() / max((S | mk).sum(), 1))
    return np.array(out)
i0, i1 = iou_all(V0), iou_all(V); keep = i0.mean() - i1.mean() < a.max_drop
log(f'silhouette IoU ({len(i0)} frames): {i0.mean():.4f} -> {i1.mean():.4f}; ' + ('rebuilt mesh kept' if keep else f'drop >= {a.max_drop}: the fitted mesh is kept unchanged'))
out = trimesh.Trimesh(V if keep else V0, F, process=False); out.visual = m.visual; out.export(a.out_mesh)
json.dump(dict(H, hinge_point=piv.tolist(), hinge_point_planes=hp.tolist(), pivot_source=f'measured: closing without passing through the base, closed gap {gap * 1000:+.1f} mm',
               panel_thickness_mm=round(tobs, 1) if tobs else round((panels['panel']['top_at0'] - panels['panel']['bot_at0']) * 1000, 1),
               panel_thickness_source='edge-on frames (mask band width)' if tobs else 'fitted shape away from the hinge',
               base_thickness_at_hinge_mm=round((panels['base']['top_at0'] - panels['base']['bot_at0']) * 1000, 1), rebuilt=bool(keep), iou_before=round(float(i0.mean()), 4), iou_after=round(float(i1.mean()), 4)),
          open(a.out_json, 'w'), indent=1)
