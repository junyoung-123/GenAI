"""Small pressable parts on an up-facing plate (keys, buttons ...), the same for every object (build_articulated.py,
build_parts_articulated.py). The plate is a flat_plates.py plate; the parts are SAM3 masks on its texture (parts_regularize.py),
the kinds and whether they move from the VLM (articulation prior, marked).
  heights(mesh, plate, masks, labels)        : how far each kind's top stands above the plate, MEASURED on the fitted mesh
  wells(plate, masks, labels, prior)         : depth map (m) under the moving parts: travel + 1 mm (a finger meets the part)
  press_collision(V, sel, plate, wells)      : the body's collision vertices on the plate: generated relief pressed flat, wells
  add_parts(...)                             : rigid bodies with the observed outline, prismatic joint along the plate normal,
                                               travel / spring / preload from the prior; visuals textured from the plate"""
import math, numpy as np, cv2
from pxr import UsdGeom, UsdPhysics, Gf, Sdf
def frame(p):
    c0, e1, e2, n = (np.array(p[k]) for k in ('origin', 'e1', 'e2', 'n')); return c0, e1, e2, n, p['mm'] / 1000, p['size'][0], p['size'][1]
def quat_x_to(v):                                                                # rotation taking +X onto v
    v = v / np.linalg.norm(v); x = np.array([1., 0, 0]); ax = np.cross(x, v); sn = np.linalg.norm(ax); cs = x @ v
    if sn < 1e-9: return Gf.Quatf(1, 0, 0, 0) if cs > 0 else Gf.Quatf(0, 0, 0, 1)
    ax /= sn; th = math.atan2(sn, cs); return Gf.Quatf(math.cos(th / 2), *(ax * math.sin(th / 2)).tolist())
def heights(m, p, masks, labels):
    c0, e1, e2, n, s, nu, nv = frame(p); allk = masks.any(0).astype(np.uint8); out = {}
    def hgt(px):
        O = c0 + np.outer(px[:, 0] * s, e1) + np.outer(px[:, 1] * s, e2); best = None
        for sg in (1, -1):
            loc, ri, _ = m.ray.intersects_location(O + sg * n * 0.05, np.tile(-sg * n, (len(O), 1)), multiple_hits=False)
            if best is None or len(ri) > len(best[1]): best = (loc, ri, sg)
        h = np.full(len(O), np.nan); h[best[1]] = (best[0] - O[best[1]]) @ n; return h, best[2]
    for lab in sorted(set(str(x) for x in labels)):
        d_ = []
        for mk, l_ in zip(masks, labels):
            if str(l_) != lab: continue
            mk8 = mk.astype(np.uint8); inn = np.argwhere(cv2.erode(mk8, np.ones((5, 5), np.uint8)) > 0)[:, ::-1]
            ring = np.argwhere((cv2.dilate(mk8, np.ones((25, 25), np.uint8)) > 0) & (cv2.dilate(allk, np.ones((7, 7), np.uint8)) == 0))[:, ::-1]
            if len(inn) < 10 or len(ring) < 10: continue
            rs = np.random.default_rng(0); inn = inn[rs.choice(len(inn), min(40, len(inn)), replace=False)]; ring = ring[rs.choice(len(ring), min(40, len(ring)), replace=False)]
            hi, sg = hgt(inn.astype(float)); hr, _ = hgt(ring.astype(float))
            if np.isfinite(hi).sum() > 5 and np.isfinite(hr).sum() > 5: d_.append(sg * (np.nanmedian(hi) - np.nanmedian(hr)))
        if len(d_) >= 3: out[lab] = max(float(np.median(d_)), 0.0)
    return out
def moving(lab, Pr):
    p_ = Pr.get(str(lab)); return p_ if p_ and p_.get('joint') == 'prismatic' else None
def wells(p, masks, labels, Pr):
    _, _, _, _, s, nu, nv = frame(p); w = np.zeros((nv, nu), np.float32)
    for mk, lab in zip(masks, labels):
        p_ = moving(lab, Pr)
        if p_: w = np.maximum(w, cv2.dilate(mk.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32) * (p_['travel_mm'] + 1.0) / 1000)
    return w
def press_collision(V, sel, p, w):
    c0, e1, e2, n, s, nu, nv = frame(p); V = V.copy(); d = (V - c0) @ n; uu = (V - c0) @ e1 / s; vv = (V - c0) @ e2 / s
    flat = sel & (uu > 0) & (uu < nu) & (vv > 0) & (vv < nv) & (d > -0.003) & (d < 0.010)   # relief standing up to 10 mm above the plate (generated keycaps)
    V[flat] -= np.outer(d[flat], n); d2 = (V - c0) @ n; u2 = uu.astype(int); v2 = vv.astype(int)
    onf = sel & (u2 >= 0) & (u2 < nu) & (v2 >= 0) & (v2 < nv) & (np.abs(d2) < 0.0005); dep = np.zeros(len(V)); dep[onf] = w[v2[onf], u2[onf]]
    return V - np.outer(dep, n)
def prism(poly, h):                                                              # closed prism of a convex outline (hull)
    import trimesh
    hull = cv2.convexHull(poly.astype(np.float32))[:, 0].astype(float); k = len(hull)
    vb = np.c_[hull, np.zeros(k)]; vt_ = np.c_[hull, np.full(k, h)]; vv = np.vstack([vb, vt_]); ff = []
    for i_ in range(1, k - 1): ff += [[0, i_ + 1, i_], [k, k + i_, k + i_ + 1]]
    for i_ in range(k): j_ = (i_ + 1) % k; ff += [[i_, j_, k + j_], [i_, k + j_, k + i_]]
    return trimesh.Trimesh(vv, np.array(ff), process=False)
def add_parts(st, p, masks, labels, Pr, KH, root, base_path, others, body, coll_mesh, vis_mesh, log=print):
    """body(path, kg) -> Xform, coll_mesh(path, V, F, approx), vis_mesh(path, V, F, uv); parts go under <root>/parts"""
    c0, e1, e2, n, s, nu, nv = frame(p); fm = cv2.imread(p['mask'], 0) > 127; out = []
    for i, (mk, lab) in enumerate(zip(masks, labels)):
        p_ = moving(lab, Pr)
        if p_ is None: continue
        mkb = mk.astype(bool)
        if (mkb & fm).sum() < 0.5 * max(mkb.sum(), 1): log(f'[parts] skip {lab}_{i:03d}: outside the plate'); continue   # detected off the plate: no well, it would float
        cn, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cn: continue
        c2 = cv2.approxPolyDP(max(cn, key=cv2.contourArea), 0.8, True)[:, 0].astype(float) * s
        pr = prism(c2, p_['travel_mm'] / 1000 + 0.001); loc = pr.vertices.copy(); uvk = np.c_[loc[:, 0] / s / nu, 1 - loc[:, 1] / s / nv]
        cap = KH.get(str(lab), p_.get('height_mm', 0.0) / 1000)                   # height above the plate: measured on the fitted mesh when possible, else the prior
        Bm = np.stack([e1, e2, n], 1); pr.vertices = pr.vertices @ Bm.T + c0 - (p_['travel_mm'] / 1000 + 0.001 - cap) * n
        path = f'{root}/parts/{str(lab).replace(" ", "_")}_{i:03d}'; kb = body(path, p_.get('mass_g', 1) / 1000); coll_mesh(f'{path}/collision', pr.vertices, pr.faces, 'convexHull')
        vis_mesh(f'{path}/visual', pr.vertices, pr.faces, uvk)
        fp = UsdPhysics.FilteredPairsAPI.Apply(kb.GetPrim()).CreateFilteredPairsRel()
        for o in [base_path] + list(others): fp.AddTarget(o)
        jp = UsdPhysics.PrismaticJoint.Define(st, f'{path}_joint'); jp.CreateBody0Rel().SetTargets([base_path]); jp.CreateBody1Rel().SetTargets([path])
        cpos = pr.vertices.mean(0); qn = quat_x_to(n); jp.CreateLocalPos0Attr(Gf.Vec3f(*map(float, cpos))); jp.CreateLocalRot0Attr(qn); jp.CreateLocalPos1Attr(Gf.Vec3f(*map(float, cpos))); jp.CreateLocalRot1Attr(qn)
        jp.CreateAxisAttr('X'); jp.CreateLowerLimitAttr(-p_['travel_mm'] / 1000); jp.CreateUpperLimitAttr(0.0)
        dr_ = UsdPhysics.DriveAPI.Apply(jp.GetPrim(), 'linear'); dr_.CreateTypeAttr('force'); dr_.CreateStiffnessAttr(p_['stiffness_N_per_m']); dr_.CreateDampingAttr(p_.get('damping', 0.5))
        dr_.CreateTargetPositionAttr(p_.get('preload_N', 0) / max(p_.get('stiffness_N_per_m', 0), 1e-6))   # target above the top stop -> preloaded spring
        for k_, v_ in (('measured', 'outline (SAM3 on the plate texture, regularised), position, top at the plate'), ('prior', f"travel {p_['travel_mm']} mm, spring {p_['stiffness_N_per_m']} N/m, preload {p_.get('preload_N', 0)} N, mass; {p_['source']}; height above the plate {cap * 1000:.1f} mm ({'measured on the fitted mesh' if str(lab) in KH else 'VLM prior'})")):
            jp.GetPrim().CreateAttribute(f'sf:source:{k_}', Sdf.ValueTypeNames.String).Set(v_)
        out.append((path, str(lab), cpos))
    return out
