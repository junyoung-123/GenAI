"""Interactive Isaac Sim asset for an object with jointed parts found by parts_lift.py (e.g. fingers of a robot hand).
  base   : fixed to the world where it was captured (articulation root; support-flattened collision), visual = its own Gaussians
  parts  : rigid bodies (convex decomposition), visual = their own Gaussians; each hangs on the part (or base) it touches most
  joints : revolute. MEASURED from the geometry: pivot = centre of the contact ring with the parent; axis = normal of the
           part's own bend plane (a curled finger lies in a plane), or the ring's long direction for straight parts.
           PRIOR (marked): opening direction = the one that moves the part's tip away from the base, range, drive, mass.
Every joint carries sf:source:measured / sf:source:prior; joints.json next to it lists them. The asset is the end of the
pipeline: motions are run on their own per object (parts_demo.py, sf_demo.sh).
Usage: ~/isaacsim/python.sh build_parts_articulated.py <collision.ply> <parts.npz> <gs split dir (gs_<name>.usdz)> <gs .usdz for render
       settings> <out_dir> [--prior prior.json] [--open-deg 70] [--backing object_pbr.glb]"""
import argparse, os, re, json, math, zipfile, numpy as np, trimesh, re
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('mesh', 'parts', 'gsdir', 'gs', 'out')]
ap.add_argument('--open-deg', type=float, default=70); ap.add_argument('--mass-g', type=float, default=30); ap.add_argument('--joints-hint', default='', help='parts_phalanx.py joints_hint.json: measured joints (pivot, axis, parent, opening to straight) used as they are'); ap.add_argument('--prior', default='', help='articulation_prior.py json (VLM): range, damping, friction, mass per part type')
ap.add_argument('--backing', default='', help='photo-baked mesh (object_pbr.glb, the cameras\' frame) put behind each part\'s Gaussians, --backing-mm inside the surface'); ap.add_argument('--face', default='', help='face.json: the up-facing plate small pressable parts sit on'); ap.add_argument('--reg', default='', help='parts_regularize.py masks on that plate'); ap.add_argument('--plates', default='', help='flat_plates.py plates.json: photo-textured plates replacing the Gaussians of flat faces'); ap.add_argument('--backing-mm', type=float, default=2.0, help='behind the deepest Gaussian: twice the anchor tolerance of object_gs.py (Gaussians may sit that far inside; level with them the backing shows through as blotches)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
m = trimesh.load(a.mesh, force='mesh', process=False); V, F = m.vertices, m.faces; Z = np.load(a.parts); part, names = Z['vertex_part'], [str(x) for x in Z['names']]
flab = np.array([np.bincount(part[f] + 1).argmax() - 1 for f in F]); E = m.edges_unique
adj = {}
for i_, j_ in E:
    pi, pj = part[i_], part[j_]
    if pi != pj: adj[(pi, pj)] = adj.get((pi, pj), 0) + 1; adj[(pj, pi)] = adj.get((pj, pi), 0) + 1
base_c = V[part < 0].mean(0); joints = []
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
def ends(k):                                                                      # the two ends of a part along its own surface (geodesic extremes: true ends of a curled finger)
    idx = np.nonzero(part == k)[0]; loc = -np.ones(len(V), int); loc[idx] = np.arange(len(idx)); e = E[(part[E[:, 0]] == k) & (part[E[:, 1]] == k)]
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1); G = coo_matrix((w, (loc[e[:, 0]], loc[e[:, 1]])), shape=(len(idx), len(idx)))
    s0 = np.argmin(np.linalg.norm(V[idx] - V[idx].mean(0), axis=1)); d0 = dijkstra(G, False, s0); d0[~np.isfinite(d0)] = -1; e1 = int(np.argmax(d0))
    d1 = dijkstra(G, False, e1); d1[~np.isfinite(d1)] = -1; e2 = int(np.argmax(d1)); return V[idx[e1]], V[idx[e2]]
def contact(k, q):
    r = np.unique(E[((part[E[:, 0]] == k) & (part[E[:, 1]] == q)) | ((part[E[:, 0]] == q) & (part[E[:, 1]] == k))].ravel()); return V[r[part[r] == k]]
def arc_ends(k):                                                                  # a curled (flat) part: fit a circle in its plane, the ends are the extreme angles
    P = V[part == k]; c0 = P.mean(0); ev, evec = np.linalg.eigh(np.cov((P - c0).T))
    if ev[1] / max(ev[0], 1e-12) <= 2.0: return ends(k)
    xy = (P - c0) @ evec[:, 1:]; A = np.c_[2 * xy, np.ones(len(xy))]; cx, cy, _ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    th = np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx); o = np.sort(th); gap = np.argmax(np.diff(np.r_[o, o[0] + 2 * np.pi]))
    th = (th - o[(gap + 1) % len(o)]) % (2 * np.pi); lo, hi = np.percentile(th, [3, 97])
    if hi - lo < np.radians(100) or np.hypot(cx, cy) < 0.15 * np.ptp(xy[:, 1]): return ends(k)   # barely curved / no real arc: ends along the surface                                  # barely curved: ends along the surface
    return P[th <= lo].mean(0), P[th >= hi].mean(0)
END = {k: arc_ends(k) for k in range(len(names))}
# parent: a part whose END touches another part (end to end, a chain: thumb tip on thumb root) hangs on the one nearer the
# base; parts touching side by side (fingers in a row) or not at all hang on the base
parent = {}
for k in range(len(names)):
    parent[k] = -1
    for q in range(len(names)):
        if q == k or adj.get((k, q), 0) < 20: continue
        c = contact(k, q).mean(0); half = np.linalg.norm(END[k][0] - END[k][1]) / 2
        if min(np.linalg.norm(c - END[k][0]), np.linalg.norm(c - END[k][1])) < 0.5 * half and np.linalg.norm(V[part == q].mean(0) - base_c) < np.linalg.norm(V[part == k].mean(0) - base_c): parent[k] = q
for k, n in enumerate(names):
    par = parent[k]; Pk = V[part == k]; e1, e2 = END[k]
    if par >= 0: c = contact(k, par).mean(0); jend = e1 if np.linalg.norm(e1 - c) < np.linalg.norm(e2 - c) else e2   # joint at the end touching the parent part
    else:
        kids = [q for q in parent if parent[q] == k]
        if kids: c = contact(kids[0], k).mean(0); jend = e1 if np.linalg.norm(e1 - c) > np.linalg.norm(e2 - c) else e2   # the end away from its child
        else:
            cb = contact(k, -1); Lk = np.linalg.norm(e1 - e2); n1 = int((np.linalg.norm(cb - e1, axis=1) < 0.3 * Lk).sum()); n2 = int((np.linalg.norm(cb - e2, axis=1) < 0.3 * Lk).sum())
            if max(n1, n2) >= 2 * max(1, min(n1, n2)): jend = e1 if n1 > n2 else e2   # one end clearly grown onto the body (a thumb along the palm): that end is the joint
            else: jend = e1 if np.linalg.norm(e1 - base_c) > np.linalg.norm(e2 - base_c) else e2   # else a curled part: the tip tucks in toward the base, the joint end sits outside
            print(f'[parts-artic] {n}: body contact near the ends {n1} / {n2}', flush=True)
    tip = e2 if jend is e1 else e1
    piv = Pk[np.linalg.norm(Pk - jend, axis=1) < 0.008].mean(0)                   # joint inside the part, at its end
    ev, evec = np.linalg.eigh(np.cov((Pk - Pk.mean(0)).T)); bend = ev[1] / max(ev[0], 1e-12) > 2.0        # a curled part is flat: its thinnest direction is the bend axis
    ax = evec[:, 0] if bend else np.cross(tip - piv, base_c - piv)                # straight part: swing the tip in the plane through the base
    def rot(p, ang):                                                              # rotate p about (piv, ax)
        u = ax / np.linalg.norm(ax); r = p - piv; return piv + r * math.cos(ang) + np.cross(u, r) * math.sin(ang) + u * (u @ r) * (1 - math.cos(ang))
    if np.linalg.norm(rot(tip, math.radians(30)) - base_c) < np.linalg.norm(rot(tip, -math.radians(30)) - base_c): ax = -ax   # +angle opens (moves the tip away from the base)
    joints.append(dict(name=n, parent=names[par] if par >= 0 else 'base', pivot=piv.tolist(), axis=(ax / np.linalg.norm(ax)).tolist(), tip=tip.tolist(), axis_from='bend plane' if bend else 'tip-base plane'))
    print(f"[parts-artic] {n}: parent {joints[-1]['parent']}, pivot {np.round(piv * 1000, 1)}, tip {np.round(tip * 1000, 1)}, axis {np.round(ax / np.linalg.norm(ax), 2)} ({joints[-1]['axis_from']})", flush=True)
if a.joints_hint:                                                                   # measured segment joints replace the heuristic ones
    joints = [dict(h, hint=True, axis_from='bend plane') for h in json.load(open(a.joints_hint))]; print(f'[parts-artic] {len(joints)} measured joints from {a.joints_hint}', flush=True)
J = {jd['name']: jd for jd in joints}; roots = [jd['name'] for jd in joints if jd['parent'] == 'base']; chain = {r: [r] for r in roots}
for jd in joints:
    if jd['parent'] != 'base':
        r = jd['name']
        while J[r]['parent'] != 'base': r = J[r]['parent']
        chain[r].append(jd['name'])
pv0 = {r: np.array(J[r]['pivot']) for r in roots}
first = max(roots, key=lambda r: np.mean([np.linalg.norm(pv0[r] - pv0[q]) for q in roots if q != r])) if len(roots) > 2 else roots[0]   # the odd one out (a thumb)
_ty = {r: re.sub(r'_\d+(_s\d+)?$', '', r) for r in roots}; _one = [r for r in roots if sum(t == _ty[r] for t in _ty.values()) == 1]
if len(roots) > 2 and len(_one) == 1: first = _one[0]                               # by its type when the types tell (one thumb among fingers)
Pr = json.load(open(a.prior))['parts'] if a.prior and os.path.exists(a.prior) else {}
import re
for jd in joints:                                                                   # prior per joint: the type its chain was named by (parts_lift --types, e.g. thumb_0_s1 -> 'thumb'), else the first type
    root = next(r for r in roots if jd['name'] in chain[r]); t_ = re.sub(r'_\d+(_s\d+)?$', '', root); key = t_ if t_ in Pr else (next(iter(Pr)) if Pr else None)
    p = Pr.get(key, {}) if key else {}
    rng = max(abs(x) for x in p.get('limit_deg', [0, a.open_deg])) if p.get('joint', 'revolute') == 'revolute' else a.open_deg
    jd.update(open_deg=jd['open_deg'] if jd.get('hint') else float(min(max(rng, 10.0), 110.0)) / len(chain[root]), mass_g=float(p.get('mass_g', a.mass_g)) / len(chain[root]) if p else a.mass_g, damping=float(p.get('damping', 0.02)) if p else 0.02,
              friction=float(p.get('friction_Nm', 0.0)) if p else 0.0, prior_source=p.get('source', 'general knowledge (no VLM)'), prior_type=key or 'none', chain_root=root)
    print(f"[parts-artic] {jd['name']}: prior '{jd['prior_type']}' -> open {jd['open_deg']:.0f} deg, mass {jd['mass_g']:.0f} g ({jd['prior_source']})", flush=True)
json.dump(joints, open(f'{a.out}/joints.json', 'w'), indent=1)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 960, 'height': 720})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf, Sdf, UsdLux, Vt
ctr = (V.min(0) + V.max(0)) / 2; bottom = V[:, 1].min()
TW = np.eye(4); TW[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; TW[:3, 3] = [-ctr[0], ctr[2], -bottom]    # AR (y up) -> Isaac (z up), lowest point on the table
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, '/World'); UsdPhysics.Scene.Define(st, '/World/physics').CreateGravityMagnitudeAttr(9.81)
tb = UsdGeom.Cube.Define(st, '/World/table'); tb.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.01)); tb.AddScaleOp().Set(Gf.Vec3d(0.4, 0.3, 0.01)); tb.CreateDisplayColorAttr([(0.85, 0.85, 0.85)]); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
dl = UsdLux.DomeLight.Define(st, '/World/dome'); dl.CreateIntensityAttr(1000)                  # the same studio dome as every asset
import glob as _g; ENV = os.environ.get('SF_HDRI') or (sorted(_g.glob(os.path.join(os.environ.get('SF_ISAAC_ROOT', ''), 'extscache', 'omni.kit.widget.material_preview-*', 'data', 'photo_studio_01_4k.hdr'))) or [''])[-1]
if os.path.exists(ENV): dl.CreateTextureFileAttr(ENV); dl.CreateTextureFormatAttr('latlong'); dl.GetPrim().CreateAttribute('sf:source:prior', Sdf.ValueTypeNames.String).Set('studio environment for reflections (not the capture room)')
root = UsdGeom.Xform.Define(st, '/World/obj'); root.AddTransformOp().Set(Gf.Matrix4d(TW.T.tolist()))
def body(path, mass_kg):
    x = UsdGeom.Xform.Define(st, path); UsdPhysics.RigidBodyAPI.Apply(x.GetPrim()); UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass_kg); return x
def coll(path, sel, approx):
    ff = F[sel]; used = np.unique(ff); rm = -np.ones(len(V), int); rm[used] = np.arange(len(used)); me = UsdGeom.Mesh.Define(st, path)
    me.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in V[used]])); me.CreateFaceVertexCountsAttr([3] * len(ff)); me.CreateFaceVertexIndicesAttr([int(i) for i in rm[ff].ravel()])
    UsdPhysics.CollisionAPI.Apply(me.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(me.GetPrim()).CreateApproximationAttr(approx); UsdGeom.Imageable(me).CreateVisibilityAttr('invisible')
def quat_x_to(v):
    v = np.asarray(v) / np.linalg.norm(v); x = np.array([1., 0, 0]); axc = np.cross(x, v); sn = np.linalg.norm(axc); cs = x @ v
    if sn < 1e-9: return Gf.Quatf(1, 0, 0, 0) if cs > 0 else Gf.Quatf(0, 0, 0, 1)
    axc /= sn; th = math.atan2(sn, cs); return Gf.Quatf(math.cos(th / 2), *(axc * math.sin(th / 2)).tolist())
b = body('/World/obj/base', 1.0); coll('/World/obj/base/collision', flab < 0, 'convexDecomposition')
# one articulation (reduced coordinates): the base is fixed to the world where it was captured and the parts hang on it in a
# tree. Separate joints between light links (20-50 g) do not hold a pose under gravity or a drive (links sag, a heavy
# chain falls off); an articulation keeps them exact
fx = UsdPhysics.FixedJoint.Define(st, '/World/obj/fix_base'); fx.CreateBody1Rel().SetTargets(['/World/obj/base'])
qw = Gf.Matrix4d(TW.T.tolist()).ExtractRotationQuat(); fx.CreateLocalPos0Attr(Gf.Vec3f(*map(float, TW[:3, 3]))); fx.CreateLocalRot0Attr(Gf.Quatf(float(qw.GetReal()), *map(float, qw.GetImaginary())))
fx.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); fx.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
UsdPhysics.ArticulationRootAPI.Apply(b.GetPrim()); PhysxSchema.PhysxArticulationAPI.Apply(b.GetPrim()).CreateEnabledSelfCollisionsAttr(False)
paths = {'base': '/World/obj/base'}
if a.backing:                                                                       # behind the Gaussians: the photo-baked mesh of each part, a little inside the
    from pxr import UsdShade                                                       # surface. Where the Gaussians are sparse (curled fingertips, seams between parts)
    from scipy.spatial import cKDTree                                              # the eye meets the part's own colour instead of the Gaussians of its far side
    gm = list(trimesh.load(a.backing).geometry.values())[0]; PV, PF, UV = np.asarray(gm.vertices), np.asarray(gm.faces), np.asarray(gm.visual.uv)
    PN = trimesh.Trimesh(PV, PF, process=False).vertex_normals; plab = part[cKDTree(V).query(PV)[1]]; pfl = np.array([np.bincount(r + 1).argmax() - 1 for r in plab[PF]])
    gm.visual.material.baseColorTexture.save(f'{a.out}/backing_texture.png')
    mt = UsdShade.Material.Define(st, '/World/obj/looks/backing'); sf = UsdShade.Shader.Define(st, '/World/obj/looks/backing/surface'); sf.CreateIdAttr('UsdPreviewSurface')
    sf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8); sf.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1); sf.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0));   # photo-baked: reflections are in the texture (no grey sheen on dark bodies)
    tx = UsdShade.Shader.Define(st, '/World/obj/looks/backing/tex'); tx.CreateIdAttr('UsdUVTexture')
    tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(f'{a.out}/backing_texture.png')); tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    rd = UsdShade.Shader.Define(st, '/World/obj/looks/backing/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st'); rd.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    sf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb'); mt.CreateSurfaceOutput().ConnectToSource(sf.ConnectableAPI(), 'surface')
def backing(path, k):
    if not a.backing: return
    ff = PF[pfl == k]; used = np.unique(ff); rm = -np.ones(len(PV), int); rm[used] = np.arange(len(used)); me = UsdGeom.Mesh.Define(st, path)
    P_ = PV[used] - PN[used] * a.backing_mm / 1000                                 # pushed inside: the Gaussians on the surface stay in front of it
    me.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in P_])); me.CreateFaceVertexCountsAttr([3] * len(ff)); me.CreateFaceVertexIndicesAttr([int(i) for i in rm[ff].ravel()])
    me.CreateSubdivisionSchemeAttr('none'); me.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(me).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in UV[used]]))
    UsdShade.MaterialBindingAPI.Apply(me.GetPrim()).Bind(mt)
    me.GetPrim().CreateAttribute('sf:source:measured', Sdf.ValueTypeNames.String).Set(f'backing behind the Gaussians: fitted mesh, texture from the Gaussians in front of it, {a.backing_mm} mm inside')
UsdGeom.Xform.Define(st, '/World/obj/base/visual').GetPrim().GetReferences().AddReference(os.path.abspath(f'{a.gsdir}/gs_base.usdz'))
backing('/World/obj/base/backing', -1)
for k, n in enumerate(names):
    p = f'/World/obj/{n}'; x = body(p, J[n]['mass_g'] / 1000); coll(f'{p}/collision', flab == k, 'convexDecomposition'); paths[n] = p
    UsdGeom.Xform.Define(st, f'{p}/visual').GetPrim().GetReferences().AddReference(os.path.abspath(f'{a.gsdir}/gs_{n}.usdz'))
    backing(f'{p}/backing', k)
    fp = UsdPhysics.FilteredPairsAPI.Apply(x.GetPrim()).CreateFilteredPairsRel()                       # parts packed against each other (a fist) must not jam
    for q in ['base'] + names:
        if q != n: fp.AddTarget(f'/World/obj/{q}')
import plates_usd                                                                  # flat faces: photo-textured plates (same step for every object)
import pressable                                                                    # small pressable parts on an up-facing plate (same as every object)
FP = next((q for q in json.load(open(a.plates))['plates'] if q['i'] == json.load(open(a.face))['plate']), None) if a.face and os.path.exists(a.face) and a.plates else None
WM = None; keys = []
if FP is not None and a.reg and os.path.exists(a.reg):
    Zr = np.load(a.reg); PRA = json.load(open(a.prior))['parts'] if a.prior and os.path.exists(a.prior) else {}
    try: KH = pressable.heights(trimesh.Trimesh(V, F, process=False), FP, Zr['masks'], Zr['labels'])
    except Exception as e_: KH = {}; print(f'[parts-artic] item heights not measured: {e_}', flush=True)
    WM = {FP['i']: pressable.wells(FP, Zr['masks'], Zr['labels'], PRA)}
plates_usd.add_plates(st, a.plates, lambda nm: paths.get(nm), a.out, '/World/obj/looks', wells=WM)
if WM is not None:
    from pxr import UsdShade
    def coll_mesh(path, Vv, Ff, approx):
        me = UsdGeom.Mesh.Define(st, path); me.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in Vv])); me.CreateFaceVertexCountsAttr([3] * len(Ff)); me.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(Ff).ravel()])
        UsdPhysics.CollisionAPI.Apply(me.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(me.GetPrim()).CreateApproximationAttr(approx); UsdGeom.Imageable(me).CreateVisibilityAttr('invisible')
    PMT = UsdShade.Material.Get(st, f"/World/obj/looks/plate_{FP['i']}") if plates_usd.drawn(a.plates, FP['i']) else plates_usd.material(st, f"/World/obj/looks/parts_{FP['i']}", FP['texture'], a.out); bp = paths.get(FP['body'], '/World/obj/base')
    keys = pressable.add_parts(st, FP, Zr['masks'], Zr['labels'], PRA, KH, '/World/obj', bp, [q for q in paths.values() if q != bp], body, coll_mesh,
                               lambda path, Vv, Ff, uv: plates_usd.mesh(st, path, Vv, Ff, uv, PMT, 'texture of the plate it sits on'), log=lambda x: print(x, flush=True))
    print(f'[parts-artic] {len(keys)} pressable parts on plate {FP["i"]}', flush=True)
drives = {}
for jd in joints:
    j = UsdPhysics.RevoluteJoint.Define(st, f"/World/obj/joint_{jd['name']}"); j.CreateBody0Rel().SetTargets([paths[jd['parent']]]); j.CreateBody1Rel().SetTargets([paths[jd['name']]])
    q = quat_x_to(jd['axis']); pv = Gf.Vec3f(*map(float, jd['pivot'])); j.CreateLocalPos0Attr(pv); j.CreateLocalRot0Attr(q); j.CreateLocalPos1Attr(pv); j.CreateLocalRot1Attr(q); j.CreateAxisAttr('X')
    j.CreateLowerLimitAttr(float(min(0.0, jd['open_deg']) - 10)); j.CreateUpperLimitAttr(float(max(0.0, jd['open_deg']) + 10))
    dv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular'); dv.CreateTypeAttr('force'); dv.CreateStiffnessAttr(2.0); dv.CreateDampingAttr(0.05); dv.CreateTargetPositionAttr(0.0); drives[jd['name']] = dv
    j.GetPrim().CreateAttribute('sf:source:measured', Sdf.ValueTypeNames.String).Set(f"part outline (SAM3 instances in many views lifted to the mesh), parent, pivot (contact ring centre), axis ({jd['axis_from']}); captured pose = 0 deg")
    j.GetPrim().CreateAttribute('sf:source:prior', Sdf.ValueTypeNames.String).Set(f"'{jd['prior_type']}' from {jd['prior_source']}: range {jd['open_deg']:.0f} deg per joint, damping, friction {jd['friction']} Nm, mass {jd['mass_g']:.0f} g; opening direction (tip away from the base) and drive strength: general knowledge. Not observed")
st.GetRootLayer().Export(f'{a.out}/articulated.usda'); print(f'[parts-artic] {len(joints)} joints -> {a.out}/articulated.usda', flush=True)
app.close()
