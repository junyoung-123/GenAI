"""Interactive Isaac Sim asset from the observed object + marked priors, for objects with a hinged part and small parts:
  base / lid       : rigid bodies; collision from the fitted mesh (generated fake relief pressed flat), visuals = their own 3DGS (NuRec)
  hinge            : revolute joint on the MEASURED hinge axis (hinge_from_fit.py); range / holding from the prior
  flat faces       : photo-textured plates (flat_plates.py, plates_usd.py), the same step as for every object
  keys, buttons ...: small pressable parts on an up-facing plate (pressable.py, the same for every object)
Every joint carries custom attributes sf:source:* telling what is measured and what is a prior.
Then a check in Isaac: settle on a table, press one key with 2 N and release, close the lid by 30 deg, render.
Usage: ~/isaacsim/python.sh build_articulated.py <mesh_fit.glb> <hinge.json> <plates.json> <face.json | -> <reg.npz | -> <prior.json> <gs_base.usdz> <gs_lid.usdz> <out_dir> [object_pbr.glb: backing] [backing depth mm, 2]"""
import sys, os, json, math, numpy as np, cv2, trimesh
mesh_p, hinge_p, plates_p, face_p, reg_p, prior_p, gsb, gsl, out = sys.argv[1:10]; os.makedirs(out, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 1280, 'height': 720})
import omni.usd, omni.timeline, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf, Sdf, UsdLux, Vt, UsdShade
from omni.physx import get_physx_interface
Hj = json.load(open(hinge_p)); wl = np.load(hinge_p.replace('.json', '.npy')); Pr = json.load(open(prior_p))['parts']
import plates_usd, pressable
FP = None                                                                         # the up-facing plate the small parts sit on (flat_plates.py + face parts), if any
if face_p != '-' and os.path.exists(face_p): FP = next(q for q in json.load(open(plates_p))['plates'] if q['i'] == json.load(open(face_p))['plate'])
masks, labels = (np.load(reg_p)['masks'], np.load(reg_p)['labels']) if FP is not None and os.path.exists(reg_p) else (np.zeros((0, 1, 1), bool), np.array([]))
m = trimesh.load(mesh_p, force='mesh', process=False); V = m.vertices.copy(); F = m.faces
KH = {}
if FP is not None and len(masks):
    try: KH = pressable.heights(m, FP, masks, labels)
    except Exception as e_: print(f'[artic] item heights not measured: {e_}', flush=True)
    print(f'[artic] item heights above the plate, measured on the fitted mesh (mm): { {k: round(v * 1000, 2) for k, v in KH.items()} }', flush=True)
    WELL = pressable.wells(FP, masks, labels, Pr); V = pressable.press_collision(V, wl < 0.5, FP, WELL)   # collision: generated relief pressed flat, wells under the parts
lidf = wl[F].mean(1) >= 0.5
ctr = (V.min(0) + V.max(0)) / 2; bottom = V[:, 1].min()
TW = np.eye(4); TW[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; TW[:3, 3] = [-ctr[0], ctr[2], -bottom]   # AR (y up) -> Isaac (z up), lowest point on z = 0
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, '/World'); UsdPhysics.Scene.Define(st, '/World/physics').CreateGravityMagnitudeAttr(9.81)
tb = UsdGeom.Cube.Define(st, '/World/table'); tb.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.01)); tb.AddScaleOp().Set(Gf.Vec3d(0.6, 0.45, 0.01)); tb.CreateDisplayColorAttr([(0.8, 0.8, 0.8)]); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
dl = UsdLux.DomeLight.Define(st, '/World/dome'); dl.CreateIntensityAttr(1000)
import glob as _g; ENV = os.environ.get('SF_HDRI') or (sorted(_g.glob(os.path.join(os.environ['SF_ISAAC_ROOT'], 'extscache', 'omni.kit.widget.material_preview-*', 'data', 'photo_studio_01_4k.hdr'))) or [''])[-1]   # studio HDRI shipped with Isaac Sim
if os.path.exists(ENV): dl.CreateTextureFileAttr(ENV); dl.CreateTextureFormatAttr('latlong'); dl.GetPrim().CreateAttribute('sf:source:prior', Sdf.ValueTypeNames.String).Set('studio environment for reflections (not the capture room)')
root = UsdGeom.Xform.Define(st, '/World/object'); root.AddTransformOp().Set(Gf.Matrix4d(TW.T.tolist()))
def body(path, mass_kg):
    x = UsdGeom.Xform.Define(st, path); UsdPhysics.RigidBodyAPI.Apply(x.GetPrim()); UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(mass_kg); return x
def coll_mesh(path, verts, faces, approx):
    me = UsdGeom.Mesh.Define(st, path); me.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in verts])); me.CreateFaceVertexCountsAttr([3] * len(faces))
    me.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(faces).reshape(-1)]); UsdPhysics.CollisionAPI.Apply(me.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(me.GetPrim()).CreateApproximationAttr(approx)
    UsdGeom.Imageable(me).CreateVisibilityAttr('invisible'); return me
quat_x_to = pressable.quat_x_to
def sub(faces_sel):
    ff = F[faces_sel]; used = np.unique(ff); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used)); return V[used], remap[ff]
PANEL = next((k for k, v in Pr.items() if v.get('joint') == 'revolute'), None)   # the hinged panel's prior (VLM): the revolute part type
PP = Pr.get(PANEL, {'source': 'general knowledge (no VLM answer)'}); mass_lid = PP.get('mass_g', 450) / 1000
b = body('/World/object/base', 1.5 - mass_lid); coll_mesh('/World/object/base/collision', *sub(~lidf), 'none')   # exact triangle mesh (keeps the key wells)
UsdPhysics.RigidBodyAPI(b.GetPrim()).CreateKinematicEnabledAttr(True)         # the object stands on its table (fixed base); triangle meshes need a static/kinematic body
UsdGeom.Xform.Define(st, '/World/object/base/visual').GetPrim().GetReferences().AddReference(os.path.abspath(gsb))
BK = sys.argv[10] if len(sys.argv) > 10 and os.path.exists(sys.argv[10]) else ''   # photo-baked mesh behind the Gaussians (replaces the one-colour solids)
BK_MM = float(sys.argv[11]) if len(sys.argv) > 11 else 2.0                       # backing depth: behind the deepest Gaussian (anchor tolerance x 2)

l = body('/World/object/lid', mass_lid); coll_mesh('/World/object/lid/collision', *sub(lidf), 'convexDecomposition')
UsdGeom.Xform.Define(st, '/World/object/lid/visual').GetPrim().GetReferences().AddReference(os.path.abspath(gsl))
UsdPhysics.FilteredPairsAPI.Apply(l.GetPrim()).CreateFilteredPairsRel().AddTarget('/World/object/base')
if BK:                                                                              # behind the Gaussians: the photo-baked mesh of base and panel, 1 mm inside the
    from scipy.spatial import cKDTree                                              # surface, so sparse Gaussians show the part's own colour, not its far side
    gk = list(trimesh.load(BK).geometry.values())[0]; PV, PF, UV = np.asarray(gk.vertices), np.asarray(gk.faces), np.asarray(gk.visual.uv)
    PN = trimesh.Trimesh(PV, PF, process=False).vertex_normals; pw = wl[cKDTree(V).query(PV)[1]]; plid = pw[PF].mean(1) >= 0.5
    gk.visual.material.baseColorTexture.save(f'{out}/backing_texture.png')
    bmt_ = UsdShade.Material.Define(st, '/World/object/backing_material'); bsf = UsdShade.Shader.Define(st, '/World/object/backing_material/pbr'); bsf.CreateIdAttr('UsdPreviewSurface')
    bsf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8); bsf.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1); bsf.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0));   # photo-baked: reflections are in the texture (no grey sheen on dark bodies)
    btx_ = UsdShade.Shader.Define(st, '/World/object/backing_material/tex'); btx_.CreateIdAttr('UsdUVTexture')
    btx_.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(f'{out}/backing_texture.png')); btx_.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    brd_ = UsdShade.Shader.Define(st, '/World/object/backing_material/st'); brd_.CreateIdAttr('UsdPrimvarReader_float2'); brd_.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st'); brd_.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    btx_.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(brd_.ConnectableAPI(), 'result'); btx_.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    bsf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(btx_.ConnectableAPI(), 'rgb'); bmt_.CreateSurfaceOutput().ConnectToSource(bsf.ConnectableAPI(), 'surface')
    PL_ = json.load(open(plates_p)); PL_ = PL_['plates'] if isinstance(PL_, dict) else PL_; rim = np.zeros(len(PF), bool); rim_col = {}
    fc_ = PV[PF].mean(1); fn_ = np.cross(PV[PF[:, 1]] - PV[PF[:, 0]], PV[PF[:, 2]] - PV[PF[:, 0]]); fn_ /= np.linalg.norm(fn_, axis=1, keepdims=True) + 1e-12
    for q in PL_:                                                                   # THIN body (lid, panel) with a plain face drawn in its measured colour: its rim
        if not (q.get('thin_body') and q.get('colour')): continue                   # (the side walls, seen only at grazing angles: their baked photo texture comes
        c0, e1, e2, n_ = (np.array(q[k]) for k in ('origin', 'e1', 'e2', 'n')); ext = np.array(q['size']) * q['mm'] / 1000   # out streaked) in that colour too
        d_ = (fc_ - c0) @ n_; u_ = (fc_ - c0) @ e1; v_ = (fc_ - c0) @ e2; on = (plid if q['body'] != 'base' else ~plid)
        r_ = on & (np.abs(fn_ @ n_) < 0.6) & (d_ > -0.016) & (d_ < 0.004) & (u_ > -0.012) & (u_ < ext[0] + 0.012) & (v_ > -0.012) & (v_ < ext[1] + 0.012)
        rim |= r_; rim_col[q['body']] = q['colour']
        print(f"[artic] rim of the thin {q['body']}: {int(r_.sum())} backing faces in the colour of plate {q['i']} {np.round(q['colour'], 3).tolist()} (baked rim texture was streaked)", flush=True)
    for path_, sel_ in (('/World/object/base/rim', ~plid & rim), ('/World/object/lid/rim', plid & rim)):
        if not sel_.any(): continue
        col_ = rim_col.get('base' if 'base' in path_ else next((k for k in rim_col if k != 'base'), ''), [0.5, 0.5, 0.5])
        ff = PF[sel_]; used = np.unique(ff); rm = -np.ones(len(PV), int); rm[used] = np.arange(len(used)); me = UsdGeom.Mesh.Define(st, path_); P_ = PV[used] - PN[used] * BK_MM / 1000
        me.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in P_])); me.CreateFaceVertexCountsAttr([3] * len(ff)); me.CreateFaceVertexIndicesAttr([int(i) for i in rm[ff].ravel()])
        me.CreateSubdivisionSchemeAttr('none'); me.CreateDoubleSidedAttr(True)
        rmt_ = UsdShade.Material.Define(st, path_ + '_material'); rsf = UsdShade.Shader.Define(st, path_ + '_material/pbr'); rsf.CreateIdAttr('UsdPreviewSurface')
        rsf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, col_))); rsf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.6)
        rmt_.CreateSurfaceOutput().ConnectToSource(rsf.ConnectableAPI(), 'surface'); UsdShade.MaterialBindingAPI.Apply(me.GetPrim()).Bind(rmt_)
    for path_, sel_ in (('/World/object/base/backing', ~plid & ~rim), ('/World/object/lid/backing', plid & ~rim)):
        ff = PF[sel_]; used = np.unique(ff); rm = -np.ones(len(PV), int); rm[used] = np.arange(len(used)); me = UsdGeom.Mesh.Define(st, path_); P_ = PV[used] - PN[used] * BK_MM / 1000
        me.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in P_])); me.CreateFaceVertexCountsAttr([3] * len(ff)); me.CreateFaceVertexIndicesAttr([int(i) for i in rm[ff].ravel()])
        me.CreateSubdivisionSchemeAttr('none'); me.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(me).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in UV[used]]))
        UsdShade.MaterialBindingAPI.Apply(me.GetPrim()).Bind(bmt_)
        me.GetPrim().CreateAttribute('sf:source:measured', Sdf.ValueTypeNames.String).Set(f'backing behind the Gaussians: fitted mesh, texture from the Gaussians in front of it, {BK_MM} mm inside')
    print(f'[artic] photo-baked mesh {BK_MM} mm inside the Gaussians (base, panel)', flush=True)
hp, ha = np.array(Hj['hinge_point']), np.array(Hj['hinge_axis']); lo, hi = PP.get('limit_deg', [0, 135]); lo = max(float(lo), 0.0); ang0 = Hj['opening_deg']   # 0 deg = panel lying on the base: it cannot close further
j = UsdPhysics.RevoluteJoint.Define(st, '/World/object/hinge'); j.CreateBody0Rel().SetTargets(['/World/object/base']); j.CreateBody1Rel().SetTargets(['/World/object/lid'])
q = quat_x_to(ha); j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, hp))); j.CreateLocalRot0Attr(q); j.CreateLocalPos1Attr(Gf.Vec3f(*map(float, hp))); j.CreateLocalRot1Attr(q); j.CreateAxisAttr('X')
j.CreateLowerLimitAttr(float(lo - ang0)); j.CreateUpperLimitAttr(float(hi - ang0))
dv = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular'); dv.CreateTypeAttr('force'); dv.CreateStiffnessAttr(0.25); dv.CreateDampingAttr(0.05); dv.CreateTargetPositionAttr(0.0)   # friction hinge: holds the pose
for k_, v_ in (('measured', 'hinge axis, hinge point, current opening angle'), ('prior', f"range {lo}-{hi} deg, holding (as a stiff drive), lid mass; {PP['source']}")): j.GetPrim().CreateAttribute(f'sf:source:{k_}', Sdf.ValueTypeNames.String).Set(v_)
LOOKS = '/World/object/looks'; BODY = {'base': '/World/object/base', 'panel': '/World/object/lid'}
plates_usd.add_plates(st, plates_p, lambda nm: BODY.get(nm), out, LOOKS, wells={FP['i']: WELL} if FP is not None and len(masks) else None)
keys = []
if FP is not None and len(masks):
    PMT = UsdShade.Material.Get(st, f"{LOOKS}/plate_{FP['i']}") if plates_usd.drawn(plates_p, FP['i']) else plates_usd.material(st, f"{LOOKS}/parts_{FP['i']}", FP['texture'], out)   # plate not drawn: the parts alone (lit; dome from artic_colour_check over the parts)
    keys = pressable.add_parts(st, FP, masks, labels, Pr, KH, '/World/object', '/World/object/base', ['/World/object/lid'], body, coll_mesh,
                               lambda path, Vv, Ff, uv: plates_usd.mesh(st, path, Vv, Ff, uv, PMT, 'texture of the plate it sits on'), log=lambda x: print(x, flush=True))   # plates not drawn: the parts' look stays in the Gaussians
st.GetRootLayer().Export(f'{out}/articulated.usda'); print(f'[artic] {len(keys)} moving parts + lid hinge -> {out}/articulated.usda', flush=True)
# ---- check
for _ in range(10): app.update()
cam = UsdGeom.Camera.Define(st, '/World/cam'); cam.CreateFocalLengthAttr(24); cam.CreateHorizontalApertureAttr(20.955)
eye = Gf.Vec3d(0.0, -0.75, 0.55); M_ = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0, 0, 0.06), Gf.Vec3d(0, 0, 1)).GetInverse(); cam.AddTransformOp().Set(M_)
rp = rep.create.render_product('/World/cam', (1280, 720))
def shot(name):
    w = rep.WriterRegistry.get('BasicWriter'); w.initialize(output_dir=os.path.abspath(f'{out}/{name}'), rgb=True); w.attach([rp])
    for _ in range(10): app.update()
    rep.orchestrator.step(rt_subframes=8); rep.orchestrator.wait_until_complete(); w.detach()
def pos(path): return np.array(UsdGeom.Xformable(st.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
tl = omni.timeline.get_timeline_interface(); tl.play()
for _ in range(120): app.update()
shot('settled'); tl.play(); res = {}                                       # replicator's step stops the timeline: resume
for _ in range(30): app.update()
if keys:                                                                        # press test: the most common pressable part
    _lab = max({k[1] for k in keys}, key=lambda l: sum(k[1] == l for k in keys)); kp, klab, kc = next(k for k in keys if k[1] == _lab); rel = lambda: (pos(kp) - pos('/World/object/base'))[2]; z0 = rel(); ph = get_physx_interface()   # key travel relative to the base   # the most common pressable part
    cw = TW[:3, :3] @ kc + TW[:3, 3]
    fa = PhysxSchema.PhysxForceAPI.Apply(st.GetPrimAtPath(kp)); fa.CreateWorldFrameEnabledAttr(True); fa.CreateForceAttr(Gf.Vec3f(0, 0, -2.0))   # a 2 N finger press
    for t in range(60): app.update()
    zp = rel(); fa.GetForceAttr().Set(Gf.Vec3f(0, 0, 0))                     # release
    for _ in range(60): app.update()
    zr = rel(); res['part_press_mm'] = round((z0 - zp) * 1000, 2); res['part_return_mm'] = round((z0 - zr) * 1000, 2); res['base_z_mm'] = round(pos('/World/object/base')[2] * 1000, 2)
else: print('[artic] no pressable parts (VLM): press test skipped', flush=True)
lidp = '/World/object/lid'; hj = UsdPhysics.DriveAPI.Get(st.GetPrimAtPath('/World/object/hinge'), 'angular')
r0 = np.array(UsdGeom.Xformable(st.GetPrimAtPath(lidp)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractRotationMatrix())
hj.GetTargetPositionAttr().Set(-30.0); hj.GetStiffnessAttr().Set(5.0)
for _ in range(240): app.update()
r1 = np.array(UsdGeom.Xformable(st.GetPrimAtPath(lidp)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractRotationMatrix())
res['lid_rotated_deg'] = round(math.degrees(math.acos(np.clip((np.trace(r0.T @ r1) - 1) / 2, -1, 1))), 1)
shot('lid_closed30'); tl.pause(); print('[artic] check', res, flush=True); json.dump(res, open(f'{out}/check.json', 'w')); app.close()
