"""A scene of several pipeline assets simulated together in Isaac Sim (any assets, any layout): each object as its pipeline made it,
read from its work dir (the same material, size and mass as its own demo), placed by a layout file, then let go: they settle onto
and into each other (a comforter drapes over the mattress, a pillow sinks into it, a lamp stands on its table).
  volume deformable (sf_deform.sh, volume kind):  <wd>/deform/shape/shape.npz + deform/prior.json
  thick / thin sheet (sf_deform.sh, sheet kind):  <wd>/deform/sheet/sheet.npz (+ sheet.glb texture) + deform/prior.json (calibrated bend)
  rigid (sf_object.sh, one photo):                 <wd>/shape/shape.npz + isaac_photo/rigid.json (mass, centre of mass)
Furniture the photos did not show (a bed base, a headboard, a side table) are plain boxes of general sizes given in the layout (marked).
Layout (JSON): {"furniture": [{"id", "size_m": [x, y, z] (a number, or "fit:<id>[+margin]": that one's extent), "pos_m": [x, y] |
  "beside": <id>, "side": "+x|-x|+y|-y", "gap_m", "align": "+x|-x|+y|-y" (flush with that end of the other), "color"}],
  "objects": [{"id", "wd", "on": <furniture or object id> | "beside", "side", "gap_m", "align" (on the floor, as furniture), "at": [u, v] (-1..1 over the support's top), "turn_deg" | "face": "+x|-x|+y|-y" (its front, the side the photo saw, turned that way), "drop_m", "above": [ids] (start above these too)}]}
Writes <out>/scene.usda (before), scene.mp4 (two cameras), scene_final.jpg, scene.json
Usage: ~/isaacsim/python.sh scene_compose.py <layout.json> <out dir> [--seconds 4] [--size 720] [--pt 0]"""
import os, sys, json, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('layout'); ap.add_argument('out'); ap.add_argument('--seconds', type=float, default=4.0); ap.add_argument('--fps', type=int, default=30)
ap.add_argument('--size', type=int, default=720); ap.add_argument('--hz', type=int, default=480); ap.add_argument('--dome', type=float, default=1500); ap.add_argument('--pt', type=int, default=32, help='path-traced samples per pixel (light from all round: shadows in recesses); 0: real-time RTX'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); LD = os.path.dirname(os.path.abspath(a.layout)); LAY = json.load(open(a.layout))
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': a.size, 'height': a.size, 'extra_args': ['--/persistent/physics/enableDeformableBeta=true']})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep, cv2, trimesh, torch, shutil
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdLux, Sdf, Gf, Vt, PhysxSchema
from omni.physx.scripts import deformableUtils, physicsUtils
import omni.physics.tensors as tensors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import thick_render as TR
s = carb.settings.get_settings(); s.set('/physics/suppressReadback', True)                # every deformable through the GPU tensor views; drawn meshes set here
if a.pt: s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', True)
TW = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                                 # asset frame (y up) -> world (z up)
def Rz(d): c, s_ = np.cos(np.radians(d)), np.sin(np.radians(d)); return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
# --- the assets, each at rest in its own frame: centred, standing on z = 0 (as in its own demo) ---------------------------------------
def load(o):
    wd = os.path.join(LD, o['wd']); D = f'{wd}/deform'
    if os.path.exists(f'{D}/shape/shape.npz'):                                           # volume deformable (or a hollow shell)
        S = np.load(f'{D}/shape/shape.npz'); V = S['V']; ext = np.ptp(V, 0)
        lay = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float) if ext[2] < min(ext[0], ext[1]) else np.eye(3)   # same rule as soft_demo.py
        mat = json.load(open(f'{D}/prior.json'))['material']; kind = 'shell' if mat.get('shell') else 'volume'
        if 'Vc' not in S.files: raise SystemExit(f'[scene] {wd}: shape.npz has no closed surface (Vc, Fc): made by soft_shape.py since 12-11, run the pipeline again')
        return dict(kind=kind, V=V @ lay.T @ TW.T, F=S['F'], UV=S['UV'], Vc=S['Vc'] @ lay.T @ TW.T, Fc=S['Fc'], tex=f'{D}/shape/shape_tex.png', mat=mat, vol=float(S['volume']) if 'volume' in S.files else None)
    if os.path.exists(f'{D}/sheet/sheet.npz'):                                           # sheet (paper ... comforter): flat
        S = np.load(f'{D}/sheet/sheet.npz'); tex = f'{a.out}/{o["id"]}_tex.png'
        cv2.imwrite(tex, np.array(trimesh.load(f'{D}/sheet/sheet.glb', force='mesh').visual.material.baseColorTexture.convert('RGB'))[..., ::-1])
        mat_ = json.load(open(f'{D}/prior.json'))['material']
        return dict(kind='sheet', V=S['V'] @ TW.T, F=S['F'], UV=S['UV'], tex=tex, mat=mat_, tv=TR.quilt_thickness(S['UV'], f'{D}/sheet', mat_['thickness_m']))   # quilted: puffed cells
    if os.path.exists(f'{wd}/isaac_photo/rigid.json'):                                   # rigid (one photo)
        S = np.load(f'{wd}/shape/shape.npz'); R = json.load(open(f'{wd}/isaac_photo/rigid.json'))
        V = S['V'] @ TW.T; V -= [(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2, V[:, 2].min()]   # photo_rigid.py's frame (its centre of mass is in it)
        return dict(kind='rigid', V=V, F=S['F'], UV=S['UV'], tex=f'{wd}/shape/shape_tex.png', mass=R['mass_kg'], com=np.array(R['centre_of_mass_mm']) / 1000)
    raise SystemExit(f'[scene] {wd}: no pipeline asset found')
OBJ = {}
for o in LAY['objects']:
    if 'face' in o:                                                                      # its front: the side its photo saw (the AI shape's front view, +z of the
        o['turn_deg'] = {'+x': 0, '+y': 90, '-x': 180, '-y': 270}[o['face']] + 90           # asset = -y here, soft_shape.py / photo_rigid.py) turned that way
    A = load(o); V = A['V'] @ Rz(o.get('turn_deg', 0)).T; c_ = np.r_[(V.min(0)[:2] + V.max(0)[:2]) / 2, V.min(0)[2]]
    if A['kind'] == 'rigid': A['com'] = A['com'] @ Rz(o.get('turn_deg', 0)).T - c_      # turned with it, then the same shift
    if 'Vc' in A: A['Vc'] = A['Vc'] @ Rz(o.get('turn_deg', 0)).T - c_
    A['V'] = V - c_; A['o'] = o; OBJ[o['id']] = A
# --- furniture boxes (general sizes, marked) and placement ----------------------------------------------------------------------------
BOX = {}                                                                                 # id -> (min, max)
def ext_of(id_, ax): return float(np.ptp(OBJ[id_]['V'][:, ax])) if id_ in OBJ else float(BOX[id_][1][ax] - BOX[id_][0][ax])
def size(v, ax):
    if isinstance(v, (int, float)): return float(v)
    nm, _, mg = v[4:].partition('+'); return ext_of(nm, ax) + float(mg or 0)
for f in LAY.get('furniture', []):
    sz = np.array([size(v, i) for i, v in enumerate(f['size_m'])]); lo = np.zeros(3)
    if 'beside' in f:
        b0, b1 = BOX[f['beside']]; ax = 'xyz'.index(f['side'][1]); sg = 1 if f['side'][0] == '+' else -1; g = f.get('gap_m', 0)
        lo[:2] = (b0[:2] + b1[:2]) / 2 - sz[:2] / 2; lo[ax] = (b1[ax] + g) if sg > 0 else (b0[ax] - g - sz[ax])
        if 'align' in f: ax2 = 'xyz'.index(f['align'][1]); lo[ax2] = (b1[ax2] - sz[ax2]) if f['align'][0] == '+' else b0[ax2]
    else: lo[:2] = np.array(f.get('pos_m', [0, 0])) - sz[:2] / 2
    BOX[f['id']] = (lo, lo + sz)
PLACED = {}                                                                              # id -> (min, max) at its start
for id_, A in OBJ.items():
    o = A['o']
    if 'beside' in o:                                                                    # an object standing on the floor beside another (a nightstand by the bed): as furniture
        b0, b1 = BOX[o['beside']] if o['beside'] in BOX else PLACED[o['beside']]; sz = np.ptp(A['V'], 0); ax = 'xyz'.index(o['side'][1]); sg = 1 if o['side'][0] == '+' else -1; g = o.get('gap_m', 0)
        lo = np.zeros(3); lo[:2] = (b0[:2] + b1[:2]) / 2 - sz[:2] / 2; lo[ax] = (b1[ax] + g) if sg > 0 else (b0[ax] - g - sz[ax])
        if 'align' in o: ax2 = 'xyz'.index(o['align'][1]); lo[ax2] = (b1[ax2] - sz[ax2]) if o['align'][0] == '+' else b0[ax2]
        x, y = lo[:2] + sz[:2] / 2; z = o.get('drop_m', 0.002); sup = 'floor'
        A['V'] = A['V'] + [x, y, z]; PLACED[id_] = (A['V'].min(0), A['V'].max(0))
        print(f'[scene] {id_}: {A["kind"]}, {np.round(sz * 1000).astype(int).tolist()} mm, on the floor {o["side"]} of {o["beside"]} at {np.round([x, y, z], 3).tolist()}', flush=True); continue
    sup = o['on']; b0, b1 = BOX[sup] if sup in BOX else PLACED[sup]; u, v = o.get('at', [0, 0])
    x = (b0[0] + b1[0]) / 2 + u * (b1[0] - b0[0]) / 2; y = (b0[1] + b1[1]) / 2 + v * (b1[1] - b0[1]) / 2
    z = max([b1[2]] + [PLACED[i][1][2] + (OBJ[i]['mat'].get('thickness_m', 0) if OBJ[i]['kind'] == 'sheet' else 0) for i in o.get('above', [])]) + o.get('drop_m', 0.01)
    A['V'] = A['V'] + [x, y, z]; PLACED[id_] = (A['V'].min(0), A['V'].max(0))
    if 'Vc' in A: A['Vc'] = A['Vc'] + [x, y, z]
    print(f'[scene] {id_}: {A["kind"]}, {np.round(np.ptp(A["V"], 0) * 1000).astype(int).tolist()} mm, on {sup} at {np.round([x, y, z], 3).tolist()}', flush=True)
# --- stage ------------------------------------------------------------------------------------------------------------------------------
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, '/World'); st.SetDefaultPrim(st.GetPrimAtPath('/World'))
scene = UsdPhysics.Scene.Define(st, '/World/physicsScene'); scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()); px.CreateEnableGPUDynamicsAttr(True); px.CreateBroadphaseTypeAttr('GPU'); px.GetTimeStepsPerSecondAttr().Set(a.hz)
for k_, v_ in (('gpuMaxDeformableSurfaceContacts', 8 * 1048576), ('gpuMaxSoftBodyContacts', 2 * 1048576), ('gpuCollisionStackSize', 256 * 1048576)):
    scene.GetPrim().CreateAttribute(f'physxScene:{k_}', Sdf.ValueTypeNames.UInt).Set(v_)    # several deformables touching each other (a comforter over a mattress and pillows)
dome = UsdLux.DomeLight.Define(st, '/World/dome'); dome.CreateIntensityAttr(a.dome)
hdr = os.path.expanduser('~/isaacsim/') + 'extscache/omni.kit.widget.material_preview-1.0.16/data/photo_studio_01_4k.hdr'
if os.path.exists(hdr): dome.CreateTextureFileAttr(hdr)
def box(path, lo, hi, col):
    b = UsdGeom.Cube.Define(st, path); b.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(b).SetScale(Gf.Vec3f(*map(float, hi - lo))); UsdGeom.XformCommonAPI(b).SetTranslate(Gf.Vec3d(*map(float, (lo + hi) / 2)))
    b.CreateDisplayColorAttr([Gf.Vec3f(*col)]); UsdPhysics.CollisionAPI.Apply(b.GetPrim()); return b
allx = np.array([v for b in BOX.values() for v in b]); span = float(np.ptp(allx[:, :2], 0).max())
box('/World/floor', np.r_[allx[:, :2].min(0) - span, -0.02], np.r_[allx[:, :2].max(0) + span, 0.0], (0.62, 0.55, 0.47))
for f in LAY.get('furniture', []): box(f'/World/{f["id"]}', *BOX[f['id']], tuple(f.get('color', (0.4, 0.3, 0.22))))
def textured(path, V, F, UV, tex, rough=0.7):
    m = UsdGeom.Mesh.Define(st, path); m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype(np.float32))); m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(F).ravel().tolist())); m.CreateSubdivisionSchemeAttr('none'); m.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
    lk = path.replace('/', '_'); mt = UsdShade.Material.Define(st, f'/World/Looks/{lk}'); sh = UsdShade.Shader.Define(st, f'/World/Looks/{lk}/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
    tx = UsdShade.Shader.Define(st, f'/World/Looks/{lk}/tex'); tx.CreateIdAttr('UsdUVTexture'); tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(tex))
    rd = UsdShade.Shader.Define(st, f'/World/Looks/{lk}/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb'); sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
    mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface'); UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mt); return m, mt
for id_, A in OBJ.items():
    p = f'/World/{id_}'; root = UsdGeom.Xform.Define(st, p); mat = A.get('mat', {})
    if A['kind'] == 'volume':                                                            # cooked from a closed surface; the textured AI shape drawn beside, following the nodes
        Vc, Fc = A['Vc'], A['Fc']; cook = UsdGeom.Mesh.Define(st, f'{p}/mesh')
        cook.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vc.astype(np.float32))); cook.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(Fc))); cook.CreateFaceVertexIndicesAttr(Vt.IntArray(Fc.ravel().tolist())); cook.CreatePurposeAttr('guide')
        A['mesh'], mt = textured(f'/World/{id_}_look', A['V'], A['F'], A['UV'], A['tex']); print(f'[scene] {id_}: cooked from a closed surface ({len(Fc)} triangles)', flush=True)
    else: A['mesh'], mt = textured(f'{p}/mesh', A['V'], A['F'], A['UV'], A['tex'])
    if A['kind'] == 'rigid':
        rp = root.GetPrim(); UsdPhysics.RigidBodyAPI.Apply(rp); ma = UsdPhysics.MassAPI.Apply(rp); ma.CreateMassAttr(A['mass'])
        ma.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, A['com'] + [(A['V'].min(0)[0] + A['V'].max(0)[0]) / 2, (A['V'].min(0)[1] + A['V'].max(0)[1]) / 2, A['V'].min(0)[2]])))
        UsdPhysics.CollisionAPI.Apply(A['mesh'].GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(A['mesh'].GetPrim()).CreateApproximationAttr('convexDecomposition')
        continue
    if A['kind'] == 'volume':
        deformableUtils.create_auto_volume_deformable_hierarchy(st, root_prim_path=p, simulation_tetmesh_path=f'{p}/simMesh', collision_tetmesh_path=f'{p}/collMesh', cooking_src_mesh_path=f'{p}/mesh',
                                                                simulation_hex_mesh_enabled=True, cooking_src_simplification_enabled=True, set_visibility_with_guide_purpose=True)
        rp = root.GetPrim(); L_ = float(np.ptp(A['V'], 0).max()); A['hex'] = int(np.clip(np.ceil(L_ / 0.06), 16, 40))   # cells <= 6 cm (16-40 along the longest side)
        rp.CreateAttribute('physxDeformableBody:resolution', Sdf.ValueTypeNames.UInt).Set(A['hex'])
        cm_ = st.GetPrimAtPath(f'{p}/collMesh')                                          # contact distance around it, so a falling sheet's nodes are caught before they get inside
        if cm_: cm_.ApplyAPI(PhysxSchema.PhysxCollisionAPI); PhysxSchema.PhysxCollisionAPI(cm_).GetRestOffsetAttr().Set(0.004); PhysxSchema.PhysxCollisionAPI(cm_).GetContactOffsetAttr().Set(0.02)
        for k_, v_ in (('selfCollision', True), ('solverPositionIterationCount', int(mat.get('solver_iters', 32)))):
            at = rp.GetAttribute(f'physxDeformableBody:{k_}'); at.Set(v_) if at else None
        vol = A['vol'] or abs(trimesh.Trimesh(A['V'], A['F'], process=False).volume); dens = mat['mass_kg'] / vol if 'mass_kg' in mat else mat['density_kgm3']
        deformableUtils.add_deformable_material(st, f'/World/Looks/{id_}Physics', density=dens, youngs_modulus=mat['youngs'], poissons_ratio=mat['poisson'], dynamic_friction=mat['friction'], static_friction=mat['friction'])
        physicsUtils.add_physics_material_to_prim(st, rp, f'/World/Looks/{id_}Physics'); A['density'] = dens
    else:                                                                                # sheet or hollow shell: surface deformable
        deformableUtils.create_auto_surface_deformable_hierarchy(st, root_prim_path=p, simulation_mesh_path=f'{p}/simMesh', cooking_src_mesh_path=f'{p}/mesh',
                                                                 cooking_src_simplification_enabled=False, set_visibility_with_guide_purpose=True)
        rp = root.GetPrim(); rp.ApplyAPI('PhysxSurfaceDeformableBodyAPI')
        for k_, v_ in (('selfCollision', True), ('enableSpeculativeCCD', True), ('solverPositionIterationCount', int(mat.get('solver_iters', 32)))):
            at = rp.GetAttribute(f'physxDeformableBody:{k_}'); at.Set(v_) if at else None
        sm = st.GetPrimAtPath(f'{p}/simMesh'); off = max(0.001, mat['thickness_m'] / 2)
        if sm: sm.ApplyAPI(PhysxSchema.PhysxCollisionAPI); PhysxSchema.PhysxCollisionAPI(sm).GetRestOffsetAttr().Set(off); PhysxSchema.PhysxCollisionAPI(sm).GetContactOffsetAttr().Set(off + 0.005)   # (3 x a comforter's half loft: too many contacts)
        rp.CreateAttribute('physxDeformableBody:selfCollisionFilterDistance', Sdf.ValueTypeNames.Float).Set(float(2 * mat['thickness_m'] + 0.01))   # neighbours closer than its
        # thickness at rest never collide with each other (a 69 mm comforter on a 14 mm mesh: every node had dozens of self contacts, the buffer overflowed)
        dk = mat['density_kgm2'] if 'density_kgm2' in mat else mat['mass_kg'] / float(trimesh.Trimesh(A['V'], A['F'], process=False).area)
        deformableUtils.add_surface_deformable_material(st, f'/World/Looks/{id_}Physics', density=dk / mat['thickness_m'], dynamic_friction=mat['friction'], static_friction=mat['friction'],
                                                        surface_thickness=mat['thickness_m'], surface_stretch_stiffness=mat['stretch'], surface_shear_stiffness=mat['shear'], surface_bend_stiffness=mat['bend'], youngs_modulus=mat['stretch'])
        physicsUtils.add_physics_material_to_prim(st, rp, f'/World/Looks/{id_}Physics')
        if mat['thickness_m'] >= TR.THICK_MIN:                                           # drawn as a slab of its thickness
            F2 = TR.slab_topology(A['F'], len(A['V'])); A['slab'], _ = textured(f'/World/{id_}_look', TR.slab_points(A['V'], A['F'], A['tv']), F2, TR.uv2(A['UV']), A['tex'], 0.85)
            A['mesh'].CreateVisibilityAttr('invisible')
# --- actions: someone jumping on the bed (a foot block of a person's weight, dynamic; a body column drawn on it, not colliding) ---------------
ACT = []                                                                                 # someone jumping on the bed. A dynamic 60 kg body went into the mattress
FOLD = []                                                                                # turning a sheet back (a comforter pulled up from the foot of the bed): a hand
for c in LAY.get('actions', []):                                                         # (kinematic bar, not drawn) holds the edge from the start (a surface deformable takes
    if c.get('type') != 'fold': continue                                                 # no kinematic targets, speeds were undone within the frame; an attachment holds):
    Sh = OBJ[c['sheet']]; ax_ = 'xy'.index(c.get('edge', '+x')[1]); sg_ = 1.0 if c.get('edge', '+x')[0] == '+' else -1.0   # it lets the edge hang over the end while
    V_ = Sh['V']; e_ = float((V_[:, ax_] * sg_).max()); band_ = max(0.04, 3 * float(np.median(np.linalg.norm(V_[Sh['F'][:, 0]] - V_[Sh['F'][:, 1]], axis=1))))   # it settles,
    L_ = float(np.ptp(V_[:, ax_])); xf_ = e_ - float(c.get('frac', 0.55)) * L_; sup_ = c.get('over', Sh['o'].get('on'))   # then carries it on an arc to the mirror of the
    s0_, s1_ = PLACED[sup_]; lim_ = float((np.array(s0_ if sg_ > 0 else s1_)[ax_]) * sg_) + 0.25; end_ = max(2 * xf_ - e_, lim_)   # edge over the fold line (at most 25 cm short of
    tc_ = float(Sh['mat']['thickness_m']); top_s = float(s1_[2]); send_ = float((np.array(s1_ if sg_ > 0 else s0_)[ax_]) * sg_)   # the far end of what it lies on) and lets go
    hz_ = 2 * tc_ + 0.04                                                                 # the bend at the fold line left free (a thick sheet's fold radius)
    grab_ = np.nonzero(V_[:, ax_] * sg_ >= xf_ + hz_)[0]; over_ = max(0.0, e_ - send_)
    FOLD.append(dict(c=c, sheet=c['sheet'], ax=ax_, sg=sg_, grab=grab_, xf=xf_, hz=hz_, tc=tc_, ang=float(c.get('angle_deg', 160)),
                     t0=float(c.get('start_s', 1.6)), dur=float(c.get('dur_s', 1.6)), zh0=float(np.median(V_[np.abs(V_[:, ax_] * sg_ - xf_) < 0.05, 2])), P0=None, done=False))
    print(f'[scene] {c["id"]}: {c["sheet"]} turned back: the part past its fold line ({len(grab_)} nodes, {float(V_[grab_, ax_].ptp()) * 1000:.0f} mm; {over_ * 1000:.0f} mm of it hanging over the end of {sup_}) '
          f'straightened and turned over the line by hand to {c.get("angle_deg", 160)} deg, the bend ({hz_ * 1000:.0f} mm) free; '
          f'from {c.get("start_s", 1.6)} s for {c.get("dur_s", 1.6)} s fold line {xf_ * sg_:.2f} m, then let go to fall on (the nodes put on the path at every physics update: the 5.1 GPU path takes no kinematic sheet nodes, and a kinematic hand set from Python did not move in it; taking the edge alone crumpled it into a heap)', flush=True)
for c in LAY.get('actions', []):                                                         # (nodes of a few grams: the solver gives way), so the feet move on their path
    if c.get('type') == 'fold': continue
    if c.get('type') != 'jump': raise SystemExit(f'[scene] action type {c.get("type")}: only jump, fold')   # and the support's nodes under them are driven, as by a press: the
    sup = c['on']; Sp = OBJ[sup]                                                         # support as a spring k = E A / H (E: its material, A: under the feet), a landing from
    if Sp['kind'] != 'volume': raise SystemExit(f'[scene] jump: {sup} is not a volume')    # height h sinks d with m g (h + d) = k d^2 / 2, and comes back in half a period
    b0, b1 = PLACED[sup]; spots = [np.array([(b0[0] + b1[0]) / 2 + u * (b1[0] - b0[0]) / 2, (b0[1] + b1[1]) / 2 + v * (b1[1] - b0[1]) / 2]) for u, v in c.get('at', [[0, 0]])]
    ft = np.array(c.get('foot_m', [0.26, 0.30, 0.09])); p = f'/World/{c["id"]}'; m_ = float(c.get('mass_kg', 60)); h_ = float(c.get('height_m', 0.30)); g_ = 9.81
    H_ = float(np.ptp(Sp['V'][:, 2])); E_ = float(Sp['mat']['youngs']); A_ = float(ft[0] * ft[1]); import soft_fill as SFL   # the fill stiffens as it is squeezed (soft_fill.py)
    d_land = float(SFL.landing(m_, h_, E_, A_, H_)); d_st = float(SFL.depth(m_ * g_, E_, A_, H_))
    kN = 2 * m_ * g_ * (h_ + d_land) / d_land ** 2; tau = np.pi / np.sqrt(kN / m_)         # the landing: a spring that stores the same energy at that depth
    w_ = float(np.sqrt(SFL.stiff(d_st, E_, A_, H_) / m_))                                 # settling: its stiffness where it stands
    over = [i_ for i_, o_ in OBJ.items() if o_['kind'] == 'sheet' and o_['o'].get('on') == sup]   # a sheet over it (comforter): the feet stay its thickness above
    t_c = max([OBJ[i_]['mat']['thickness_m'] for i_ in over] + [0.0])
    jb = UsdGeom.Xform.Define(st, p); jb_t = jb.AddTranslateOp(); jb_t.Set(Gf.Vec3d(0.0, 60.0, 1.0)); UsdPhysics.RigidBodyAPI.Apply(jb.GetPrim()).CreateKinematicEnabledAttr(True)
    for k_, sy in enumerate((-1, 1)):                                                    # two feet: capsules along x (a box's edges caught the comforter and pulled it up)
        c_ = UsdGeom.Capsule.Define(st, f'{p}/foot{k_}'); c_.CreateRadiusAttr(float(ft[2] / 2)); c_.CreateHeightAttr(float(ft[0] - ft[2])); c_.CreateAxisAttr('X')
        c_.AddTranslateOp().Set(Gf.Vec3d(0, sy * float(ft[1]) / 4, float(ft[2] / 2))); c_.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.27, 0.32)]); UsdPhysics.CollisionAPI.Apply(c_.GetPrim())
    bh = float(c.get('body_m', 1.1)); bd = UsdGeom.Capsule.Define(st, f'{p}/body'); bd.CreateRadiusAttr(0.15); bd.CreateHeightAttr(bh); bd.CreateAxisAttr('Z')   # drawn only
    bd.AddTranslateOp().Set(Gf.Vec3d(0, 0, ft[2] + 0.15 + bh / 2)); bd.CreateDisplayColorAttr([Gf.Vec3f(0.30, 0.42, 0.62)])
    ACT.append(dict(c=c, sup=sup, xf=jb_t, spots=spots, h=h_, hops=int(c.get('hops', 5)), t0=float(c.get('start_s', 1.5)), ft=ft, m=m_, k=kN, w=w_, dl=d_land, ds=d_st, tau=tau, tc=t_c, over=over, H=H_, B0=None, top={}, hist=[]))
    print(f'[scene] {c["id"]}: jumping on {sup}, {m_:.0f} kg (a person: general weight), feet {np.round(ft * 100).astype(int).tolist()} cm, {c.get("hops", 5)} hops of {h_:.2f} m between {len(spots)} spots '
          f'from {c.get("start_s", 1.5)} s; {sup} as a spring {kN:.0f} N/m (E {Sp["mat"]["youngs"]:.0f} Pa, {H_ * 1000:.0f} mm): lands {d_land * 1000:.0f} mm deep in {tau:.2f} s, '
          f'{d_st * 1000:.0f} mm standing; feet {t_c * 1000:.0f} mm above it ({", ".join(over) or "nothing"} between)', flush=True)
st.Export(f'{a.out}/scene.usda')
# --- cameras: the whole layout from the +x corner (put the head of a bed at -x), and from the side ----------------------------------------------------------------
lo_all = np.min([b[0] for b in BOX.values()] + [P[0] for P in PLACED.values()], 0); hi_all = np.max([b[1] for b in BOX.values()] + [P[1] for P in PLACED.values()], 0)
C = (lo_all + hi_all) / 2; C[2] = 0.35 * hi_all[2]; R = float(np.linalg.norm(hi_all[:2] - lo_all[:2]))
def cam(name, eye, tgt):
    c_ = UsdGeom.Camera.Define(st, f'/World/{name}'); c_.CreateFocalLengthAttr(22); c_.CreateHorizontalApertureAttr(20.955); c_.CreateVerticalApertureAttr(20.955); c_.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    c_.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse()); return str(c_.GetPath())
cy_ = [(P[0][1] + P[1][1]) / 2 for P in PLACED.values()]; sy_ = 1.0 if np.mean(cy_) >= C[1] else -1.0   # corner view from the side
cams = [cam('camA', C + R * np.array([0.95, 0.75 * sy_, 0.75]), C), cam('camB', C + R * np.array([0.05, -1.05, 0.35]), C)]   # where things stand beside (a nightstand), the side view across
rps = [rep.create.render_product(p, (a.size, a.size)) for p in cams]; ann = [rep.AnnotatorRegistry.get_annotator('rgb') for _ in rps]
for an, rp_ in zip(ann, rps): an.attach([rp_])
for _ in range(10): app.update()
tl = omni.timeline.get_timeline_interface(); tl.play()
# --- tensor views; drawn meshes follow the simulation nodes (volume: the tet each vertex lies in; sheet: its own nodes) ------------------
for _ in range(30):
    app.update(); sv = tensors.create_simulation_view('torch'); sv.set_subspace_roots('/'); ok_ = True
    for id_, A in OBJ.items():
        if A['kind'] == 'rigid': continue
        A['view'] = sv.create_volume_deformable_body_view(f'/World/{id_}') if A['kind'] == 'volume' else sv.create_surface_deformable_body_view(f'/World/{id_}')
        try: ok_ = ok_ and A['view'] is not None and A['view'].count > 0
        except AttributeError: ok_ = False
    if ok_: break
from scipy.spatial import cKDTree
for id_, A in OBJ.items():
    if A['kind'] == 'rigid': continue
    N0 = A['view'].get_simulation_nodal_positions().detach().clone()[0]; Vt_ = torch.tensor(A['V'], dtype=torch.float32, device=N0.device)
    if A['kind'] == 'volume':
        tm_ = UsdGeom.TetMesh(st.GetPrimAtPath(f'/World/{id_}/simMesh')); TP = np.array(tm_.GetPointsAttr().Get(), float); TI = np.array(tm_.GetTetVertexIndicesAttr().Get(), int).reshape(-1, 4)
        N0[:len(TP)] = torch.tensor(TP, dtype=N0.dtype, device=N0.device); Vw = A['V']
        _, cand = cKDTree(TP[TI].mean(1)).query(Vw, k=min(24, len(TI))); T_ = TP[TI[cand]]
        Mx = np.stack([T_[..., 1, :] - T_[..., 0, :], T_[..., 2, :] - T_[..., 0, :], T_[..., 3, :] - T_[..., 0, :]], -1); okm = np.abs(np.linalg.det(Mx)) > 1e-15; Mx[~okm] = np.eye(3)
        b3 = np.linalg.solve(Mx, (Vw[:, None, :] - T_[..., 0, :])[..., None])[..., 0]; B = np.concatenate([1 - b3.sum(-1, keepdims=True), b3], -1)
        sc_ = np.where(okm, B.min(-1), -1e9); kb = sc_.argmax(1); Bb = np.clip(B[np.arange(len(Vw)), kb], 0, None); Bb /= Bb.sum(1, keepdims=True)
        A['nid'] = torch.tensor(TI[cand[np.arange(len(Vw)), kb]], device=N0.device); A['w'] = torch.tensor(Bb, dtype=torch.float32, device=N0.device)
        print(f'[scene] {id_}: {len(TP)} simulation nodes ({A["hex"]} hexahedra along it), {len(TI)} tets; density {A["density"]:.1f} kg/m3', flush=True)
    else:
        TP = np.array(UsdGeom.Mesh(st.GetPrimAtPath(f'/World/{id_}/simMesh')).GetPointsAttr().Get(), float)   # the cooked surface at rest (the view comes after a few steps)
        N0[:len(TP)] = torch.tensor(TP, dtype=N0.dtype, device=N0.device)
        d_, i_ = cKDTree(TP).query(A['V']); A['nid'] = torch.tensor(i_[:, None], device=N0.device); A['w'] = torch.ones((len(A['V']), 1), device=N0.device)
        print(f'[scene] {id_}: sheet, {len(N0)} simulation nodes (drawn vertices on them: {d_.max() * 1000:.1f} mm)', flush=True)
    A['N0'] = N0; A['Vt'] = Vt_
def draw(A):
    N = A['view'].get_simulation_nodal_positions().detach()[0]; P = (A['Vt'] + ((N[A['nid']] - A['N0'][A['nid']]) * A['w'][..., None]).sum(1)).cpu().numpy()
    A['mesh'].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
    if 'slab' in A: A['slab'].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(TR.slab_points(P, A['F'], A['tv']).astype(np.float32)))
    return P
def jump_path(J, t):                                                                    # feet: (x, y, depth into the support (> 0: pressing), height above its top)
    t -= J['t0']; g_ = 9.81
    if t < 0: return None
    vz = np.sqrt(2 * g_ * J['h']); T = 2 * vz / g_; t_in = vz / g_                       # comes down from h onto the first spot
    if t < t_in: s_ = J['spots'][0]; return s_, 0.0, J['h'] - g_ * t * t / 2
    t -= t_in
    for k_ in range(J['hops']):
        a_ = J['spots'][k_ % len(J['spots'])]; b_ = J['spots'][(k_ + 1) % len(J['spots'])]
        if t < J['tau']: return a_, J['dl'] * np.sin(np.pi * t / J['tau']), 0.0
        t -= J['tau']
        if t < T: u_ = t / T; return a_ + (b_ - a_) * u_, 0.0, vz * t - g_ * t * t / 2
        t -= T
    a_ = J['spots'][J['hops'] % len(J['spots'])]; z_ = J['w'] * 0.3; wd_ = J['w'] * np.sqrt(1 - 0.09); v0 = vz   # last landing: settles on the spring (0.3 of critical)
    d_ = J['ds'] * (1 - np.exp(-z_ * t) * (np.cos(wd_ * t) + z_ / wd_ * np.sin(wd_ * t))) + v0 / wd_ * np.exp(-z_ * t) * np.sin(wd_ * t)
    return a_, max(0.0, d_), 0.0
def kin_set(xf, pos): xf.Set(Gf.Vec3d(*map(float, pos)))                                 # a kinematic body moved by its USD pose (a tensor-view set_transforms of the feet
                                                                                         # threw the pillows at 90 m/s on the first landing)
def fold_act(t, dt):
    for Fd in FOLD:
        if Fd['done'] or t < Fd['t0']: continue
        Vw_ = OBJ[Fd['sheet']]['view']; Pn = Vw_.get_simulation_nodal_positions().detach().clone(); i0_ = torch.tensor([0], dtype=torch.int32, device=Pn.device)
        if Fd['P0'] is None:                                                             # the flap as it lies now (simulation nodes, by their rest place: not in the drawn
            R0_ = OBJ[Fd['sheet']]['N0'][:, Fd['ax']] * Fd['sg'] - Fd['xf']               # vertices' order); the hinge on the sheet's middle surface at the fold line
            Fd['gi'] = torch.nonzero(R0_ >= Fd['hz'])[:, 0]; Fd['rt'] = R0_[Fd['gi']].clone(); Fd['P0'] = Pn[0, Fd['gi']].clone()
            near_ = (Pn[0, :, Fd['ax']] * Fd['sg'] - Fd['xf']).abs() < 0.05; Fd['zh'] = float(Pn[0, near_, 2].median()) if near_.any() else float(Pn[0, :, 2].median())
        if Fd['dur'] <= 0:                                                               # laid turned back once, before it settles (a hotel turn-down): the part past the
            rho_ = max((Fd['tc'] + 0.005) / 2, float(Fd['c'].get('fold_radius_m', 0.12))); R_ = OBJ[Fd['sheet']]['N0'][:, Fd['ax']] * Fd['sg'] - Fd['xf']   # fold line round a half circle of the layers' spacing, then
            on_ = R_ > 0; Q_ = Pn[0].clone(); ph_ = (R_ / rho_).clamp(max=np.pi)                            # lying on the sheet; at rest flat (no self contact between
            Q_[on_, Fd['ax']] = Fd['sg'] * (Fd['xf'] + torch.where(R_ <= np.pi * rho_, rho_ * torch.sin(ph_), -(R_ - np.pi * rho_)))[on_]   # its layers filtered)
            Q_[on_, 2] = (Fd['zh0'] + torch.where(R_ <= np.pi * rho_, rho_ * (1 - torch.cos(ph_)), torch.full_like(R_, 2 * rho_)))[on_]
            Pn[0] = Q_; Vw_.set_simulation_nodal_positions(Pn, i0_); Vw_.set_simulation_nodal_velocities(torch.zeros_like(Pn), i0_); Fd['done'] = True
            print(f'[scene] {Fd["c"]["id"]}: laid turned back at the start ({int(on_.sum())} nodes over the fold line, a round fold of {rho_ * 1000:.0f} mm radius, the flap let fall onto it; a tight fold sprang open, driving it over by hand blew the solver up)', flush=True); continue
        u_ = (t - Fd['t0']) / Fd['dur']
        if u_ >= 1.0: Fd['done'] = True; continue                                         # let go: it falls the last bit onto what is under it
        def ss(u): u = min(1.0, max(0.0, u)); return u * u * (3 - 2 * u)
        def pose(u):                                                                     # straightened (first quarter), then turned over the line
            th_ = np.radians(Fd['ang']) * ss((u - 0.15) / 0.85); b_ = ss(u / 0.25); q_ = Fd['P0'].clone()
            q_[:, Fd['ax']] = Fd['xf'] * Fd['sg'] + Fd['sg'] * Fd['rt'] * float(np.cos(th_)); q_[:, 2] = Fd['zh'] + Fd['rt'] * float(np.sin(th_)) + Fd['tc'] * (1 - float(np.cos(th_))) / 2
            return Fd['P0'] * (1 - b_) + q_ * b_
        gi_ = Fd['gi']; q_ = pose(u_); qn_ = pose(u_ + dt / Fd['dur'])
        Pn[0, gi_] = q_; Vw_.set_simulation_nodal_positions(Pn, i0_)
        vr_ = Vw_.get_simulation_nodal_velocities().detach().clone(); vr_[0, gi_] = (qn_ - q_) / dt; Vw_.set_simulation_nodal_velocities(vr_, i0_)
def act(t):
    for J in ACT:
        Sv = OBJ[J['sup']]['view']; q_ = jump_path(J, t)
        if q_ is None: continue
        if J['B0'] is None: J['B0'] = Sv.get_simulation_nodal_positions().detach()[0].clone(); J['zb'] = float(J['B0'][torch.isfinite(J['B0']).all(1), 2].min())
        B0 = J['B0']; xy_, d_, z_ = q_; key = tuple(np.round(xy_, 3))
        mk_ = ((B0[:, 0] - float(xy_[0])).abs() < J['ft'][0] / 2) & ((B0[:, 1] - float(xy_[1])).abs() < J['ft'][1] / 2) & torch.isfinite(B0).all(1)
        top_ = float(B0[mk_, 2].max()) if mk_.any() else float(PLACED[J['sup']][1][2])
        tc_ = J['top'].get(key) if d_ > 0 else None                                     # a sheet under the feet now (the comforter, turned back: two layers): the feet
        if tc_ is None:                                                                  # stand on its top layer (its nodes under the feet: the highest, + half its
            tc_ = 0.0                                                                    # thickness), measured as a foot lands there and kept while it presses
            for i_ in J['over']:
                Pn_ = OBJ[i_]['view'].get_simulation_nodal_positions().detach()[0]
                in_ = ((Pn_[:, 0] - float(xy_[0])).abs() < J['ft'][0] / 2) & ((Pn_[:, 1] - float(xy_[1])).abs() < J['ft'][1] / 2) & (Pn_[:, 2] < top_ + 0.4)
                if in_.any(): tc_ = max(tc_, float(Pn_[in_, 2].max()) - top_ + OBJ[i_]['mat']['thickness_m'] / 2)
            if d_ > 0: J['top'][key] = tc_; J.setdefault('tcs', []).append(tc_)
        kin_set(J['xf'], (float(xy_[0]), float(xy_[1]), top_ + tc_ - d_ + z_))
        KT = torch.zeros((1, B0.shape[0], 4), dtype=torch.float32, device=B0.device); KT[0, :, 3] = 1.0
        if d_ > 0 and mk_.any():
            KT[0, mk_, :3] = B0[mk_]; KT[0, mk_, 2] -= d_ * ((B0[mk_, 2] - J['zb']) / J['H']).clamp(0, 1); KT[0, mk_, 3] = 0.0
        Sv.set_simulation_nodal_kinematic_targets(KT, torch.tensor([0], dtype=torch.int32, device=B0.device)); J['hist'].append(d_)
def act_draw(): pass
frames = []; last = {}
import sim_clock; clk = sim_clock.Clock(app, tl)                                        # physics at each frame's own time
for f_ in range(int(a.seconds * a.fps)):
    act(f_ / a.fps)
    if os.environ.get('SF_DEBUG') and f_ % 10 == 0:
        print('[dbg] t %.2f ' % (f_ / a.fps) + ' '.join(f'{i_}: v {float(O_["view"].get_simulation_nodal_velocities().detach()[0].norm(dim=1).max()):.1f} z {float(O_["view"].get_simulation_nodal_positions().detach()[0][:, 2].max()):.2f}' for i_, O_ in OBJ.items() if O_.get('view') is not None), flush=True)
    nu_ = max(1, 60 // a.fps)
    for k_ in range(nu_): fold_act(f_ / a.fps + k_ / (nu_ * a.fps), 1.0 / (nu_ * a.fps)); clk.advance_to(f_ / a.fps + (k_ + 1) / (nu_ * a.fps))
    act_draw()
    for id_, A in OBJ.items():
        if A['kind'] != 'rigid': last[id_] = draw(A)
    clk.render(max(2, a.pt // 4))
    ims = [np.asarray(an.get_data())[..., :3] for an in ann]
    if all(i.size for i in ims): frames.append(np.hstack([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in ims]))
tl.pause()
vw = cv2.VideoWriter(f'{a.out}/scene.mp4', cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (frames[0].shape[1], frames[0].shape[0]))
for f_ in frames: vw.write(f_)
vw.release(); cv2.imwrite(f'{a.out}/scene_final.jpg', frames[-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
import glob as _g, shutil as _sh, subprocess as _sp                                     # H.264 like every other video (mp4v does not play in a browser / Notion)
_ff = _sh.which('ffmpeg') or next(iter(sorted(_g.glob(os.path.expanduser('~/miniforge3/envs/*/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg*')))), None)
if _ff:
    os.replace(f'{a.out}/scene.mp4', f'{a.out}/scene_mp4v.mp4')
    _r = _sp.run([_ff, '-v', 'error', '-y', '-i', f'{a.out}/scene_mp4v.mp4', '-vf', 'format=yuv420p', '-c:v', 'libx264', '-crf', '20', f'{a.out}/scene.mp4'])
    if _r.returncode == 0: os.remove(f'{a.out}/scene_mp4v.mp4')
    else: os.replace(f'{a.out}/scene_mp4v.mp4', f'{a.out}/scene.mp4'); print('[scene] H.264 encode failed: mp4v kept', flush=True)
else: print('[scene] no ffmpeg found: scene.mp4 is mp4v (does not play in a browser)', flush=True)
res = {}
for id_, A in OBJ.items():
    if id_ in last: P = last[id_]; res[id_] = dict(kind=A['kind'], start_top_mm=round(float(A['V'][:, 2].max() * 1000)), end_top_mm=round(float(P[:, 2].max() * 1000)), end_low_mm=round(float(P[:, 2].min() * 1000)))
    else: res[id_] = dict(kind=A['kind'])
json.dump(dict(objects=res, furniture={k: dict(min_m=np.round(v[0], 3).tolist(), max_m=np.round(v[1], 3).tolist(), source='general size (not in the photos)') for k, v in BOX.items()}),
          open(f'{a.out}/scene.json', 'w'), indent=1)
for J in ACT: print(f'[scene] {J["c"]["id"]}: {J["hops"]} hops done; deepest {max(J["hist"] + [0]) * 1000:.0f} mm into {J["sup"]}, {J["hist"][-1] * 1000 if J["hist"] else 0:.0f} mm at the end; sheet under the feet at the landings: ' + (', '.join(f'{t_ * 1000:.0f}' for t_ in J.get('tcs', [])) or 'none') + ' mm', flush=True)
print(f'[scene] {len(frames)} frames -> {a.out}/scene.mp4; ' + '; '.join(f'{k}: top {v.get("start_top_mm")} -> {v.get("end_top_mm")} mm' for k, v in res.items() if 'end_top_mm' in v), flush=True)
app.close()
