"""Isaac Sim asset and demo of a soft object WITH VOLUME (a padded jacket, a cushion, a plush toy) from ONE photo: the AI shape
(Hunyuan3D 2.1 from the photo, as in sf_object.sh stage 7) scaled to its size (a prior: one photo has no scale), coloured by
projecting the photo onto it from the side it was seen from, simulated as a PhysX volume deformable (Isaac Sim 5.1 deformable
beta: FEM on a hexahedral mesh cooked from the shape) with the kind's material (deform_prior.py, volume kinds: general knowledge,
marked). --scene lift (default): it lies on the table, a hand takes it by the top edge (the nodes in a block there follow the hand: their speed set each frame),
lifts it, shakes it side to side and lets go: it hangs, swings, falls and squashes, keeping its volume. --scene bar: dropped over a low bar.
--scene press (too heavy to lift by hand: a mattress): a hand (a palm-sized block; the simulation nodes of the top under it follow it down) presses into its top, in the middle then
near a corner, and lets go: the top dents and springs back. It rests as photographed (upright), unless the photo saw it flat facing the camera
(its depth the thinnest side: a garment hung up), then it lies on its back.
Two cameras side by side as an MP4, and the shape's vertices per frame (traj.npz with F) for the mesh video (sheet_traj_render.py).
Usage: ~/isaacsim/python.sh soft_demo.py <shape dir (soft_shape.py: shape.npz, shape_tex.png)> <deform_prior.json> <out dir> [--seconds 4]"""
import os, json, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('shape'); ap.add_argument('prior'); ap.add_argument('out')
ap.add_argument('--load-kg', type=float, default=2.0, help='load: each box'); ap.add_argument('--loads', type=int, default=3); ap.add_argument('--load-every', type=float, default=1.8)
ap.add_argument('--scene', default='lift'); ap.add_argument('--press-depth', type=float, default=0.35, help='press: how deep the hand goes, share of the height'); ap.add_argument('--grab', type=float, default=0.12, help='share of the height held by the hand (top edge)')
ap.add_argument('--lift', type=float, default=1.15, help='hand height, times the object size'); ap.add_argument('--shake-hz', type=float, default=1.2); ap.add_argument('--shake-amp', type=float, default=0.25, help='side to side, times the size')
ap.add_argument('--seconds', type=float, default=0); ap.add_argument('--fps', type=int, default=30); ap.add_argument('--size', type=int, default=640)
ap.add_argument('--vol-hz', type=int, default=120, help='volume: solver steps per second'); ap.add_argument('--hex', type=int, default=24, help='simulation hexahedra along the longer side'); ap.add_argument('--dome', type=float, default=1500); ap.add_argument('--pt', type=int, default=32, help='path-traced samples per pixel (light from all round: shadows in recesses); 0: real-time RTX'); a = ap.parse_args()
import trimesh, cv2
os.makedirs(a.out, exist_ok=True)
# --- Isaac ------------------------------------------------------------------------------------------------------------------------
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': a.size, 'height': a.size, 'extra_args': ['--/persistent/physics/enableDeformableBeta=true']})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep, cv2, trimesh, shutil
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdLux, Sdf, Gf, Vt, PhysxSchema
from omni.physx.scripts import deformableUtils, physicsUtils
mat = json.load(open(a.prior))['material']; shell = bool(mat.get('shell'))               # shell: hollow (a garment): its closed surface as a thick-cloth surface deformable
s = carb.settings.get_settings()
if not shell: s.set('/physics/suppressReadback', True)                                   # volume: GPU tensor view (nodal speeds); the render mesh follows the nodes
if a.pt: s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', True)
os.makedirs(a.out, exist_ok=True)
SH = np.load(f'{a.shape}/shape.npz'); Vs, F, UV = SH['V'], SH['F'], SH['UV']; VOL_ = float(SH['volume']) if 'volume' in SH.files else None; shutil.copy(f'{a.shape}/shape_tex.png', f'{a.out}/shape_tex.png')
TW = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                                 # view frame (y up, z to camera) -> world z up, the front facing -y
L = float(np.ptp(Vs, 0).max()); r_bar = 0.08 * L; h_bar = r_bar + 0.12 * L                # low bar: whichever way it rolls off, it lands in view
ext_ = np.ptp(Vs, 0); on_back = bool(ext_[2] < min(ext_[0], ext_[1]))                    # seen flat facing the camera (a garment hung up): it lies on its back (front up);
lay = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float) if on_back else np.eye(3)          # else it rests as photographed (a pillow, a mattress on the floor)
Vw = Vs @ lay.T @ TW.T; zlo_ = Vw[:, 2].min()
if 'Vc' in SH.files: zlo_ = min(zlo_, float((SH['Vc'] @ lay.T @ TW.T)[:, 2].min()))     # the closed surface it is cooked from may reach lower: start above the table with both
sh_ = -np.array([(Vw[:, 0].min() + Vw[:, 0].max()) / 2, (Vw[:, 1].min() + Vw[:, 1].max()) / 2, zlo_ - (h_bar + r_bar if a.scene == 'bar' else 0) - 0.01]); Vw = Vw + sh_
if not shell and 'Vc' not in SH.files: raise SystemExit('[soft] shape.npz has no closed surface (Vc, Fc): soft_shape.py makes it since 12-11')
Vcw = SH['Vc'] @ lay.T @ TW.T + sh_ if not shell else None                                # volume: cooked from the closed surface (the AI shape is not watertight), drawn as the AI shape
a.seconds = a.seconds or (4.0 if a.scene == 'bar' else 5.5 if a.scene == 'press' else 0.6 + a.loads * a.load_every + 1.0 if a.scene == 'load' else 6.5 if not shell else 7.5)   # shell: time to land and fold after it is let go
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, '/World'); st.SetDefaultPrim(st.GetPrimAtPath('/World'))
scene = UsdPhysics.Scene.Define(st, '/World/physicsScene'); scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()); px.CreateEnableGPUDynamicsAttr(True); px.CreateBroadphaseTypeAttr('GPU'); px.GetTimeStepsPerSecondAttr().Set(int(mat.get('solver_hz', 480 if shell else a.vol_hz)))
if shell: px.GetGpuMaxDeformableSurfaceContactsAttr().Set(1048576) if px.GetGpuMaxDeformableSurfaceContactsAttr() else None
dome = UsdLux.DomeLight.Define(st, '/World/dome'); dome.CreateIntensityAttr(a.dome)
hdr = os.path.expanduser('~/isaacsim/') + 'extscache/omni.kit.widget.material_preview-1.0.16/data/photo_studio_01_4k.hdr'
if os.path.exists(hdr): dome.CreateTextureFileAttr(hdr)
tb = UsdGeom.Cube.Define(st, '/World/table'); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(4 * L, 4 * L, 0.02)); UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, -0.01))
tb.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.85, 0.85)]); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
if a.scene == 'bar':
    bar = UsdGeom.Cylinder.Define(st, '/World/bar'); bar.CreateRadiusAttr(r_bar); bar.CreateHeightAttr(1.6 * L); bar.CreateAxisAttr('X')
    UsdGeom.XformCommonAPI(bar).SetTranslate(Gf.Vec3d(0, 0, h_bar)); bar.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.36, 0.4)]); UsdPhysics.CollisionAPI.Apply(bar.GetPrim())
root = UsdGeom.Xform.Define(st, '/World/soft'); mesh = UsdGeom.Mesh.Define(st, '/World/soft/mesh' if shell else '/World/soft_look')
if not shell:
    cook = UsdGeom.Mesh.Define(st, '/World/soft/mesh'); cook.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vcw.astype(np.float32)))
    cook.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(SH['Fc']))); cook.CreateFaceVertexIndicesAttr(Vt.IntArray(SH['Fc'].ravel().tolist())); cook.CreatePurposeAttr('guide')
mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vw.astype(np.float32))); mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F))); mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(F.ravel().tolist()))
mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
mt = UsdShade.Material.Define(st, '/World/Looks/soft'); sh = UsdShade.Shader.Define(st, '/World/Looks/soft/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
tx = UsdShade.Shader.Define(st, '/World/Looks/soft/tex'); tx.CreateIdAttr('UsdUVTexture'); tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(f'{a.out}/shape_tex.png'))
rd = UsdShade.Shader.Define(st, '/World/Looks/soft/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb'); sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.6)
mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface'); UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mt)
if shell:                                                                                # hollow: the closed surface is the cloth (no fill), with self collision
    ok = deformableUtils.create_auto_surface_deformable_hierarchy(st, root_prim_path='/World/soft', simulation_mesh_path='/World/soft/simMesh', cooking_src_mesh_path='/World/soft/mesh',
                                                                  cooking_src_simplification_enabled=False, set_visibility_with_guide_purpose=True)
    rp = root.GetPrim(); rp.ApplyAPI('PhysxSurfaceDeformableBodyAPI')
    for k_, v_ in (('selfCollision', True), ('enableSpeculativeCCD', True), ('solverPositionIterationCount', int(mat.get('solver_iters', 32)))):
        at = rp.GetAttribute(f'physxDeformableBody:{k_}'); at.Set(v_) if at else None
    sp_ = float(np.median(trimesh.Trimesh(Vw, F, process=False).edges_unique_length))   # self collision only between parts farther apart than 3 mesh spacings at rest:
    for k_, v_ in (('settlingDamping', 0.0), ('settlingThreshold', 0.0), ('sleepThreshold', 0.0), ('selfCollisionFilterDistance', 3 * sp_)):   # neighbours always in contact made it
        rp.CreateAttribute(f'physxDeformableBody:{k_}', Sdf.ValueTypeNames.Float).Set(v_)                # fall at 0.1 m/s; the default settling damping held it in the air too
    sm = st.GetPrimAtPath('/World/soft/simMesh')
    if sm: sm.ApplyAPI(PhysxSchema.PhysxCollisionAPI); off = max(0.001, mat['thickness_m'] / 2); PhysxSchema.PhysxCollisionAPI(sm).GetRestOffsetAttr().Set(off); PhysxSchema.PhysxCollisionAPI(sm).GetContactOffsetAttr().Set(3 * off)
    area_ = float(trimesh.Trimesh(Vw, F, process=False).area)
    if 'mass_kg' in mat: mat['density_kgm2'] = float(mat['mass_kg'] / area_); mat['density_source'] = f"{'measured' if mat.get('mass_source', '').startswith('measured') else 'VLM'} weight {mat['mass_kg'] * 1000:.0f} g / shape surface {area_:.2f} m2"
    mp = '/World/Looks/softPhysics'
    deformableUtils.add_surface_deformable_material(st, mp, density=mat['density_kgm2'] / mat['thickness_m'], dynamic_friction=mat['friction'], static_friction=mat['friction'],
                                                    surface_thickness=mat['thickness_m'], surface_stretch_stiffness=mat['stretch'], surface_shear_stiffness=mat['shear'], surface_bend_stiffness=mat['bend'], youngs_modulus=mat['stretch'])
    physicsUtils.add_physics_material_to_prim(st, rp, mp)
else:
    ok = deformableUtils.create_auto_volume_deformable_hierarchy(st, root_prim_path='/World/soft', simulation_tetmesh_path='/World/soft/simMesh', collision_tetmesh_path='/World/soft/collMesh',
                                                                 cooking_src_mesh_path='/World/soft/mesh', simulation_hex_mesh_enabled=True, cooking_src_simplification_enabled=True,
                                                                 set_visibility_with_guide_purpose=True)
    rp = root.GetPrim()
    co_ = float(np.clip(0.1 * np.ptp(Vw, 0).min(), 0.002, 0.02))                        # contact offsets at the object's scale: left to PhysX (~2 cm) a 3 cm snack bag
    for pp_ in ('/World/soft/collMesh', '/World/soft/simMesh'):                         # floated 9 mm over the table
        cp_ = st.GetPrimAtPath(pp_)
        if cp_: cp_.ApplyAPI(PhysxSchema.PhysxCollisionAPI); PhysxSchema.PhysxCollisionAPI(cp_).GetRestOffsetAttr().Set(0.0); PhysxSchema.PhysxCollisionAPI(cp_).GetContactOffsetAttr().Set(co_)
    print(f'[soft] collision: rest offset 0, contact offset {co_ * 1000:.0f} mm (a tenth of its smallest side, 2-20 mm)', flush=True)
    for k_, v_ in (('selfCollision', True), ('solverPositionIterationCount', int(mat.get('solver_iters', 32)))):
        at = rp.GetAttribute(f'physxDeformableBody:{k_}'); at.Set(v_) if at else None
    if a.scene == 'press': a.hex = max(a.hex, int(np.ceil(L / 0.05)), int(np.ceil(L / 0.006)) if L < 0.36 else 0)   # a fingertip (small object): cells <= 6 mm under it                   # press: cells <= 5 cm, so a palm (10 x 18 cm) covers >= 2 x 3 of them
    ha = rp.GetAttribute('physxDeformableBody:resolution')                              # PhysxAutoDeformableHexahedralMeshAPI (5.1): hexahedra along the longest edge
    ha.Set(a.hex) if ha else rp.CreateAttribute('physxDeformableBody:resolution', Sdf.ValueTypeNames.UInt).Set(a.hex)   # (the old name was ignored: ~200 nodes, auto)
    mp = '/World/Looks/softPhysics'
    vol_ = VOL_ or abs(trimesh.Trimesh(Vw, F, process=False).volume)                          # the weight (measured or VLM) over the shape's volume (filled voxels), else the kind's density
    if 'mass_kg' in mat: mat['density_kgm3'] = float(mat['mass_kg'] / vol_); mat['density_source'] = f"{'measured' if mat.get('mass_source', '').startswith('measured') else 'VLM'} weight {mat['mass_kg'] * 1000:.0f} g / shape volume {vol_ * 1e3:.1f} L"
    deformableUtils.add_deformable_material(st, mp, density=mat['density_kgm3'], youngs_modulus=mat['youngs'], poissons_ratio=mat['poisson'], dynamic_friction=mat['friction'], static_friction=mat['friction'])
    physicsUtils.add_physics_material_to_prim(st, rp, mp)
    LOSS = 0.2                                                                           # soft fill (foam, fibre, springs in foam) loses ~10-30% per cycle (loss factor,
    Hs_ = float(np.ptp(Vw[:, 2])); As_ = float(np.ptp(Vw[:, 0]) * np.ptp(Vw[:, 1])); ms_ = mat['density_kgm3'] * vol_   # general): stiffness-proportional damping beta = eta / w1,
    w1_ = float(np.sqrt(mat['youngs'] * As_ / Hs_ / ms_)); ed_ = LOSS / w1_               # w1 its own bounce on the table (E A / H over its mass); the higher node modes,
    st.GetPrimAtPath(mp).ApplyAPI('PhysxDeformableMaterialAPI'); st.GetPrimAtPath(mp).CreateAttribute('physxDeformableMaterial:elasticityDamping', Sdf.ValueTypeNames.Float).Set(ed_)   # which jittered
    print(f'[soft] material damping {ed_ * 1000:.2f} ms (loss factor {LOSS} at its bounce, {w1_ / 2 / np.pi:.1f} Hz)', flush=True)   # frame to frame, die out
if a.scene == 'lift':                                  # the hand: a kinematic block over the top edge (collar, shoulders), the shape attached where it overlaps
    yhi_ = float(Vw[:, 1].max()); hy_ = a.grab * float(np.ptp(Vw[:, 1])); hc = np.array([0.0, yhi_ - hy_ / 2, float(Vw[:, 2].mean())])
    hs = np.array([float(np.ptp(Vw[:, 0])) * 0.6, hy_, float(np.ptp(Vw[:, 2])) + 0.02])
    if shell:                                                                            # shell: an invisible kinematic block, the surface vertices inside it attached
        hand_ = UsdGeom.Cube.Define(st, '/World/hand'); hand_.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(hand_).SetScale(Gf.Vec3f(*map(float, hs)))
        UsdGeom.XformCommonAPI(hand_).SetTranslate(Gf.Vec3d(*map(float, hc))); hand_.CreateVisibilityAttr('invisible'); UsdPhysics.RigidBodyAPI.Apply(hand_.GetPrim()).CreateKinematicEnabledAttr(True)
        held = np.nonzero(np.all(np.abs(Vw - hc) <= hs / 2, 1))[0]
        att = st.DefinePrim('/World/hand_attach', 'OmniPhysicsVtxXformAttachment')
        att.CreateRelationship('omniphysics:src0').SetTargets([Sdf.Path('/World/soft/simMesh')]); att.CreateRelationship('omniphysics:src1').SetTargets([Sdf.Path('/World/hand')])
        att.CreateAttribute('omniphysics:vtxIndicesSrc0', Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray(held.tolist()))
        att.CreateAttribute('omniphysics:localPositionsSrc1', Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(((Vw[held] - hc) / hs).astype(np.float32)))
        att_on = att.CreateAttribute('omniphysics:attachmentEnabled', Sdf.ValueTypeNames.Bool); att_on.Set(True)
        print(f'[soft] shell: hand over the top {a.grab * 100:.0f}% (collar side), holds {len(held)} of {len(Vw)} surface vertices', flush=True)
if a.scene == 'press':                                  # the hand: a palm-sized block (10 x 18 x 5 cm, a hand's size), kinematic, colliding; pressed at two spots
    PALM = np.array([0.10, 0.18, 0.05]); Hz_ = float(np.ptp(Vw[:, 2]))
    if min(np.ptp(Vw[:, 0]), np.ptp(Vw[:, 1])) < 2 * PALM[1]: PALM = np.array([0.018, 0.018, 0.03])   # smaller than two palms: a fingertip (~18 mm) presses it
    def top_at(x, y):                                                                    # the top surface under a spot
        near = (np.abs(Vw[:, 0] - x) < PALM[0]) & (np.abs(Vw[:, 1] - y) < PALM[1]); return float(Vw[near, 2].max() if near.any() else Vw[:, 2].max())
    spots = [(0.0, 0.0), (0.32 * float(np.ptp(Vw[:, 0])), 0.30 * float(np.ptp(Vw[:, 1])))]   # the middle, then towards a corner (stiffer near the edge? softer?)
    spots = [(x, y, top_at(x, y)) for x, y in spots]; depth_ = a.press_depth * Hz_
    if mat.get('air_share') is not None and mat.get('contents') == 'hard':               # a bag of hard contents: the finger goes in through the air and stops on them
        depth_ = min(depth_, mat['air_share'] * Hz_); print(f'[soft] press: hard contents under {mat["air_share"]:.0%} air: the finger stops on them at {depth_ * 1000:.1f} mm', flush=True)
    hand_ = UsdGeom.Cube.Define(st, '/World/hand'); hand_.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(hand_).SetScale(Gf.Vec3f(*map(float, PALM)))
    hand_.CreateDisplayColorAttr([Gf.Vec3f(0.80, 0.62, 0.50)])                         # shown only: in the 5.1 beta the volume deformable did not collide with a moving
                                                                                         # kinematic block (it went 111 mm in, the top dented 11 mm); the top nodes under the palm follow it
    def hand_pos(t):                                                                     # per spot 2.2 s: come down 0.8 s, press 0.4 s, up 0.6 s, move 0.4 s
        k = min(int(max(t - 0.4, 0) // 2.2), len(spots) - 1); x, y, z = spots[k]; u = max(t - 0.4, 0) - 2.2 * k; up_ = z + PALM[2] / 2 + min(0.15, 0.6 * L)   # starts above it (a small object: in view)
        if t < 0.4 or u >= 1.8: zz = up_
        elif u < 0.8: e = u / 0.8; e = e * e * (3 - 2 * e); zz = up_ + (z + PALM[2] / 2 - depth_ - up_) * e
        elif u < 1.2: zz = z + PALM[2] / 2 - depth_
        else: e = (u - 1.2) / 0.6; e = e * e * (3 - 2 * e); zz = z + PALM[2] / 2 - depth_ + (up_ - (z + PALM[2] / 2 - depth_)) * e
        return np.array([x, y, zz])
    UsdGeom.XformCommonAPI(hand_).SetTranslate(Gf.Vec3d(*map(float, hand_pos(0))))
    print(f'[soft] press: hand {np.round(PALM * 100).astype(int).tolist()} cm, {depth_ * 1000:.0f} mm deep ({a.press_depth:.2f} of the height), at {[(round(x, 2), round(y, 2)) for x, y, _ in spots]} m', flush=True)
if a.scene == 'load':                                   # weights put on it (a pillow, a cushion: what rests on it): boxes the size of a stack of books put on the middle
    Hz_ = float(np.ptp(Vw[:, 2])); ztop_ = float(Vw[:, 2].max()); zbot_ = float(Vw[:, 2].min())   # of its top one after the other. A dropped dynamic box went through it (2 kg on
    bx_ = np.array([0.45 * float(np.ptp(Vw[:, 0])), 0.45 * float(np.ptp(Vw[:, 1])), 0.0]); bx_[2] = a.load_kg / 700.0 / (bx_[0] * bx_[1])   # nodes of 0.2 g: the solver
    Aeff_ = float(bx_[0] * bx_[1])                                                       # gives way), so the boxes move on their path and the nodes under them are driven:
    kN_ = mat['youngs'] * Aeff_ / Hz_                                                    # the object as a spring k = E A / H (A: under the box: a soft filling hardly spreads
    import soft_fill as SFL; Fd_ = lambda d: SFL.force(d, mat['youngs'], Aeff_, Hz_)      # (a fill stiffens as it is squeezed: soft_fill.py; E is its secant at half the height)
    loads = []                                                                           # the load sideways, as in a foam indentation test), each box falls until it touches, then the stack
    for k_ in range(a.loads):                                                            # settles on the spring (mass k_ boxes, damping 0.3 of critical)
        b_ = UsdGeom.Cube.Define(st, f'/World/load{k_}'); b_.CreateSizeAttr(1.0); b_.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 10.0 + k_)); b_.AddScaleOp().Set(Gf.Vec3f(*map(float, bx_)))
        b_.CreateDisplayColorAttr([Gf.Vec3f(*((0.55, 0.32, 0.22) if k_ % 2 == 0 else (0.25, 0.35, 0.55)))])
        UsdPhysics.CollisionAPI.Apply(b_.GetPrim()); UsdPhysics.RigidBodyAPI.Apply(b_.GetPrim()).CreateKinematicEnabledAttr(True); loads.append(b_)
    LD = dict(top=ztop_, n=0, z=[None] * a.loads, v=[0.0] * a.loads, d=0.0, dv=0.0, base=None, hist=[])   # z: box bottoms while falling; d: the top's depth under the stack
    def load_step(t_, dt_):
        n_ = sum(1 for k_ in range(a.loads) if t_ >= 0.6 + k_ * a.load_every)
        while LD['n'] < n_:                                                              # release box n: 3 cm above the stack
            if LD['n'] == 0 and traj: P_ = traj[-1]; f_m = (np.abs(P_[:, 0]) < bx_[0] / 2) & (np.abs(P_[:, 1]) < bx_[1] / 2); LD['top'] = float(P_[f_m, 2].max()) if f_m.any() else ztop_
            k_ = LD['n']; LD['z'][k_] = LD['top'] - LD['d'] + k_ * bx_[2] + 0.03; LD['v'][k_] = 0.0; LD['n'] += 1
        on_ = 0
        for k_ in range(LD['n']):
            rest_ = LD['top'] - LD['d'] + k_ * bx_[2]
            if LD['z'][k_] is None: on_ += 1; continue
            LD['v'][k_] -= 9.81 * dt_; LD['z'][k_] += LD['v'][k_] * dt_
            if LD['z'][k_] <= rest_: LD['dv'] = (LD['dv'] * on_ * a.load_kg + (-LD['v'][k_]) * a.load_kg) / ((on_ + 1) * a.load_kg); LD['z'][k_] = None; on_ += 1   # lands: momentum shared
        if on_:
            m_ = on_ * a.load_kg
            for _ in range(8):
                w_ = np.sqrt(SFL.stiff(LD['d'], mat['youngs'], Aeff_, Hz_) / m_)             # its stiffness where it is now (damping 0.3 of critical there)
                LD['dv'] += ((m_ * 9.81 - Fd_(LD['d'])) / m_ - 2 * 0.3 * w_ * LD['dv']) * dt_ / 8; LD['d'] += LD['dv'] * dt_ / 8
        for k_ in range(a.loads):
            z_ = (10.0 + k_) if k_ >= LD['n'] else (LD['z'][k_] if LD['z'][k_] is not None else LD['top'] - LD['d'] + k_ * bx_[2])
            loads[k_].GetOrderedXformOps()[0].Set(Gf.Vec3d(0.0, 0.0, float(z_ + bx_[2] / 2 + (0.0 if k_ >= LD['n'] else 0.004))))
        return on_
    print(f'[soft] load: {a.loads} boxes of {a.load_kg:.1f} kg ({np.round(bx_ * 1000).astype(int).tolist()} mm) put on the middle of the top every {a.load_every:.1f} s; '
          f'the fill under it (E {mat["youngs"]:.0f} Pa at half the height, stiffening as it is squeezed, over {Aeff_ * 1e4:.0f} cm2 / {Hz_ * 1000:.0f} mm): at rest '
          + ', '.join(f'{k_ + 1} box{"es" if k_ else ""} {SFL.depth((k_ + 1) * a.load_kg * 9.81, mat["youngs"], Aeff_, Hz_) * 1000:.0f} mm' for k_ in range(a.loads)), flush=True)
print(f'[soft] Isaac: {L * 1000:.0f} mm, scene {a.scene}, {"on its back" if on_back else "as photographed (upright)"}; hierarchy {ok}; material {mat}', flush=True)
st.Export(f'{a.out}/soft.usda')
def cam(name, eye, tgt):
    cm_ = UsdGeom.Camera.Define(st, f'/World/{name}'); cm_.CreateFocalLengthAttr(24); cm_.CreateHorizontalApertureAttr(20.955); cm_.CreateVerticalApertureAttr(20.955); cm_.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
    M = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse(); cm_.AddTransformOp().Set(M); return str(cm_.GetPath()), np.array(M).T
if a.scene in ('press', 'load'):                                                       # press / load: the top, seen from above the side and along it
    tgt = np.array([0, 0, 0.6 * float(np.ptp(Vw[:, 2]))]); cams = [cam('camA', tgt + L * np.array([0.75, -0.95, 0.65]), tgt), cam('camB', tgt + L * np.array([0.25, -0.75, 0.22]), tgt + np.array([0.1 * L, 0.05 * L, 0]))]
else:
    tgt = np.array([0, 0, 0.5 * h_bar]) if a.scene == 'bar' else np.array([0, 0.1 * L, 0.55 * L]); D_ = 1.4 if a.scene == 'bar' else 1.6
    cams = [cam('camA', tgt + D_ * L * np.array([1.3, -1.5, 0.6 if a.scene != 'bar' else 1.1]), tgt), cam('camB', tgt + D_ * L * np.array([2.0, 0.0, 0.3 if a.scene != 'bar' else 0.7]), tgt)]
rps = [rep.create.render_product(p, (a.size, a.size)) for p, _ in cams]; ann = [rep.AnnotatorRegistry.get_annotator('rgb') for _ in rps]
for an, rp_ in zip(ann, rps): an.attach([rp_])
for _ in range(10): app.update()
tl = omni.timeline.get_timeline_interface(); tl.play(); app.update()
if not shell:
    import torch, omni.physics.tensors as tensors
    for _ in range(30):                                                                                  # the hex mesh is cooked in the first steps
        app.update(); sv = tensors.create_simulation_view('torch'); sv.set_subspace_roots('/'); view = sv.create_volume_deformable_body_view('/World/soft')
        try:
            if view is not None and view.count > 0: break
        except AttributeError: pass
    print(f'[soft] tensor view: {view.count} body, prims {view.prim_paths}', flush=True)
    N0 = view.get_simulation_nodal_positions().detach().clone()[0]; nn_ = int(N0.shape[0])                   # rest nodes (may be padded)
    ok_ = torch.isfinite(N0).all(1) & (N0.abs().sum(1) > 0); N0v = N0[ok_]
    Vt_ = torch.tensor(Vw, dtype=torch.float32, device=N0.device); dd = torch.cdist(Vt_, N0v); kd, ki = dd.topk(8, largest=False)   # render vertex <- its 8 nearest nodes (inverse distance)
    wv = 1 / (kd + 1e-4); wv = wv / wv.sum(1, keepdim=True); nid = torch.nonzero(ok_)[:, 0][ki]
    # a render vertex follows the simulation tetrahedron it lies in (barycentric weights of its 4 nodes), so it moves with the material around it
    # (the 8 nearest nodes by distance mixed the top and the bottom of a thin cushion: a crumpled surface); the tet mesh is the one PhysX cooked
    np.save(f'{a.out}/nodes_rest.npy', N0.cpu().numpy())
    try:
        tm_ = UsdGeom.TetMesh(st.GetPrimAtPath('/World/soft/simMesh')); TP = np.array(tm_.GetPointsAttr().Get(), float); TI = np.array(tm_.GetTetVertexIndicesAttr().Get(), int).reshape(-1, 4)
        N0n = N0.cpu().numpy()[:len(TP)]; dmed = float(np.median(np.linalg.norm(N0n - TP - (N0n - TP).mean(0), axis=1))) if len(TP) <= nn_ else 1e9   # less the common drop onto the table
        if dmed > 0.5 * L / a.hex: raise ValueError(f'tet points and tensor nodes differ (median {dmed * 1000:.1f} mm)')   # same order: the nodes have only settled a little
        N0[:len(TP)] = torch.tensor(TP, dtype=N0.dtype, device=N0.device)                  # rest = the cooked tet mesh (before it settled under its weight)
        from scipy.spatial import cKDTree
        C_ = TP[TI].mean(1); _, cand = cKDTree(C_).query(Vw, k=min(24, len(TI)))      # candidate tets: nearest centres
        T_ = TP[TI[cand]]                                                            # (V, k, 4, 3)
        Mx = np.stack([T_[..., 1, :] - T_[..., 0, :], T_[..., 2, :] - T_[..., 0, :], T_[..., 3, :] - T_[..., 0, :]], -1)   # (V, k, 3, 3)
        ok_m = np.abs(np.linalg.det(Mx)) > 1e-15; Mx[~ok_m] = np.eye(3)
        b3 = np.linalg.solve(Mx, (Vw[:, None, :] - T_[..., 0, :])[..., None])[..., 0]; B = np.concatenate([1 - b3.sum(-1, keepdims=True), b3], -1)   # (V, k, 4)
        sc_ = np.where(ok_m, B.min(-1), -1e9); kb = sc_.argmax(1); Bb = np.clip(B[np.arange(len(Vw)), kb], 0, None); Bb /= Bb.sum(1, keepdims=True)
        inside = sc_[np.arange(len(Vw)), kb] > -0.05
        nid = torch.tensor(TI[cand[np.arange(len(Vw)), kb]], device=N0.device); wv = torch.tensor(Bb, dtype=torch.float32, device=N0.device)
        print(f'[soft] render mesh in the simulation tets ({len(TI)} tets, {len(TP)} nodes): {100 * inside.mean():.0f}% of the vertices inside a tet, the rest on the nearest one', flush=True)
    except Exception as e:
        print(f'[soft] render mesh by the 8 nearest nodes ({e})', flush=True)
        try:                                                                             # the nodes have already dropped onto the table (cooking steps): the render
            dz_ = float(np.median(N0n[:, 2] - TP[:, 2])); Vt_[:, 2] += dz_; dd = torch.cdist(Vt_, N0v); kd, ki = dd.topk(8, largest=False)   # rest follows by the same drop
            wv = 1 / (kd + 1e-4); wv = wv / wv.sum(1, keepdim=True); nid = torch.nonzero(ok_)[:, 0][ki]; print(f'[soft] render rest lowered {dz_ * 1000:.1f} mm with the settled nodes', flush=True)
        except Exception: pass
    def render_pts(N): return (Vt_ + ((N[nid] - N0[nid]) * wv[..., None]).sum(1)).cpu().numpy()
    hold = torch.zeros(nn_, dtype=torch.bool, device=N0.device)          # the hand: the nodes inside its block (top edge: collar, shoulders) follow it
    if a.scene == 'lift':                                                 # (5.1 beta: no kinematic deformables, and no attachment to a moving body took hold:
        hc_t = torch.tensor(hc, dtype=torch.float32, device=N0.device); hs_t = torch.tensor(hs, dtype=torch.float32, device=N0.device)   # their speed is set each frame
        hold[ok_] = ((N0[ok_] - hc_t).abs() <= hs_t / 2).all(1)                                    # to reach the hand's place by the next frame)
        print(f'[soft] hand over the top {a.grab * 100:.0f}% (collar side): block {np.round(hs * 1000).astype(int).tolist()} mm, holds {int(hold.sum())} of {int(ok_.sum())} simulation nodes', flush=True)
    if a.scene == 'press':                                                # per spot: the nodes under the palm in the top layer (within 1.5 cells of the top there)
        cell_ = L / a.hex; Nv_ = N0.clone(); under = []
        for x, y, z in spots:
            m_ = ok_ & ((Nv_[:, 0] - x).abs() <= PALM[0] / 2) & ((Nv_[:, 1] - y).abs() <= PALM[1] / 2)
            ztop_ = float(Nv_[m_, 2].max()) if m_.any() else z; m_ = m_ & (Nv_[:, 2] >= ztop_ - 1.5 * cell_); under.append((m_, ztop_))
        print(f'[soft] press: {a.hex} hexahedra along {L * 1000:.0f} mm ({cell_ * 1000:.0f} mm cells); nodes under the palm {[int(m_.sum()) for m_, _ in under]}', flush=True)
if not shell: idx0 = torch.tensor([0], dtype=torch.int32, device=N0.device)
grab_p = None
let_go = False
def hand(t):                                                                                         # hand offset of the held nodes, or None (let go)
    t1, t2, t3 = 0.5, 1.7, 1.7 + 2.0 / a.shake_hz                                                  # rest, lift, shake 2 times, let go
    if a.scene != 'lift' or t < t1 or t >= t3: return None
    e = min(1.0, (t - t1) / (t2 - t1)); e = e * e * (3 - 2 * e); off = np.array([0.0, -0.45 * L * e, a.lift * L * e])
    if t >= t2: off[0] = a.shake_amp * L * np.sin(2 * np.pi * a.shake_hz * (t - t2))
    return off
frames, traj = [], []; press_kin = a.scene == 'press'; NB = None   # press: the nodes where it has come to rest on the table (it starts 1 cm above it)
import sim_clock; clk = sim_clock.Clock(app, tl)                                    # physics at each frame's own time
for f_ in range(int(a.seconds * a.fps)):
    off = hand(f_ / a.fps)
    if a.scene == 'load':                                                                # nodes under the stack: their column pressed by the depth, linearly to none at the bottom
        on_ = load_step(f_ / a.fps, 1.0 / a.fps)
        if on_ and LD['base'] is None: LD['base'] = view.get_simulation_nodal_positions().detach()[0].clone()
        if LD['base'] is not None:
            B0 = LD['base']
            if 'topm' not in LD:                                                         # the box's face only: the top layer of nodes under it (the whole column driven,
                mk_ = (B0[:, 0].abs() < bx_[0] / 2) & (B0[:, 1].abs() < bx_[1] / 2) & torch.isfinite(B0).all(1)   # lowered linearly to the bottom, left the cells
                idx_ = torch.nonzero(mk_).ravel(); zt_ = B0[idx_, 2]; tm_ = torch.zeros(nn_, dtype=torch.bool, device=B0.device)   # beside it crushed: they shook
                tm_[idx_[zt_ > float(zt_.max()) - 1.5 * Hz_ / a.hex]] = True; LD['topm'] = tm_   # frame to frame); the filling below is pressed by the material
            mk_ = LD['topm']
            KT = torch.zeros((1, nn_, 4), dtype=torch.float32, device=N0.device); KT[0, :, 3] = 1.0
            KT[0, mk_, :3] = B0[mk_]; KT[0, mk_, 2] -= LD['d']; KT[0, mk_, 3] = 0.0
            view.set_simulation_nodal_kinematic_targets(KT, idx0)
        LD['hist'].append(LD['d'])
    if a.scene == 'press' and NB is None and f_ / a.fps >= 0.35:                        # settled: the top under each spot measured where it lies now
        NB = view.get_simulation_nodal_positions().detach()[0].clone()                  # (from the start pose, 1 cm up, the hand stopped short of a 3 cm bag
        for i_, (x, y, _) in enumerate(spots):                                          # and the driven nodes were pulled back up to it)
            m_ = ok_ & ((NB[:, 0] - x).abs() <= PALM[0] / 2) & ((NB[:, 1] - y).abs() <= PALM[1] / 2)
            zt_ = float(NB[m_, 2].max()) if m_.any() else spots[i_][2]; m_ = m_ & (NB[:, 2] >= zt_ - 1.5 * cell_); under[i_] = (m_, zt_); spots[i_] = (x, y, zt_)
    if a.scene == 'press':
        hp_ = hand_pos(f_ / a.fps); UsdGeom.XformCommonAPI(hand_).SetTranslate(Gf.Vec3d(*map(float, hp_)))
        k_ = min(int(max(f_ / a.fps - 0.4, 0) // 2.2), len(spots) - 1); m_, ztop_ = under[k_]; d_ = min(0.0, hp_[2] - PALM[2] / 2 - ztop_)   # palm below the top: pressing
        KT = torch.zeros((1, nn_, 4), dtype=torch.float32, device=N0.device); KT[0, :, 3] = 1.0      # per-node kinematic targets: w 0 = driven, 1 = free
        if d_ < 0 and m_.any():                                                           # the nodes under it are driven to their rest place lowered by the press
            KT[0, m_, :3] = (N0 if NB is None else NB)[m_]; KT[0, m_, 2] += d_; KT[0, m_, 3] = 0.0                   # (speeds set once a frame were undone by the material within the frame: 7 of 111 mm)
        if press_kin:
            try: view.set_simulation_nodal_kinematic_targets(KT, idx0)
            except Exception as e: press_kin = False; print(f'[soft] press: no kinematic targets ({e}): speeds instead', flush=True)
        if not press_kin and d_ < 0 and m_.any():
            Nc = view.get_simulation_nodal_positions().detach(); vr = view.get_simulation_nodal_velocities().detach().clone()
            tg_ = (N0 if NB is None else NB)[m_].clone(); tg_[:, 2] += d_; vr[0, m_] = (tg_ - Nc[0, m_]) * a.fps; view.set_simulation_nodal_velocities(vr, idx0)
    if a.scene == 'lift' and shell:                                                      # shell: move the hand block; let go = the attachment off
        if f_ / a.fps < 1.7 + 2.0 / a.shake_hz: UsdGeom.XformCommonAPI(hand_).SetTranslate(Gf.Vec3d(*map(float, hc + (off if off is not None else 0))))
        elif st.GetPrimAtPath('/World/hand_attach'): st.RemovePrim('/World/hand_attach')   # (switching the attachment off did not release it)
    elif a.scene == 'lift':
        if off is not None:
            Nc = view.get_simulation_nodal_positions().detach()
            if grab_p is None: grab_p = Nc[0].clone()                                                # where the hand takes it
            vr = view.get_simulation_nodal_velocities().detach().clone(); tgt = grab_p[hold] + torch.tensor(off, dtype=torch.float32, device=N0.device)
            vr[0, hold] = (tgt - Nc[0, hold]) * a.fps; view.set_simulation_nodal_velocities(vr, idx0)
    clk.advance_to((f_ + 1) / a.fps)
    if not shell: mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(render_pts(view.get_simulation_nodal_positions().detach()[0]).astype(np.float32)))   # shell: physics writes the points
    clk.render(max(2, a.pt // 4))
    ims = [np.asarray(an.get_data())[..., :3] for an in ann]
    if all(i.size for i in ims): frames.append(np.hstack([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in ims]))
    traj.append(np.array(mesh.GetPointsAttr().Get(), np.float32))
tl.pause()
moved = float(np.abs(traj[-1] - Vw).max()); vol = [abs(trimesh.Trimesh(t, F, process=False).volume) for t in (traj[0], traj[-1])]
if a.scene == 'load':                                                                    # the stack's depth over time, and the drawn top under the boxes at the end
    P_ = traj[-1]; mid_ = (np.abs(P_[:, 0]) < bx_[0] / 2) & (np.abs(P_[:, 1]) < bx_[1] / 2)
    print(f'[soft] load: top under the stack down {LD["d"] * 1000:.0f} mm at the end ({LD["n"]} boxes, {LD["n"] * a.load_kg:.0f} kg), deepest {max(LD["hist"]) * 1000:.0f} mm on landing; '
          f'drawn top under them {float(P_[mid_, 2].max()) * 1000 if mid_.any() else -1:.0f} mm (was {LD["top"] * 1000:.0f} before the first)', flush=True)
if a.scene == 'press':                                                                   # how deep the top dented under the hand, and how much is left at the end
    r_ = traj[min(len(traj) - 1, int(0.35 * a.fps))]; dz = np.array([float((r_[:, 2] - t_[:, 2]).max()) for t_ in traj])   # from where it came to rest
    print(f'[soft] press: top dented up to {dz.max() * 1000:.0f} mm (hand {depth_ * 1000:.0f} mm), left at the end {dz[-1] * 1000:.0f} mm', flush=True)
VMs, Ks = [], []
for _, C2W in cams: VMs.append(np.linalg.inv(C2W @ np.diag([1, -1, -1, 1]))); f = 24 / 20.955 * a.size; Ks.append(np.array([[f, 0, a.size / 2], [0, f, a.size / 2], [0, 0, 1]]))
np.savez(f'{a.out}/traj.npz', verts=np.array(traj, np.float32), F=F, viewmat=np.array(VMs, np.float32), K=np.array(Ks, np.float32), W=a.size, H=a.size, fps=a.fps)
vw = cv2.VideoWriter(f'{a.out}/demo.mp4', cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (frames[0].shape[1], frames[0].shape[0]))
for f_ in frames: vw.write(f_)
vw.release()
print(f'[soft] {len(frames)} frames; largest move {moved * 1000:.0f} mm; volume {vol[0] * 1e3:.1f} -> {vol[1] * 1e3:.1f} L -> {a.out}/demo.mp4, traj.npz', flush=True)
app.close()
