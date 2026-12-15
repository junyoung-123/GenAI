"""Isaac Sim asset and demo of a thin deformable object (paper, card, cloth): the sheet from sheet_mesh.py as a PhysX surface
deformable (Isaac Sim 5.1 deformable beta), its material from deform_prior.py (kind: VLM; numbers: general knowledge per kind).
The sheet is laid over a round bar a little above the table and let go: it drapes over the bar and settles on the table, which
shows how stiff it is (paper keeps a wide arch, cloth folds tight). Two cameras saved side by side as an MP4, and the sheet's
vertices per frame with the cameras (traj.npz, scene frame) so the Gaussians can follow the same motion (gs_bind_sheet.py render).
Writes <out dir>/cloth.usda (the asset, before the drop), demo.mp4, traj.npz.
Usage: ~/isaacsim/python.sh cloth_demo.py <sheet dir> <deform_prior.json> <out dir> [--seconds 4] [--dome 1500] [--pt 0]"""
import os, json, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('sheet'); ap.add_argument('prior'); ap.add_argument('out'); ap.add_argument('--seconds', type=float, default=4.0)
ap.add_argument('--fps', type=int, default=30); ap.add_argument('--dome', type=float, default=1500); ap.add_argument('--pt', type=int, default=32, help='path-traced samples per pixel (light from all round: shadows in recesses); 0: real-time RTX'); ap.add_argument('--size', type=int, default=640)
ap.add_argument('--scene', default='bar', help="cover: spread over the bed (held by the near edge, raised, laid down: it floats down on the air); bar: draped over a round bar (demo); shake: held by one short edge in a clamp that shakes (waves up and down, tilts): the sheet flaps; ridge: the sheet's middle on a thin ridge, both halves hang free (cantilever bending test, symmetric so the sheet cannot slide off: prints the bending length)")
ap.add_argument('--bend', type=float, default=None, help='override the bend stiffness (Pa)'); ap.add_argument('--calib', type=int, default=0, help='1: ridge test on a strip of the sheet\'s mesh spacing, overhang twice the prior bending length (Peirce)'); ap.add_argument('--no-video', type=int, default=0); ap.add_argument('--shake-hz', type=float, default=2.0); ap.add_argument('--shake-amp', type=float, default=0.25, help='up-down amplitude, share of the sheet length'); ap.add_argument('--shake-deg', type=float, default=30, help='(unused: the hands flick)'); ap.add_argument('--hand-span', type=float, default=1.4, help='shake: one person\'s reach (m); a wider edge is held at its corners by two'); ap.add_argument('--hz', type=int, default=0); ap.add_argument('--iters', type=int, default=0); ap.add_argument('--lift-cd', type=float, default=None, help='lift / drag (default: a flat plate)'); ap.add_argument('--snap-g', type=float, default=3.0, help='shake: the down snap\'s peak acceleration (g)')
ap.add_argument('--engine', default=None, help="surface: PhysX surface deformable (no air); pbd: PBD particle cloth with air drag and lift (5.1 has air only there). "
                "Default: pbd for a sheet whose demo moves it through the air (shake), else surface"); a = ap.parse_args()
AIR = ('shake', 'cover')                                                                 # demos moving the sheet through the air
a.engine = a.engine or ('pbd' if json.load(open(a.prior))['material'].get('demo') in AIR else 'surface')
AIR_RHO, CD_PLATE, CL_CD = 1.2, 1.17, 0.85                                               # air kg/m3; a flat plate face-on drag coefficient; lift / drag of a plate
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': a.size, 'height': a.size, 'extra_args': [f'--/persistent/physics/enableDeformableBeta={str(a.engine == "surface").lower()}']})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep, cv2, trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdLux, Sdf, Gf, Vt, PhysxSchema
from omni.physx.scripts import deformableUtils, physicsUtils, particleUtils
os.makedirs(a.out, exist_ok=True); s = carb.settings.get_settings()
print('[cloth] engine', a.engine, '| deformable beta:', s.get_as_bool('/persistent/physics/enableDeformableBeta'), flush=True)
if a.pt: s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', True)
S = dict(np.load(f'{a.sheet}/sheet.npz' if os.path.exists(f'{a.sheet}/sheet.npz') else f'{a.sheet}/shape.npz')); V, F, UV = S['V'], S['F'], S['UV']   # a sheet, or a closed shell (soft_shape.py)
if 'spacing' not in S: S['spacing'] = float(np.median(trimesh.Trimesh(V, F, process=False).edges_unique_length))
mat = dict(json.load(open(a.prior))['material'])
BK = 'bend_pbd' if a.engine == 'pbd' else 'bend'                                        # PBD spring stiffness, calibrated on its own (same strip test)
mat.setdefault('bend_pbd', 1.0)
if a.bend is not None: mat[BK] = a.bend
a.hz = a.hz or int(mat.get('solver_hz', 480)); a.iters = a.iters or int(mat.get('solver_iters' + ('_pbd' if a.engine == 'pbd' else ''), 32))   # the stiffness a sheet reaches depends on these: calibrated with them
if a.calib:                                                                              # strip along the scene z (world y after TW), the sheet's mesh spacing
    a.scene = 'ridge'; sp = float(S['spacing']); half_ = 2 * mat['bending_length_m']; nz = int(np.ceil(2 * half_ / sp)); nx = max(3, int(np.ceil(0.04 / sp)))
    zz, xx = np.meshgrid(np.linspace(-half_, half_, nz + 1), np.linspace(-nx * sp / 2, nx * sp / 2, nx + 1), indexing='ij'); V = np.c_[xx.ravel(), np.zeros(xx.size), zz.ravel()]
    ii = lambda r, c_: r * (nx + 1) + c_; F = np.array([t for r in range(nz) for c_ in range(nx) for t in ((ii(r, c_), ii(r + 1, c_ + 1), ii(r, c_ + 1)), (ii(r, c_), ii(r + 1, c_), ii(r + 1, c_ + 1)))])
    UV = np.c_[(V[:, 0] - V[:, 0].min()) / np.ptp(V[:, 0]), (V[:, 2] - V[:, 2].min()) / np.ptp(V[:, 2])]; a.no_video = 1
if os.path.exists(f'{a.sheet}/sheet.glb'): tex = np.array(trimesh.load(f'{a.sheet}/sheet.glb', force='mesh').visual.material.baseColorTexture.convert('RGB')); cv2.imwrite(f'{a.out}/sheet_tex.png', tex[..., ::-1])
else: cv2.imwrite(f'{a.out}/sheet_tex.png', cv2.imread(f'{a.sheet}/shape_tex.png'))
ctr = (V.min(0) + V.max(0)) / 2; L = float(np.ptp(V[:, [0, 2]], 0).max())               # scene y up -> world z up, centred
TW = np.eye(4); TW[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; TW[:3, 3] = -TW[:3, :3] @ ctr
r_bar = 0.12 * L; h_bar = r_bar + 0.25 * L                                              # bar along x, under the sheet's middle
h_ledge, w_ridge = 0.8 * L, 0.03 * L                                                     # ridge high enough that the halves never reach the table
h_hold = 1.1 * L                                                                        # shake: the held edge high enough that the hanging part never reaches the table
lift = {'bar': h_bar + r_bar + max(0.002, 0.005 * L), 'ridge': h_ledge + max(0.002, 0.005 * L), 'shake': h_hold, 'cover': max(0.002, 0.5 * mat['thickness_m']) + 0.002}[a.scene]   # the sheet starts just above the bar / ledge / held flat
Vw = V @ TW[:3, :3].T + TW[:3, 3]; Vw[:, 2] += lift - Vw[:, 2].min()
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, '/World'); st.SetDefaultPrim(st.GetPrimAtPath('/World'))
scene = UsdPhysics.Scene.Define(st, '/World/physicsScene'); scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()); px.CreateEnableGPUDynamicsAttr(True); px.CreateBroadphaseTypeAttr('GPU'); px.GetTimeStepsPerSecondAttr().Set(a.hz)
scene.GetPrim().CreateAttribute('physxScene:gpuMaxDeformableSurfaceContacts', Sdf.ValueTypeNames.UInt).Set(8 * 1048576 if mat['thickness_m'] >= 0.005 else 1048576)   # thick: more self contacts
dome = UsdLux.DomeLight.Define(st, '/World/dome'); dome.CreateIntensityAttr(a.dome)
hdr = os.path.expanduser('~/isaacsim/') + 'extscache/omni.kit.widget.material_preview-1.0.16/data/photo_studio_01_4k.hdr'
if os.path.exists(hdr): dome.CreateTextureFileAttr(hdr)
def static(path, geom):                                                                  # static collider (table, bar)
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim()); return geom
tb = UsdGeom.Cube.Define(st, '/World/table'); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(4 * L, 4 * L, 0.02)); UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, -0.01))
tb.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.85, 0.85)]); static('/World/table', tb)
if a.scene == 'bar':
    bar = UsdGeom.Cylinder.Define(st, '/World/bar'); bar.CreateRadiusAttr(r_bar); bar.CreateHeightAttr(1.6 * L); bar.CreateAxisAttr('X')
    UsdGeom.XformCommonAPI(bar).SetTranslate(Gf.Vec3d(0, 0, h_bar)); bar.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.36, 0.4)]); static('/World/bar', bar)
elif a.scene == 'ridge':                                                                 # ridge: a thin block along x under the sheet's middle (y = 0)
    z_sup = h_ledge + 0.5 * mat['thickness_m']                                          # the strip's height over the support (tip drop measured from it)
    if a.engine == 'pbd':                                                                # PBD: the strip slid off a bare ridge (thick particles roll): its middle is clamped
        w_ridge = max(w_ridge, 3 * float(S['spacing'])); z_sup = float(Vw[:, 2].mean())     # instead (Peirce's clamped cantilever), both halves hang from the clamp's edges
        bar = UsdGeom.Cube.Define(st, '/World/ridge'); bar.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(bar).SetScale(Gf.Vec3f(1.6 * L, w_ridge, 0.012)); UsdGeom.XformCommonAPI(bar).SetTranslate(Gf.Vec3d(0, 0, z_sup))
        UsdPhysics.CollisionAPI.Apply(bar.GetPrim()); UsdPhysics.RigidBodyAPI.Apply(bar.GetPrim()).CreateKinematicEnabledAttr(True); bar.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.36, 0.4)])
        at_ = PhysxSchema.PhysxPhysicsAttachment.Define(st, '/World/ridge_attach'); at_.GetActor0Rel().SetTargets(['/World/cloth/mesh']); at_.GetActor1Rel().SetTargets(['/World/ridge'])
        PhysxSchema.PhysxAutoAttachmentAPI.Apply(at_.GetPrim())
    else:
        bar = UsdGeom.Cube.Define(st, '/World/ridge'); bar.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(bar).SetScale(Gf.Vec3f(1.6 * L, w_ridge, h_ledge))
        UsdGeom.XformCommonAPI(bar).SetTranslate(Gf.Vec3d(0, 0, h_ledge / 2)); bar.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.36, 0.4)]); static('/World/ridge', bar)
if a.scene in AIR:                                                                       # the clamp: a kinematic block over one short edge, the sheet attached to it
    ax_ = 1 if np.ptp(Vw[:, 1]) >= np.ptp(Vw[:, 0]) else 0; e0 = Vw[:, ax_].min(); gw = max(0.06 * L, 3 * float(S['spacing']) if 'spacing' in S else 0.01)
    W_ = float(np.ptp(Vw[:, 1 - ax_])); hw_ = min(0.12, W_ / 4)                           # held by two hands (a whole edge in one clamp hung like a curtain): one
    span_ = max(0.0, W_ - hw_ if W_ > a.hand_span else min(0.9 * W_, a.hand_span) - hw_)  # person's two hands, or wider than a reach: two people at the corners
    gs_ = np.zeros(3); gs_[ax_] = gw; gs_[1 - ax_] = hw_; gs_[2] = 0.012
    gc = np.array([0.0, 0.0, h_hold if a.scene == 'shake' else lift]); gc[ax_] = e0 + gw / 2 - 0.004; gc[1 - ax_] = (Vw[:, 1 - ax_].min() + Vw[:, 1 - ax_].max()) / 2
    HC = []
    for sd_ in (-1, 1): c_ = gc.copy(); c_[1 - ax_] += sd_ * span_ / 2; HC.append(c_)
    d_ = Vw[:, ax_] - e0; hang_ = (d_ > gw) & (a.scene == 'shake')                      # shake: starts hanging from the clamp (let fall from flat, a thick sheet
    Vw[hang_, 2] -= d_[hang_] - gw; Vw[hang_, ax_] = e0 + gw                              # folded onto itself and stayed bunched at half its length); cover: lies flat
    HANDS = []
    for k_, c_ in enumerate(HC):
        hb_ = UsdGeom.Cube.Define(st, f'/World/hand{k_}'); hb_.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(hb_).SetScale(Gf.Vec3f(*map(float, gs_))); UsdGeom.XformCommonAPI(hb_).SetTranslate(Gf.Vec3d(*map(float, c_)))
        hb_.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.2, 0.22)]); UsdPhysics.RigidBodyAPI.Apply(hb_.GetPrim()).CreateKinematicEnabledAttr(True); HANDS.append(hb_)
        if a.engine == 'pbd': UsdPhysics.CollisionAPI.Apply(hb_.GetPrim())                 # PBD: the cloth's particles inside the hand are attached to it (auto)
root = UsdGeom.Xform.Define(st, '/World/cloth'); mesh = UsdGeom.Mesh.Define(st, '/World/cloth/mesh')
mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vw.astype(np.float32))); mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F))); mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(F.ravel().tolist()))
mesh.CreateDoubleSidedAttr(True); mesh.CreateSubdivisionSchemeAttr('none')
pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex); pv.Set(Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
mt = UsdShade.Material.Define(st, '/World/Looks/sheet'); sh = UsdShade.Shader.Define(st, '/World/Looks/sheet/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
tx = UsdShade.Shader.Define(st, '/World/Looks/sheet/tex'); tx.CreateIdAttr('UsdUVTexture'); tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(f'{a.out}/sheet_tex.png'))
rd = UsdShade.Shader.Define(st, '/World/Looks/sheet/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb'); sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface'); UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mt)
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import thick_render as TR
slab = None; TV = TR.quilt_thickness(UV, a.sheet, mat['thickness_m']) if not a.calib else mat['thickness_m']   # quilted: puffed cells
if mat['thickness_m'] >= TR.THICK_MIN and not a.calib:                                   # a thick sheet (comforter): drawn as a slab of its thickness over the simulated surface
    slab = UsdGeom.Mesh.Define(st, '/World/cloth_look'); F2 = TR.slab_topology(F, len(Vw))
    slab.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(TR.slab_points(Vw, F, TV).astype(np.float32))); slab.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F2)))
    slab.CreateFaceVertexIndicesAttr(Vt.IntArray(F2.ravel().tolist())); slab.CreateSubdivisionSchemeAttr('none'); slab.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(slab).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(TR.uv2(UV).astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(slab.GetPrim()).Bind(mt); mesh.CreateVisibilityAttr('invisible')
    print(f'[cloth] drawn {mat["thickness_m"] * 1000:.0f} mm thick (a slab over the simulated surface)' + (f', quilted: seams {np.min(TV) * 1000:.0f} mm' if np.ptp(TV) > 0 else ''), flush=True)
if a.engine == 'pbd':                                                                    # PBD particle cloth: one particle per sheet vertex, springs on its edges
    sp_ = float(S['spacing']); r_ = max(0.5 * sp_, mat['thickness_m'] / 2) if not a.calib else 0.5 * sp_   # rest offset: half the thickness (folded layers keep it apart),
                                                                                         # at least half the spacing; the strip test: half the spacing (one layer, no folds; a
                                                                                         # thick radius let the clamp grab the whole overhang). Same springs either way
    particleUtils.add_physx_particle_system(st, '/World/ps', contact_offset=r_ + 0.005, rest_offset=r_, particle_contact_offset=1.25 * r_, solid_rest_offset=r_, fluid_rest_offset=0.0,
                                            solver_position_iterations=a.iters, simulation_owner=scene.GetPath(), max_neighborhood=256)
    area_ = float(0.5 * np.linalg.norm(np.cross(Vw[F[:, 1]] - Vw[F[:, 0]], Vw[F[:, 2]] - Vw[F[:, 0]]), axis=1).sum()); mp_ = mat['density_kgm2'] * area_ / len(Vw)
    vt_ = float(np.sqrt(2 * mat['density_kgm2'] * 9.81 / (AIR_RHO * CD_PLATE)))          # a flat sheet's terminal speed falling face-on (quadratic drag)
    drag_ = mp_ * 9.81 / vt_                                                              # PBD drag: force = drag x speed per particle (measured: terminal speed = m g / drag),
    mp = '/World/Looks/clothPhysics'                                                       # matched at that speed
    CL_CD = CL_CD if a.lift_cd is None else a.lift_cd
    particleUtils.add_pbd_particle_material(st, mp, drag=drag_, lift=CL_CD * drag_, friction=mat['friction'], damping=0.0)
    physicsUtils.add_physics_material_to_prim(st, st.GetPrimAtPath('/World/ps'), mp)
    particleUtils.add_physx_particle_cloth(st, '/World/cloth/mesh', None, '/World/ps', spring_stretch_stiffness=mat.get('stretch_pbd', 1e4), spring_bend_stiffness=mat[BK],
                                           spring_shear_stiffness=mat.get('shear_pbd', 1e2), spring_damping=0.2, self_collision=True, self_collision_filter=True)
    UsdPhysics.MassAPI.Apply(mesh.GetPrim()).GetMassAttr().Set(float(mat['density_kgm2'] * area_)); ok = 'pbd'
    print(f'[cloth] PBD particle cloth: {len(Vw)} particles of {mp_ * 1000:.3g} g, rest offset {r_ * 1000:.0f} mm; air drag {drag_:.3g} N per m/s per particle, lift {CL_CD * drag_:.3g} '
          f'(a flat sheet of {mat["density_kgm2"] * 1000:.0f} g/m2 falls at {vt_:.2f} m/s); bend springs {mat[BK]:.3g}', flush=True)
else:
    ok = deformableUtils.create_auto_surface_deformable_hierarchy(st, root_prim_path='/World/cloth', simulation_mesh_path='/World/cloth/simMesh', cooking_src_mesh_path='/World/cloth/mesh',
                                                                  cooking_src_simplification_enabled=False, set_visibility_with_guide_purpose=True)
    rp = root.GetPrim(); rp.ApplyAPI('PhysxSurfaceDeformableBodyAPI')
    for k_, v_ in (('selfCollision', True), ('enableSpeculativeCCD', True), ('solverPositionIterationCount', a.iters)):
        at = rp.GetAttribute(f'physxDeformableBody:{k_}'); at.Set(v_) if at else None
    sm = st.GetPrimAtPath('/World/cloth/simMesh')
    thick_ = mat['thickness_m'] >= TR.THICK_MIN                                             # a thick sheet (comforter): contact margin 5 mm, and its rest neighbours within
    if sm: sm.ApplyAPI(PhysxSchema.PhysxCollisionAPI); off = max(0.001, mat['thickness_m'] / 2); PhysxSchema.PhysxCollisionAPI(sm).GetRestOffsetAttr().Set(off); PhysxSchema.PhysxCollisionAPI(sm).GetContactOffsetAttr().Set(off + 0.005 if thick_ else 3 * off)
    if thick_: rp.CreateAttribute('physxDeformableBody:selfCollisionFilterDistance', Sdf.ValueTypeNames.Float).Set(float(2 * mat['thickness_m'] + 0.01))   # twice its thickness never
                                                                                             # collide (a 69 mm comforter on a 14 mm mesh overflowed the contact buffer)
    mp = '/World/Looks/clothPhysics'
    deformableUtils.add_surface_deformable_material(st, mp, density=mat['density_kgm2'] / mat['thickness_m'], dynamic_friction=mat['friction'], static_friction=mat['friction'],
                                                    surface_thickness=mat['thickness_m'], surface_stretch_stiffness=mat['stretch'], surface_shear_stiffness=mat['shear'], surface_bend_stiffness=mat['bend'], youngs_modulus=mat['stretch'])
    physicsUtils.add_physics_material_to_prim(st, rp, mp)
print(f'[cloth] sheet {len(Vw)} vertices, {len(F)} triangles, {L * 1000:.0f} mm; bar r {r_bar * 1000:.0f} mm at {h_bar * 1000:.0f} mm; hierarchy {ok}; material {mat}', flush=True)
if a.scene in AIR and a.engine == 'pbd':                                            # PBD: particles inside each hand attached to it (auto attachment)
    for k_ in range(len(HC)):
        at_ = PhysxSchema.PhysxPhysicsAttachment.Define(st, f'/World/hand{k_}_attach'); at_.GetActor0Rel().SetTargets(['/World/cloth/mesh']); at_.GetActor1Rel().SetTargets([f'/World/hand{k_}'])
        aa_ = PhysxSchema.PhysxAutoAttachmentAPI.Apply(at_.GetPrim()); aa_.CreateEnableCollisionFilteringAttr(True)   # the hand does not push away the cloth around what
        aa_.CreateCollisionFilteringOffsetAttr(float(r_ + float(S['spacing'])))           # it holds (by the contact offset, half the thickness: the ring around it stretched 20-180%)
    print(f'[cloth] held by {"two people at the corners" if W_ > a.hand_span else "two hands"}, {span_ * 1000:.0f} mm apart ({W_ * 1000:.0f} mm wide edge)', flush=True)
elif a.scene in AIR:                                                                      # the sheet's vertices inside the clamp, held at their place in the clamp's frame
    nh_ = []
    for k_, c_ in enumerate(HC):
        held = np.nonzero(np.all(np.abs(Vw - c_) <= gs_ / 2 + 1e-6, 1))[0]; nh_.append(len(held))
        at_ = st.DefinePrim(f'/World/hand{k_}_attach', 'OmniPhysicsVtxXformAttachment')
        at_.CreateRelationship('omniphysics:src0').SetTargets([Sdf.Path('/World/cloth/simMesh')]); at_.CreateRelationship('omniphysics:src1').SetTargets([Sdf.Path(f'/World/hand{k_}')])
        at_.CreateAttribute('omniphysics:vtxIndicesSrc0', Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray(held.tolist()))
        at_.CreateAttribute('omniphysics:localPositionsSrc1', Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(((Vw[held] - c_) / gs_).astype(np.float32)))
        at_.CreateAttribute('omniphysics:attachmentEnabled', Sdf.ValueTypeNames.Bool).Set(True)
    print(f'[cloth] held by {"two people at the corners" if W_ > a.hand_span else "two hands"}, {span_ * 1000:.0f} mm apart on the {"y" if ax_ == 1 else "x"}-min edge ({W_ * 1000:.0f} mm wide): {nh_} vertices in {hw_ * 1000:.0f} x {gw * 1000:.0f} mm each', flush=True)
st.Export(f'{a.out}/cloth.usda')
def cam(name, eye, tgt):
    cm = UsdGeom.Camera.Define(st, f'/World/{name}'); cm.CreateFocalLengthAttr(24); cm.CreateHorizontalApertureAttr(20.955); cm.CreateVerticalApertureAttr(20.955); cm.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
    M = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse(); cm.AddTransformOp().Set(M); return str(cm.GetPath()), np.array(M).T   # column-major -> camera to world
tgt = np.array([0, 0, 0.5 * h_bar]) if a.scene != 'shake' else np.array([0, float(gc[1] + 0.25 * L), h_hold - 0.35 * L]); D_ = 1.0 if a.scene != 'shake' else 1.0
if a.scene == 'cover': tgt = np.array([0, 0, 0.2 * L]); tgt[ax_] -= (min(0.45 * L, 1.0) + 0.15 * L) / 2; D_ = 1.0   # between where it lies and where it lands
cams = [cam('camA', tgt + D_ * L * np.array([1.3, -1.5, 0.9]), tgt), cam('camB', tgt + D_ * L * (np.array([2.0, 0.0, 0.5]) if a.scene != 'shake' else np.array([1.2, 1.7, 0.3])), tgt)]   # shake: from the other side, not edge-on
rps = [rep.create.render_product(p, (a.size, a.size)) for p, _ in cams]; ann = [rep.AnnotatorRegistry.get_annotator('rgb') for _ in rps]
for an, rp_ in zip(ann, rps): an.attach([rp_])
for _ in range(10): app.update()
tl = omni.timeline.get_timeline_interface(); tl.play(); app.update()
if a.scene in AIR and a.engine == 'surface':                                        # how many sheet vertices the clamp holds (auto attachment, filled in at play)
    for _ in range(3): app.update()
    for pr in Usd.PrimRange(st.GetPrimAtPath('/World/hand0_attach')):
        if pr.GetPath() == Sdf.Path('/World/hand0_attach'): continue
        print('[cloth] clamp attachment', pr.GetTypeName(), {at.GetName(): (len(v) if hasattr(v, '__len__') and not isinstance(v, str) else v) for at in pr.GetAttributes() if (v := at.Get()) is not None}, flush=True)
view = None
if a.engine == 'pbd': raise_ = None
else:
  try:
    import omni.physics.tensors as tensors
    sv = tensors.create_simulation_view('numpy'); sv.set_subspace_roots('/'); view = sv.create_surface_deformable_body_view('/World/cloth')
  except Exception as e: print('[cloth] no tensor view:', e, flush=True)
def verts():                                                                             # skin mesh points if physics writes them to USD, else the sim nodes
    p = np.array(mesh.GetPointsAttr().Get(), float)
    if a.engine == 'pbd':                                                                # PBD writes the particles in the mesh's frame (it may move the mesh's xform)
        M_ = np.array(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T; return p @ M_[:3, :3].T + M_[:3, 3], 'usd'
    if not np.allclose(p, Vw, atol=1e-6) or view is None: return p, 'usd'
    n = np.asarray(view.get_simulation_nodal_positions())[0].reshape(-1, 3)
    return (n[:len(Vw)] if len(n) >= len(Vw) else p), 'tensor'
if a.scene == 'shake':                                                                   # a person's arms: at most 0.2 m up and down and 2 g (a 2.4 m comforter at
    amp_ = min(a.shake_amp * L, 0.3); D3 = float(np.hypot(amp_, 1.3 * amp_))             # a flick: raised and pushed forward (55% of a cycle), snapped down and back
    T_ = max(1.0 / a.shake_hz, 4 * float(np.sqrt(6 * D3 / (a.snap_g * 9.81))))                  # (25%), held (20%); the snap at most 3 g (a person's arms; 10 g threw it into a ball)
    def flick(t):
        u_ = (t % T_) / T_; ss_ = lambda x: x * x * (3 - 2 * x)
        if u_ < 0.55: w_ = ss_(u_ / 0.55); return np.array([w_ * amp_, w_ * amp_])                       # (forward, up)
        if u_ < 0.8: w_ = ss_((u_ - 0.55) / 0.25); return np.array([amp_ * (1 - w_), amp_ - 1.3 * amp_ * w_])
        w_ = ss_((u_ - 0.8) / 0.2); return np.array([0.0, -0.3 * amp_ * (1 - w_)])
    print(f'[cloth] shake: flicked, up {amp_ * 1000:.0f} mm and forward {amp_ * 1000:.0f} mm then snapped down, every {T_:.2f} s (snap {6 * D3 / (0.25 * T_) ** 2 / 9.81:.1f} g); ' + ('air drag and lift' if a.engine == 'pbd' else 'no air (5.1 surface deformables have no drag)'), flush=True)
if a.scene == 'cover':                                                                   # spread over the bed: the near edge raised and drawn back so the air gets
    up_ = min(0.45 * L, 1.0); bk_ = 0.15 * L                                              # under it and the far part follows, then lowered there: it floats
    T1_ = max(0.5, float(np.sqrt(6 * up_ / (3 * 9.81)))); T2_ = 2 * T1_                   # down and lands spread (a person's arms: lift at most 1 m, 3 g at most)
    def spread(t):
        ss_ = lambda x: x * x * (3 - 2 * x)
        if t < T1_: w_ = ss_(t / T1_); return np.array([-bk_ * w_, up_ * w_])
        if t < T1_ + T2_: w_ = ss_((t - T1_) / T2_); return np.array([-bk_ - up_ * w_, up_ * (1 - w_)])   # lowered while stepping back by as much: the
        return np.array([-bk_ - up_, 0.0])                                                # hanging part is laid out flat (lowered straight down it folded onto itself)
    a.seconds = max(a.seconds, 0.3 + T1_ + T2_ + 2.0)
    print(f'[cloth] cover: near edge raised {up_ * 1000:.0f} mm and drawn back {bk_ * 1000:.0f} mm in {T1_:.2f} s, lowered there in {T2_:.2f} s, then let settle; ' + ('air drag and lift' if a.engine == 'pbd' else 'no air'), flush=True)
frames, traj = [], []; nfr = int(a.seconds * a.fps); src = None
def hands_at(t_):                                                                        # the hands follow their path at every physics step (set once a video
    if a.scene not in AIR: return                                                        # frame they jumped 1/30 s of it and stood: the cloth they held jerked)
    o_ = (flick if a.scene == 'shake' else spread)(t_ - 0.3) if t_ > 0.3 else np.zeros(2)
    for hb_, c_ in zip(HANDS, HC): p_ = c_.copy(); p_[ax_] += o_[0]; p_[2] += o_[1]; UsdGeom.XformCommonAPI(hb_).SetTranslate(Gf.Vec3d(*map(float, p_)))
import sim_clock; clk = sim_clock.Clock(app, tl, on_step=lambda t_, dt_: hands_at(t_ + dt_))   # physics at each frame's own time
for f_ in range(nfr):
    clk.advance_to((f_ + 1) / a.fps)
    if slab is not None: slab.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(TR.slab_points(verts()[0], F, TV).astype(np.float32)))
    clk.render(max(2, a.pt // 4))
    ims = [np.asarray(an.get_data())[..., :3] for an in ann] if not a.no_video else []
    if ims and all(i.size for i in ims): frames.append(np.hstack([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in ims]))
    v_, src = verts(); traj.append(v_)
tl.pause()
Tinv = np.linalg.inv(TW); off_ = np.array([0, 0, lift - (V @ TW[:3, :3].T + TW[:3, 3])[:, 2].min()])
vs = np.stack([((t - off_) - TW[:3, 3]) @ np.linalg.inv(TW[:3, :3]).T for t in traj])  # back to the scene frame (rest pose there = V)
VMs, Ks = [], []
for _, C2W in cams:                                                                      # OpenCV world->camera in the scene frame
    Cw = C2W.copy(); Cw[:3, 3] -= off_; Cs = Tinv @ Cw @ np.diag([1, -1, -1, 1]); VMs.append(np.linalg.inv(Cs))
    f = 24 / 20.955 * a.size; Ks.append(np.array([[f, 0, a.size / 2], [0, f, a.size / 2], [0, 0, 1]]))
np.savez(f'{a.out}/traj.npz', verts=vs.astype(np.float32), viewmat=np.array(VMs, np.float32), K=np.array(Ks, np.float32), W=a.size, H=a.size, fps=a.fps)
if a.scene == 'ridge':                                                                   # Pierce cantilever per half: overhang l, tip angle th below the support -> bending length c
    fin = traj[-1]; ed = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)
    strain = np.linalg.norm(fin[ed[:, 0]] - fin[ed[:, 1]], axis=1) / np.linalg.norm(Vw[ed[:, 0]] - Vw[ed[:, 1]], axis=1) - 1
    res = []
    for sg in (1, -1):
        side = sg * Vw[:, 1] > w_ridge / 2; l = float((sg * Vw[side, 1]).max()) - w_ridge / 2; tips = fin[side & (sg * Vw[:, 1] > l + w_ridge / 2 - 0.01)]
        dy, dz = float(np.median(sg * tips[:, 1])) - w_ridge / 2, float(z_sup - np.median(tips[:, 2]))
        th = float(np.arctan2(dz, max(dy, 1e-6))); res.append((l, dy, dz, th, l * (np.cos(th / 2) / (8 * np.tan(th))) ** (1 / 3) if th > 1e-3 else 10 * l))   # no droop: far stiffer than any
    c = float(np.mean([r[4] for r in res])); l, dy, dz, th, _ = res[0]; slide = float(np.median(fin[:, 1] - Vw[:, 1]))
    print(f'[cloth] cantilever: overhang {l * 1000:.0f} mm, tip {dz * 1000:.0f} mm below the support at {dy * 1000:.0f} mm out, angle {np.degrees(th):.1f} deg -> bending length {c * 1000:.1f} mm '
          f'(two halves {res[0][4] * 1000:.1f} / {res[1][4] * 1000:.1f}); stretch median {np.median(strain):.1%}, 99% {np.percentile(strain, 99):.1%}; slide {slide * 1000:.1f} mm '
          f'({a.engine}: {BK} {mat[BK]:.4g}, thickness {mat["thickness_m"]}, density {mat["density_kgm2"]})', flush=True)
    json.dump(dict(engine=a.engine, key=BK, bend=mat[BK], bending_length_m=c, angle_deg=float(np.degrees(th)), overhang_m=l, stretch_median=float(np.median(strain))), open(f'{a.out}/cantilever.json', 'w'))
if not frames: app.close(); raise SystemExit
vw = cv2.VideoWriter(f'{a.out}/demo.mp4', cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (frames[0].shape[1], frames[0].shape[0]))
for f_ in frames: vw.write(f_)
vw.release(); zr = vs[-1][:, 1]; sag = float((vs[0][:, 1].max() - vs[-1][:, 1].min()) * 1000)
ed_ = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0); st_ = np.linalg.norm(traj[-1][ed_[:, 0]] - traj[-1][ed_[:, 1]], axis=1) / np.linalg.norm(Vw[ed_[:, 0]] - Vw[ed_[:, 1]], axis=1) - 1
print(f'[cloth] stretch at the end: median {np.median(st_):.1%}, 99% {np.percentile(st_, 99):.1%}', flush=True)
print(f'[cloth] {len(frames)} frames, vertices from {src}; drop {sag:.0f} mm, final height range {np.ptp(zr) * 1000:.0f} mm -> {a.out}/demo.mp4, traj.npz', flush=True)
app.close()
