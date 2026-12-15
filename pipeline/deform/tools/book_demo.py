"""Isaac Sim demo of a book / notebook lying open: its leaves flipped one after another (riffle), each leaf a PhysX surface
deformable (Isaac Sim 5.1 deformable beta) pinned along the spine, the covers and the rest of the pages as static blocks.
Everything about the object comes from the photo (book_from_photo.py: page size, texture, cover size and colour, spine side)
and the paper kind's material, calibrated in the simulator (deform_prior.py + cloth_demo.py --calib, sheet of the same spacing).
A leaf is turned by a thumb carrying its outer bottom corner round the spine until it is past upright, then let go; gravity,
its bending stiffness, the air across it (node speed along the leaf's normal damped: it flutters) and the leaves under it do the rest. Two cameras side by side as an MP4, and every leaf's vertices per frame (traj.npz, with F for all
leaves) for the mesh video (sheet_traj_render.py).
Usage: ~/isaacsim/python.sh book_demo.py <book dir (book.json, sheet/)> <deform_prior.json> <out dir> [--leaves 8] [--seconds 5]"""
import os, json, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('book'); ap.add_argument('prior'); ap.add_argument('out')
ap.add_argument('--leaves', type=int, default=8, help='leaves flipped (the rest of the pages are a block: one photo does not show how many there are)')
ap.add_argument('--seconds', type=float, default=0); ap.add_argument('--fps', type=int, default=30); ap.add_argument('--size', type=int, default=640)
ap.add_argument('--start', type=float, default=0.6, help='first flick (s)'); ap.add_argument('--every', type=float, default=1.5, help='time between flicks (s)')
ap.add_argument('--omega', type=float, default=2.4, help='how fast the thumb carries the corner round the spine (rad/s)'); ap.add_argument('--push', type=float, default=1.8, help='longest the thumb holds a leaf (s)')
ap.add_argument('--release', type=float, default=150.0, help='the thumb lets the leaf go once its outer edge is this far round the spine (deg; 90 = upright): it falls over by itself')
ap.add_argument('--drag', type=float, default=3.0, help='air across a leaf (1/s): the speed of its nodes along its normal decays at this rate, so the free edge lags and the leaf flutters as it turns and falls')
ap.add_argument('--gap-mm', type=float, default=0.6); ap.add_argument('--air', type=float, default=0.5, help='linear damping (1/s), in every direction (the air across the leaf: --drag)'); ap.add_argument('--dome', type=float, default=1000); ap.add_argument('--pt', type=int, default=0); a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': a.size, 'height': a.size, 'extra_args': ['--/persistent/physics/enableDeformableBeta=true']})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep, cv2, trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdLux, Sdf, Gf, Vt, PhysxSchema
from omni.physx.scripts import deformableUtils, physicsUtils
os.makedirs(a.out, exist_ok=True); s = carb.settings.get_settings(); s.set('/physics/suppressReadback', True)   # GPU tensor view (the CPU one has no deformable nodes)
if a.pt: s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', True)
a.seconds = a.seconds or a.start + a.leaves * a.every + 1.5                              # every leaf flicked, then settling
B = json.load(open(f'{a.book}/book.json')); mat = dict(json.load(open(a.prior))['material'])
S = np.load(f'{a.book}/sheet/sheet.npz'); V0, F, UV = S['V'], S['F'], S['UV'].copy()
pw, ph = np.ptp(V0[:, 0]), np.ptp(V0[:, 2]); sp = +1 if B['spine'] == 'right' else -1           # spine on the page's right (u = 1) or left (u = 0) in the photo
X = (V0[:, 0] - V0[:, 0].min()) if sp < 0 else (V0[:, 0].max() - V0[:, 0])                         # leaf on the right stack: spine at x = 0, outer edge at x = pw
Y = -(V0[:, 2] - (V0[:, 2].min() + V0[:, 2].max()) / 2)                                             # along the spine, the page's top at +y
if sp > 0: UV[:, 0] = 1 - UV[:, 0]                                                                  # texture reads the right way on the right stack
cw, ch, ct, bt = B['cover_mm'][0] / 1000, B['cover_mm'][1] / 1000, B['cover_thickness_mm'] / 1000, B['block_mm'] / 1000
gap = a.gap_mm / 1000; th = mat['thickness_m']
z0 = ct + bt + gap                                                                                  # first (lowest) flipping leaf just above the block
tex = cv2.imread(f'{a.book}/sheet/rectified.jpg'); cv2.imwrite(f'{a.out}/page_tex.png', tex)
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, '/World'); st.SetDefaultPrim(st.GetPrimAtPath('/World'))
scene = UsdPhysics.Scene.Define(st, '/World/physicsScene'); scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
hz = int(mat.get('solver_hz', 480)); iters = int(mat.get('solver_iters', 32))
px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()); px.CreateEnableGPUDynamicsAttr(True); px.CreateBroadphaseTypeAttr('GPU'); px.GetTimeStepsPerSecondAttr().Set(hz)
px.GetGpuMaxDeformableSurfaceContactsAttr().Set(4194304) if px.GetGpuMaxDeformableSurfaceContactsAttr() else None
dome = UsdLux.DomeLight.Define(st, '/World/dome'); dome.CreateIntensityAttr(a.dome)
hdr = os.path.expanduser('~/isaacsim/') + 'extscache/omni.kit.widget.material_preview-1.0.16/data/photo_studio_01_4k.hdr'
if os.path.exists(hdr): dome.CreateTextureFileAttr(hdr)
def box(path, ctr, size, rgb, collide=True):
    b = UsdGeom.Cube.Define(st, path); b.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(b).SetScale(Gf.Vec3f(*map(float, size))); UsdGeom.XformCommonAPI(b).SetTranslate(Gf.Vec3d(*map(float, ctr)))
    b.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgb))]); n_ = path.split('/')[-1]
    m_ = UsdShade.Material.Define(st, f'/World/Looks/{n_}'); sh_ = UsdShade.Shader.Define(st, f'/World/Looks/{n_}/pbr'); sh_.CreateIdAttr('UsdPreviewSurface')
    sh_.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, np.power(rgb, 2.2)))); sh_.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.7)
    m_.CreateSurfaceOutput().ConnectToSource(sh_.ConnectableAPI(), 'surface'); UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(m_)
    if collide: UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    return b
L = max(cw * 2, ch)
box('/World/table', (0, 0, -0.01), (4 * L, 4 * L, 0.02), np.array(B.get('table_rgb', [217, 217, 217])) / 255)   # the table's colour from the photo
crgb = np.array(B['cover_rgb']) / 255; prgb = np.array(B['page_rgb']) / 255
mg = (cw - pw) / 2 if 'cover_margin_mm' not in B else B['cover_margin_mm'] / 1000
for k, sx in (('left', -1), ('right', 1)):                                                         # covers (open, lying flat) and the page blocks on them
    box(f'/World/cover_{k}', (sx * cw / 2, 0, ct / 2), (cw, ch, ct), crgb)
    box(f'/World/block_{k}', (sx * pw / 2, 0, ct + bt / 2), (pw, ph, bt), prgb)
root_paths = []
mt = UsdShade.Material.Define(st, '/World/Looks/page'); sh = UsdShade.Shader.Define(st, '/World/Looks/page/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
tx = UsdShade.Shader.Define(st, '/World/Looks/page/tex'); tx.CreateIdAttr('UsdUVTexture'); tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(f'{a.out}/page_tex.png'))
rd = UsdShade.Shader.Define(st, '/World/Looks/page/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb'); sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.8)
mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
for k, sx in (('left', -1), ('right', 1)):                                                         # the top page of each block: the photographed page (lines, header)
    qx = np.array([0, pw]) * sx; zq = ct + bt + 0.0003; qm = UsdGeom.Mesh.Define(st, f'/World/page_{k}')
    Q4 = np.array([[qx[0], -ph / 2, zq], [qx[1], -ph / 2, zq], [qx[1], ph / 2, zq], [qx[0], ph / 2, zq]], np.float32)
    uq = np.array([[1, 0], [0, 0], [0, 1], [1, 1]] if sx < 0 else [[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)   # left: spine on the page's right (as photographed); right: on its left
    if sp < 0: uq[:, 0] = 1 - uq[:, 0]
    qm.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Q4)); qm.CreateFaceVertexCountsAttr([4]); qm.CreateFaceVertexIndicesAttr([0, 1, 2, 3]); qm.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(qm).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(uq)); UsdShade.MaterialBindingAPI.Apply(qm.GetPrim()).Bind(mt)
mp = '/World/Looks/paperPhysics'
deformableUtils.add_surface_deformable_material(st, mp, density=mat['density_kgm2'] / th, dynamic_friction=mat['friction'], static_friction=mat['friction'], surface_thickness=th,
                                                surface_stretch_stiffness=mat['stretch'], surface_shear_stiffness=mat['shear'], surface_bend_stiffness=mat['bend'], youngs_modulus=mat['stretch'])
Pw = []
for i in range(a.leaves):                                                                           # leaves stacked on the right block, the top one flipped first
    P = np.c_[X, Y, np.full(len(X), z0 + i * (gap + th))]; Pw.append(P)
    rp_ = f'/World/leaf_{i:02d}'; root = UsdGeom.Xform.Define(st, rp_); mesh = UsdGeom.Mesh.Define(st, f'{rp_}/mesh')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32))); mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F))); mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(F.ravel().tolist()))
    mesh.CreateDoubleSidedAttr(True); mesh.CreateSubdivisionSchemeAttr('none')
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mt)
    ok = deformableUtils.create_auto_surface_deformable_hierarchy(st, root_prim_path=rp_, simulation_mesh_path=f'{rp_}/simMesh', cooking_src_mesh_path=f'{rp_}/mesh',
                                                                  cooking_src_simplification_enabled=False, set_visibility_with_guide_purpose=True)
    rpp = root.GetPrim(); rpp.ApplyAPI('PhysxSurfaceDeformableBodyAPI')
    for k_, v_ in (('selfCollision', False), ('enableSpeculativeCCD', True), ('solverPositionIterationCount', iters), ('linearDamping', a.air)):
        at = rpp.GetAttribute(f'physxDeformableBody:{k_}'); at.Set(v_) if at else None
    sm = st.GetPrimAtPath(f'{rp_}/simMesh')
    if sm: sm.ApplyAPI(PhysxSchema.PhysxCollisionAPI); PhysxSchema.PhysxCollisionAPI(sm).GetRestOffsetAttr().Set(gap / 3); PhysxSchema.PhysxCollisionAPI(sm).GetContactOffsetAttr().Set(gap * 0.8)
    physicsUtils.add_physics_material_to_prim(st, rpp, mp); root_paths.append(rp_)
spine_w = 0.008                                                                                     # the binding: every leaf's first 4 mm held to it
spine = box('/World/spine', (0, 0, (z0 + a.leaves * (gap + th)) / 2 + ct / 2), (spine_w, ph * 1.02, z0 + a.leaves * (gap + th) + 0.004), crgb, collide=False)
UsdPhysics.RigidBodyAPI.Apply(spine.GetPrim()).CreateKinematicEnabledAttr(True)                   # the binding: every leaf's spine edge (one row of vertices: a hinge, the leaf turns freely about it)
sc_ = np.array([spine_w, ph * 1.02, z0 + a.leaves * (gap + th) + 0.004]); cc_ = np.array([0, 0, (z0 + a.leaves * (gap + th)) / 2 + ct / 2]); pin_ok = []
for i in range(a.leaves):                                                                           # at their place in the binding's frame (no slipping out)
    held = np.nonzero(X <= 1e-4)[0]; at_ = st.DefinePrim(f'/World/attach_{i:02d}', 'OmniPhysicsVtxXformAttachment')
    at_.CreateRelationship('omniphysics:src0').SetTargets([Sdf.Path(f'{root_paths[i]}/simMesh')]); at_.CreateRelationship('omniphysics:src1').SetTargets([Sdf.Path('/World/spine')])
    at_.CreateAttribute('omniphysics:vtxIndicesSrc0', Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray(held.tolist()))
    at_.CreateAttribute('omniphysics:localPositionsSrc1', Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(((Pw[i][held] - cc_) / sc_).astype(np.float32)))
    at_.CreateAttribute('omniphysics:attachmentEnabled', Sdf.ValueTypeNames.Bool).Set(True); pin_ok.append(len(held) > 0)
spine.GetPrim().GetAttribute('visibility').Set('invisible')
print(f'[book] {a.leaves} leaves of {pw * 1000:.0f} x {ph * 1000:.0f} mm ({len(X)} vertices each), cover {cw * 1000:.0f} x {ch * 1000:.0f} mm, block {bt * 1000:.1f} mm, '
      f'spine {B["spine"]}; attachments {sum(pin_ok)}/{a.leaves}; material {mat}', flush=True)
st.Export(f'{a.out}/book.usda')
def cam(name, eye, tgt):
    cm = UsdGeom.Camera.Define(st, f'/World/{name}'); cm.CreateFocalLengthAttr(24); cm.CreateHorizontalApertureAttr(20.955); cm.CreateVerticalApertureAttr(20.955); cm.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
    M = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse(); cm.AddTransformOp().Set(M); return str(cm.GetPath()), np.array(M).T
tgt = np.array([0, 0, 0.2 * pw]); cams = [cam('camA', tgt + pw * np.array([0.25, -1.5, 2.7]), tgt), cam('camB', tgt + pw * np.array([0.6, -3.0, 0.9]), tgt)]   # A: from above and in front (as photographed); B: low, the leaves turning
rps = [rep.create.render_product(p, (a.size, a.size)) for p, _ in cams]; ann = [rep.AnnotatorRegistry.get_annotator('rgb') for _ in rps]
for an, rp_ in zip(ann, rps): an.attach([rp_])
for _ in range(10): app.update()
tl = omni.timeline.get_timeline_interface(); tl.play(); app.update()
import omni.physics.tensors as tensors
import torch; sv = tensors.create_simulation_view('torch'); sv.set_subspace_roots('/'); view = sv.create_surface_deformable_body_view('/World/leaf_*')
nv = len(X); vi = {p_: k for k, p_ in enumerate(view.prim_paths)}; idx = [vi[p_] for p_ in root_paths]   # view order -> leaf order
meshes = [UsdGeom.Mesh(st.GetPrimAtPath(f'{p_}/mesh')) for p_ in root_paths]
def nodes(): n_ = view.get_simulation_nodal_positions().detach().cpu().numpy().reshape(view.count, -1, 3); return n_[idx]
order = list(range(a.leaves))[::-1]                                                                 # the top leaf first
outer = X > 0.97 * pw; zs = [Pw[i][:, 2].min() for i in range(a.leaves)]; done_ = [False] * a.leaves
thumb = (X >= 0.85 * pw) & (Y <= -0.3 * ph)                                                      # the thumb holds the outer bottom corner; the rest of the leaf is free
def thumb_drive(t, dt_):                                                                           # the thumb turns a leaf round the spine (axis along y at x = 0, the
    for k, i in enumerate(order):                                                                   # leaf's height): the outer edge leads and the leaf curls behind it
        t0 = a.start + k * a.every                                                                   # (angle (x / width)^p of the edge's, p from 1.5 to 0.3 as it turns: the middle is past upright when it is let go),
        if done_[i] or t < t0: continue                                                              # until the edge is past --release deg; then let go with its speed:
        thc = np.radians(a.omega * (t - t0) * 180 / np.pi); e = min(1.0, thc / np.radians(a.release))   # it falls over by itself, the air making it flutter
        if e >= 1.0 or t >= t0 + a.push: done_[i] = True; continue
        th_ = thc * (X / pw) ** (1.5 - 1.2 * e); c, s_ = np.cos(th_), np.sin(th_); R0 = Pw[i]; x_, z_ = R0[:, 0], R0[:, 2] - zs[i]
        tgt = np.c_[x_ * c - z_ * s_, R0[:, 1], zs[i] + x_ * s_ + z_ * c]
        Pn = nodes(); P_ = Pn[i][:nv]; v_raw = view.get_simulation_nodal_velocities(); vel = v_raw.detach().cpu().numpy().reshape(view.count, -1, 3).copy(); j = idx[i]
        vel[j][:nv] = (tgt - P_) / dt_
        view.set_simulation_nodal_velocities(torch.tensor(vel.reshape(v_raw.shape), dtype=v_raw.dtype, device=v_raw.device), torch.tensor([j], dtype=torch.int32, device=v_raw.device))   # this leaf only
frames, traj = [], []; nfr = int(a.seconds * a.fps); dt = 1 / a.fps
for f_ in range(nfr):
    t = f_ * dt
    if a.drag > 0 and t > a.start:                                                                   # air across each moving leaf: node speed along the leaf's normal decays
        Pn = nodes(); v_raw = view.get_simulation_nodal_velocities(); vel = v_raw.detach().cpu().numpy().reshape(view.count, -1, 3).copy()
        for i in range(a.leaves):
            j = idx[i]; vn_ = vel[j][:nv]
            if np.abs(vn_).max() < 0.02: continue
            N = np.zeros((nv, 3)); fn = np.cross(Pn[i][F[:, 1]] - Pn[i][F[:, 0]], Pn[i][F[:, 2]] - Pn[i][F[:, 0]])
            for c in range(3): np.add.at(N, F[:, c], fn)
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; d_ = (vn_ * N).sum(1, keepdims=True) * (1 - np.exp(-a.drag * dt))
            vel[j][:nv] = vn_ - d_ * N
        view.set_simulation_nodal_velocities(torch.tensor(vel.reshape(v_raw.shape), dtype=v_raw.dtype, device=v_raw.device), torch.tensor(idx, dtype=torch.int32, device=v_raw.device))
    nu_ = max(1, 60 // a.fps)
    for u_ in range(nu_): thumb_drive(t + u_ * dt / nu_, dt / nu_); app.update()   # the thumb's grip set before every update
    Pn = nodes()
    for i, m_ in enumerate(meshes): m_.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(Pn[i][:nv].astype(np.float32)))   # readback is off (GPU tensors): the render mesh follows the nodes
    rep.orchestrator.step(rt_subframes=max(2, a.pt // 4), pause_timeline=False)
    ims = [np.asarray(an.get_data())[..., :3] for an in ann]
    if all(i.size for i in ims): frames.append(np.hstack([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in ims]))
    traj.append(np.concatenate([Pn[i][:nv] for i in range(a.leaves)]))
tl.pause()
Fall = np.concatenate([F + i * nv for i in range(a.leaves)])
bx = trimesh.creation.box(extents=[1, 1, 1]); BV, BF = [], []                                       # the covers and page blocks (static) go into the mesh video too
for ctr_, size_ in [((sx * cw / 2, 0, ct / 2), (cw, ch, ct)) for sx in (-1, 1)] + [((sx * pw / 2, 0, ct + bt / 2), (pw, ph, bt)) for sx in (-1, 1)]:
    BF.append(np.asarray(bx.faces) + a.leaves * nv + sum(len(v) for v in BV)); BV.append(np.asarray(bx.vertices) * size_ + ctr_)
BV = np.concatenate(BV).astype(np.float32); Fall = np.concatenate([Fall] + BF); traj = [np.concatenate([t_, BV]) for t_ in traj]
VMs, Ks = [], []
for _, C2W in cams:
    VMs.append(np.linalg.inv(C2W @ np.diag([1, -1, -1, 1]))); f = 24 / 20.955 * a.size; Ks.append(np.array([[f, 0, a.size / 2], [0, f, a.size / 2], [0, 0, 1]]))
np.savez(f'{a.out}/traj.npz', verts=np.array(traj, np.float32), F=Fall, viewmat=np.array(VMs, np.float32), K=np.array(Ks, np.float32), W=a.size, H=a.size, fps=a.fps)
vw = cv2.VideoWriter(f'{a.out}/demo.mp4', cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (frames[0].shape[1], frames[0].shape[0]))
for f_ in frames: vw.write(f_)
vw.release(); last = traj[-1][:a.leaves * nv].reshape(a.leaves, nv, 3); flipped = int(sum(np.median(last[i][:, 0]) < 0 for i in range(a.leaves)))
print(f'[book] {len(frames)} frames; leaves now on the left (flipped): {flipped}/{a.leaves} -> {a.out}/demo.mp4, traj.npz', flush=True)
app.close()
