"""Isaac Sim asset of a RIGID object from ONE photo (sf_object.sh, one-photo input): the shape from soft_shape.py (AI shape from the
photo, measured size, the photo projected on it) as a rigid body: visual mesh with the photo texture, collision by convex
decomposition of the same mesh, mass measured (product sheet, scale) or the VLM's estimate (marked).
Demo (the same for any object): it is set down on a table (dropped 3 cm), a hand (a palm-sized kinematic block, 5 x 10 x 18 cm)
pushes it from the side at the height of its centre of mass (as a person moves a thing) and pulls back: it slides or tips over, as its shape, mass and friction make it.
Also a 360-degree turn around it at rest (the asset as Isaac renders it).
Writes <out dir>/rigid.usda (the asset), demo.mp4 (two cameras), traj.npz (its vertices per frame: the mesh video), turn360.mp4, rigid.json
Usage: ~/isaacsim/python.sh photo_rigid.py <shape dir (shape.npz, shape_tex.png)> <mass.json ({"mass_kg", "mass_source"})> <out dir> [--seconds 4.5] [--pt 0]"""
import os, json, argparse, shutil, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('shape'); ap.add_argument('mass'); ap.add_argument('out')
ap.add_argument('--seconds', type=float, default=4.5); ap.add_argument('--fps', type=int, default=30); ap.add_argument('--size', type=int, default=640)
ap.add_argument('--turn-frames', type=int, default=96); ap.add_argument('--friction', type=float, default=0.5, help='general knowledge (a table top)')
ap.add_argument('--push', type=int, default=0, help='1: a hand pushes it from the side in the demo (default: set down and left standing; the user: no pushing, no hand)'); ap.add_argument('--push-at', type=float, default=-1, help='push height, share of its height (default: its centre of mass)'); ap.add_argument('--dome', type=float, default=1500); ap.add_argument('--pt', type=int, default=32, help='path-traced samples per pixel (light from all round: shadows in recesses); 0: real-time RTX'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': a.size, 'height': a.size})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep, cv2, trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdLux, Sdf, Gf, Vt, PhysxSchema
s = carb.settings.get_settings()
if a.pt: s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', True)
SH = np.load(f'{a.shape}/shape.npz'); Vs, F, UV = SH['V'], SH['F'], SH['UV']; shutil.copy(f'{a.shape}/shape_tex.png', f'{a.out}/shape_tex.png')
M = json.load(open(a.mass)); mass = float(M['mass_kg'])
TW = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                                 # shape frame (y up, z to the photo's camera) -> world z up, the front facing -y
Vw = Vs @ TW.T; Vw -= [(Vw[:, 0].min() + Vw[:, 0].max()) / 2, (Vw[:, 1].min() + Vw[:, 1].max()) / 2, Vw[:, 2].min()]   # standing on z = 0, centred
ext = np.ptp(Vw, 0); L = float(ext.max()); H_ = float(ext[2]); DROP = 0.03
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, '/World'); st.SetDefaultPrim(st.GetPrimAtPath('/World'))
scene = UsdPhysics.Scene.Define(st, '/World/physicsScene'); scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).GetTimeStepsPerSecondAttr().Set(120)
dome = UsdLux.DomeLight.Define(st, '/World/dome'); dome.CreateIntensityAttr(a.dome)
hdr = os.path.expanduser('~/isaacsim/') + 'extscache/omni.kit.widget.material_preview-1.0.16/data/photo_studio_01_4k.hdr'
if os.path.exists(hdr): dome.CreateTextureFileAttr(hdr)
tb = UsdGeom.Cube.Define(st, '/World/table'); tb.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(tb).SetScale(Gf.Vec3f(6 * L, 6 * L, 0.02)); UsdGeom.XformCommonAPI(tb).SetTranslate(Gf.Vec3d(0, 0, -0.01))
tb.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.85, 0.85)]); UsdPhysics.CollisionAPI.Apply(tb.GetPrim())
pm = UsdShade.Material.Define(st, '/World/Looks/contact'); pa = UsdPhysics.MaterialAPI.Apply(pm.GetPrim()); pa.CreateStaticFrictionAttr(a.friction); pa.CreateDynamicFrictionAttr(a.friction); pa.CreateRestitutionAttr(0.05)
UsdShade.MaterialBindingAPI.Apply(tb.GetPrim()).Bind(pm, UsdShade.Tokens.weakerThanDescendants, 'physics')
# --- the asset: rigid body, visual mesh with the photo texture, convex-decomposition collision of the same mesh, mass -------------
obj = UsdGeom.Xform.Define(st, '/World/object'); UsdGeom.XformCommonAPI(obj).SetTranslate(Gf.Vec3d(0, 0, DROP))
mesh = UsdGeom.Mesh.Define(st, '/World/object/mesh')
mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vw.astype(np.float32))); mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F))); mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(F.ravel().tolist()))
mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
mt = UsdShade.Material.Define(st, '/World/Looks/object'); sh = UsdShade.Shader.Define(st, '/World/Looks/object/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
tx = UsdShade.Shader.Define(st, '/World/Looks/object/tex'); tx.CreateIdAttr('UsdUVTexture'); tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(f'{a.out}/shape_tex.png'))
rd = UsdShade.Shader.Define(st, '/World/Looks/object/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb'); sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.5)
mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface'); UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mt)
# centre of mass: uniform density over the filled shape, unless that would not stand: the photo shows it standing on its footprint, so its
# mass is not uniform (a heavy base: marble under a brass arm); then the centre of mass is moved inside the footprint (marked)
vox = trimesh.Trimesh(Vw, F, process=False).voxelized(L / 96).fill(); P_ = vox.points; com = P_.mean(0)
foot = Vw[Vw[:, 2] < 0.01 + 0.02 * H_][:, :2]; com_note = 'uniform density (filled voxels)'
bs_ = float(M.get('base_share', 0) or 0)                                                 # the base it stands on (bottom layers up to where the cross-section
k_ = np.round((P_[:, 2] - P_[:, 2].min()) / (L / 96)).astype(int); c_ = np.bincount(k_); mx_, kb_ = 0, len(c_)   # falls under 40% of the widest below):
for i_, ci_ in enumerate(c_):                                                            # its share of the weight from the VLM, the rest uniform
    mx_ = max(mx_, ci_)
    if ci_ < 0.4 * mx_ and i_ * L / 96 < 0.5 * H_: kb_ = i_; break
if kb_ < len(c_) and 0 < bs_ <= 1 and (k_ < kb_).any() and (k_ >= kb_).any():
    base_ = k_ < kb_; com = bs_ * P_[base_].mean(0) + (1 - bs_) * P_[~base_].mean(0)
    com_note = f'base (lowest {kb_ * L / 96 * 1000:.0f} mm) {bs_:.0%} of the weight ({M.get("base_share_source", "VLM")}), the rest uniform'
try:
    from scipy.spatial import ConvexHull, Delaunay
    hull = foot[ConvexHull(foot).vertices]; fc = hull.mean(0); inner = fc + 0.6 * (hull - fc)   # 60% of the footprint around its centre: a safe stance
    if Delaunay(inner).find_simplex(com[:2]) < 0:
        lo_, hi_ = 0.0, 1.0                                                              # the point on the line com -> footprint centre where it enters the inner footprint
        for _ in range(30):
            md = (lo_ + hi_) / 2; lo_, hi_ = (md, hi_) if Delaunay(inner).find_simplex(fc + md * (com[:2] - fc)) >= 0 else (lo_, md)   # inside: go further out
        new = fc + lo_ * (com[:2] - fc); com_note = (f'moved {np.linalg.norm(new - com[:2]) * 1000:.0f} mm into the footprint: uniform density would tip it over, '
                                                    f'but it stands in the photo (mass not uniform: a heavier base)'); com = np.r_[new, com[2]]
except Exception as e: com_note += f' (footprint not found: {e})'
UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim()); ma = UsdPhysics.MassAPI.Apply(obj.GetPrim()); ma.CreateMassAttr(mass); ma.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
print(f'[photo-rigid] centre of mass {np.round(com * 1000).astype(int).tolist()} mm: {com_note}', flush=True)
UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()); UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexDecomposition')
cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh.GetPrim()); cd.CreateMaxConvexHullsAttr(32); cd.CreateHullVertexLimitAttr(64); cd.CreateVoxelResolutionAttr(500000)
UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(pm, UsdShade.Tokens.weakerThanDescendants, 'physics')
st.Export(f'{a.out}/rigid.usda')                                                        # the asset (with its table and light), before the demo
# --- the hand: a palm-sized kinematic block pushing from the -x side at push_at of the height --------------------------------------
PALM = np.array([0.05, 0.10, 0.18]); h_push = a.push_at * H_ if a.push_at > 0 else max(float(com[2]), PALM[2] / 2 + 0.01); zp = h_push + DROP; push_share = h_push / H_
xs_ = Vw[np.abs(Vw[:, 2] - h_push) < 0.06 * H_ + 0.01, 0]; x_contact = float(xs_.min() if len(xs_) else Vw[:, 0].min())   # its side at that height
x0 = x_contact - PALM[0] / 2 - 0.12; push = 0.12 + 0.35 * float(ext[0]) + 0.05
hand = UsdGeom.Cube.Define(st, '/World/hand'); hand.CreateSizeAttr(1.0); UsdGeom.XformCommonAPI(hand).SetScale(Gf.Vec3f(*map(float, PALM)))
hand.CreateDisplayColorAttr([Gf.Vec3f(0.80, 0.62, 0.50)]); UsdPhysics.CollisionAPI.Apply(hand.GetPrim()); UsdPhysics.RigidBodyAPI.Apply(hand.GetPrim()).CreateKinematicEnabledAttr(True)
def hand_x(t):                                                                          # wait 1.0 s (set down), push 1.2 s, pull back 0.8 s
    if t < 1.0: return x0
    if t < 2.2: e = (t - 1.0) / 1.2; return x0 + push * e * e * (3 - 2 * e)
    if t < 3.0: e = (t - 2.2) / 0.8; return x0 + push * (1 - e * e * (3 - 2 * e))
    return x0
UsdGeom.XformCommonAPI(hand).SetTranslate(Gf.Vec3d(x0, 0, zp))
if not a.push: st.RemovePrim('/World/hand')                                            # no hand at all (not in the turn, not in the demo)
def cam(name, eye, tgt):
    c_ = UsdGeom.Camera.Define(st, f'/World/{name}'); c_.CreateFocalLengthAttr(24); c_.CreateHorizontalApertureAttr(20.955); c_.CreateVerticalApertureAttr(20.955); c_.CreateClippingRangeAttr(Gf.Vec2f(0.005, 100))
    Mx = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse(); op = c_.AddTransformOp(); op.Set(Mx); return str(c_.GetPath()), np.array(Mx).T, op
R_ = max(L, H_); tgt = np.array([0.15 * R_, 0, 0.45 * H_])
cams = [cam('camA', tgt + R_ * np.array([0.9, -1.9, 0.7]), tgt), cam('camB', tgt + R_ * np.array([2.0, -0.4, 0.45]), tgt)]
camT = cam('camT', np.array([0, -2.2 * R_, 0.5 * H_ + 0.9 * R_]), np.array([0, 0, 0.45 * H_]))
rps = [rep.create.render_product(p, (a.size, a.size)) for p, _, _ in cams + [camT]]; ann = [rep.AnnotatorRegistry.get_annotator('rgb') for _ in rps]
for an, rp_ in zip(ann, rps): an.attach([rp_])
for _ in range(20): app.update()
# --- 360-degree turn at rest (before the physics) ----------------------------------------------------------------------------------
turn = []; ctr_ = np.array([0, 0, 0.45 * H_ + DROP])
for i in range(a.turn_frames):
    th = 2 * np.pi * i / a.turn_frames; eye = ctr_ + np.array([2.2 * R_ * np.sin(th), -2.2 * R_ * np.cos(th), 0.9 * R_])
    camT[2].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*ctr_), Gf.Vec3d(0, 0, 1)).GetInverse())
    rep.orchestrator.step(rt_subframes=max(2, a.pt // 4), pause_timeline=False); im_ = np.asarray(ann[2].get_data())[..., :3]
    if im_.size: turn.append(cv2.cvtColor(im_, cv2.COLOR_RGB2BGR))
if turn:
    vw = cv2.VideoWriter(f'{a.out}/turn360.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 24, (turn[0].shape[1], turn[0].shape[0]))
    for f_ in turn: vw.write(f_)
    vw.release()
# --- demo: set down, pushed, pulled back -------------------------------------------------------------------------------------------
tl = omni.timeline.get_timeline_interface(); tl.play(); app.update()
from omni.usd import get_world_transform_matrix
frames, traj, poses = [], [], []
import sim_clock; clk = sim_clock.Clock(app, tl)                                        # physics at each frame's own time
for f_ in range(int(a.seconds * a.fps)):
    t = f_ / a.fps
    if a.push: UsdGeom.XformCommonAPI(hand).SetTranslate(Gf.Vec3d(hand_x(t), 0, zp))
    clk.advance_to((f_ + 1) / a.fps)
    clk.render(max(2, a.pt // 4))
    ims = [np.asarray(an.get_data())[..., :3] for an in ann[:2]]
    if all(i.size for i in ims): frames.append(np.hstack([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in ims]))
    T4 = np.array(get_world_transform_matrix(obj.GetPrim())).T; poses.append(T4); traj.append((Vw @ T4[:3, :3].T + T4[:3, 3]).astype(np.float32))
tl.pause()
up0 = poses[0][:3, :3] @ [0, 0, 1]; up1 = poses[-1][:3, :3] @ [0, 0, 1]; tilt = float(np.degrees(np.arccos(np.clip(up1 @ [0, 0, 1], -1, 1))))
moved = float(np.linalg.norm(poses[-1][:2, 3] - poses[0][:2, 3]))
VMs, Ks = [], []
for _, C2W, _ in cams: VMs.append(np.linalg.inv(C2W @ np.diag([1, -1, -1, 1]))); fx = 24 / 20.955 * a.size; Ks.append(np.array([[fx, 0, a.size / 2], [0, fx, a.size / 2], [0, 0, 1]]))
np.savez(f'{a.out}/traj.npz', verts=np.array(traj, np.float32), F=F, viewmat=np.array(VMs, np.float32), K=np.array(Ks, np.float32), W=a.size, H=a.size, fps=a.fps)
vw = cv2.VideoWriter(f'{a.out}/demo.mp4', cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (frames[0].shape[1], frames[0].shape[0]))
for f_ in frames: vw.write(f_)
vw.release()
info = dict(size_mm=np.round(ext * 1000).tolist(), mass_kg=mass, mass_source=M.get('mass_source', ''), centre_of_mass_mm=np.round(com * 1000).tolist(), centre_of_mass_source=com_note,
            rest_tilt_deg=round(float(np.degrees(np.arccos(np.clip((poses[min(len(poses) - 1, int(0.9 * a.fps))][:3, :3] @ [0, 0, 1])[2], -1, 1)))), 1), collision='convex decomposition (up to 32 hulls) of the visual mesh',
            friction=a.friction, friction_source='general knowledge', push=dict(height_share=round(push_share, 3), palm_m=PALM.tolist(), travel_m=round(push, 3)) if a.push else None,
            result=dict(tilt_deg=round(tilt, 1), slid_m=round(moved, 3), tipped_over=bool(tilt > 45)))
json.dump(info, open(f'{a.out}/rigid.json', 'w'), indent=1)
print(f'[photo-rigid] {np.round(ext * 1000).astype(int).tolist()} mm, {mass:.2f} kg ({M.get("mass_source", "")}); {"set down, no push" if not a.push else ""} pushed at {push_share:.0%} of the height ({"centre of mass" if a.push_at <= 0 else "given"}): '
      f'tilt {tilt:.0f} deg, slid {moved * 1000:.0f} mm{" (tipped over)" if tilt > 45 else ""}; {len(frames)} frames, turn {len(turn)} -> {a.out}', flush=True)
app.close()
