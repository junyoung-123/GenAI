"""Isaac Sim check of a NuRec USDZ asset (3DGS + collision mesh) in the AR frame (y up, metres):
  1. colour: render from REAL capture cameras (cams.npz) under several tone-mapping settings, so the Isaac image can be
     compared with the photo (and the 3DGS render) pixel for pixel
  2. physics: the asset as a rigid body dropped 5 cm onto a table, simulated, final pose reported and rendered
The asset is rotated to z-up and placed with its lowest point on the table (z = 0).
Usage: ~/isaacsim/python.sh isaac_check.py <asset.usdz> <out_dir> --cams cams.npz --frames F1,F2 [--physics 1]"""
import argparse, os, math, json, zipfile, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('usdz'); ap.add_argument('out'); ap.add_argument('--cams', required=True); ap.add_argument('--frames', required=True)
ap.add_argument('--mesh', required=True, help='the collision mesh in the AR frame (to find the floor and centre)'); ap.add_argument('--physics', type=int, default=1)
ap.add_argument('--tonemaps', default='usdz,0,1', help="'usdz' = the asset's own settings, or tonemap op numbers"); a = ap.parse_args()
import trimesh
Vm = trimesh.load(a.mesh, force='mesh').vertices; ctr = (Vm.min(0) + Vm.max(0)) / 2; bottom = Vm[:, 1].min()
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 1280, 'height': 720})
import carb, omni.usd, omni.replicator.core as rep
from pxr import UsdGeom, Gf, UsdLux, UsdPhysics, PhysxSchema, Usd
s = carb.settings.get_settings()
txt = zipfile.ZipFile(a.usdz).read('default.usda').decode(); base = {}
for t, k, v in re.findall(r'(int|bool|float|string) "([^"]+)" = ([^\n]+)', txt):
    base[k] = v.strip('"') if t == 'string' else (bool(int(v)) if t == 'bool' else (int(v) if t == 'int' else float(v)))
def apply(extra):
    for k, v in {**base, **extra}.items(): s.set('/' + k.replace(':', '/'), v)
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0); UsdGeom.Xform.Define(st, '/World')
# AR (x, y, z) -> Isaac (x, -z, y) + t : rotation about X by +90 deg, then translate
Rw = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]]); tw = np.array([-ctr[0], ctr[2], -bottom]); TW = np.eye(4); TW[:3, :3] = Rw; TW[:3, 3] = tw
x = UsdGeom.Xform.Define(st, '/World/asset'); x.AddTransformOp().Set(Gf.Matrix4d(TW.T.tolist())); x.GetPrim().GetReferences().AddReference(os.path.abspath(a.usdz))
g = UsdGeom.Cube.Define(st, '/World/table'); g.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.01)); g.AddScaleOp().Set(Gf.Vec3d(0.6, 0.45, 0.01)); g.CreateDisplayColorAttr([(0.85, 0.85, 0.85)])
UsdPhysics.CollisionAPI.Apply(g.GetPrim()); UsdLux.DomeLight.Define(st, '/World/dome').CreateIntensityAttr(1000)
C = np.load(a.cams); fidx = [int(f) for f in C['full_idx']]; W, H = 1920, 1080; os.makedirs(a.out, exist_ok=True); cams = []
for f in [int(v) for v in a.frames.split(',')]:
    j = fidx.index(f); V = C['viewmat'][j]; K = C['K'][j]; c2w = np.linalg.inv(V) @ np.diag([1, -1, -1, 1.])          # OpenCV -> USD camera axes
    M = TW @ c2w; cam = UsdGeom.Camera.Define(st, f'/World/cam_{f}'); ap_ = 20.955
    cam.CreateHorizontalApertureAttr(ap_); cam.CreateVerticalApertureAttr(ap_ * H / W); cam.CreateFocalLengthAttr(K[0, 0] * ap_ / W); cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    cam.AddTransformOp().Set(Gf.Matrix4d(M.T.tolist())); cams.append((f, str(cam.GetPath())))
for _ in range(20): app.update()
rps = [rep.create.render_product(p_, (W, H)) for _, p_ in cams]
for tm in a.tonemaps.split(','):
    apply({} if tm == 'usdz' else {'rtx:post:tonemap:op': int(tm)})
    w = rep.WriterRegistry.get('BasicWriter'); d = os.path.abspath(f'{a.out}/tm_{tm}'); w.initialize(output_dir=d, rgb=True); w.attach(rps)
    for _ in range(40): app.update()
    rep.orchestrator.step(rt_subframes=16); rep.orchestrator.wait_until_complete(); w.detach(); print(f'[isaac] colour check tonemap {tm} -> {d}', flush=True)
res = {}
if a.physics:
    apply({})
    prim = st.GetPrimAtPath('/World/asset'); UsdPhysics.RigidBodyAPI.Apply(prim); UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(1.3)
    for p_ in Usd.PrimRange(prim):
        if p_.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p_); UsdPhysics.MeshCollisionAPI.Apply(p_).CreateApproximationAttr('convexDecomposition')
    TW2 = TW.copy(); TW2[2, 3] += 0.05; prim.GetAttribute('xformOp:transform').Set(Gf.Matrix4d(TW2.T.tolist()))
    UsdPhysics.Scene.Define(st, '/World/physics').CreateGravityMagnitudeAttr(9.81)
    import omni.timeline; tl = omni.timeline.get_timeline_interface(); tl.play(); zs = []
    for k in range(240):
        app.update()
        if k % 20 == 0:
            m_ = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()); zs.append(round(float(m_.ExtractTranslation()[2]) * 1000, 1))
    tl.pause(); m_ = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    tilt = math.degrees(math.acos(np.clip((np.trace(m_[:3, :3].T @ TW[:3, :3]) - 1) / 2, -1, 1)))
    res = dict(drop_z_mm_over_time=zs, final_offset_mm=(np.round((m_[:3, 3] - TW[:3, 3]) * 1000, 1)).tolist(), tilt_deg=round(tilt, 2))
    w = rep.WriterRegistry.get('BasicWriter'); d = os.path.abspath(f'{a.out}/physics'); w.initialize(output_dir=d, rgb=True); w.attach(rps[:1])
    for _ in range(20): app.update()
    rep.orchestrator.step(rt_subframes=16); rep.orchestrator.wait_until_complete(); print('[isaac] physics', res, flush=True)
json.dump(res, open(f'{a.out}/physics.json', 'w')); app.close()
