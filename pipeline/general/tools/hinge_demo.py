"""Isaac Sim demo of a hinged interactive asset (build_articulated.py), any object: a kinematic probe (finger tip) presses a
few of its most common pressable parts one after another (real contact, the keys' springs push them back), then the panel is closed fully (or by --close-deg) and opened again through
its hinge drive. Two cameras (overview, close-up on the face), saved as one side-by-side MP4.
Usage: ~/isaacsim/python.sh hinge_demo.py <articulated.usda> <gs .usdz (render settings)> <out.mp4> [--keys 5]"""
import sys, os, math, re, zipfile, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('usda'); ap.add_argument('gs'); ap.add_argument('out'); ap.add_argument('--keys', type=int, default=5); ap.add_argument('--close-deg', type=float, default=-1, help='how far to close the panel (deg); default: fully closed (the hinge lower limit: measured opening, prior minimum)'); ap.add_argument('--dome', type=float, default=2200)
ap.add_argument('--pt', type=int, default=0, help='path tracing with this many samples per pixel (0 = real time)'); a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 960, 'height': 540})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
s = carb.settings.get_settings(); txt = zipfile.ZipFile(a.gs).read('default.usda').decode()
for t, k, v in re.findall(r'(int|bool|float|string) "([^"]+)" = ([^\n]+)', txt):
    s.set('/' + k.replace(':', '/'), v.strip('"') if t == 'string' else (bool(int(v)) if t == 'bool' else (int(v) if t == 'int' else float(v))))
if a.pt: s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', True)
ctx = omni.usd.get_context(); ctx.open_stage(os.path.abspath(a.usda)); st = ctx.get_stage()
for _ in range(10): app.update()
from pxr import UsdLux
UsdLux.DomeLight(st.GetPrimAtPath('/World/dome')).GetIntensityAttr().Set(a.dome)   # lit parts (keys) brightness ~ the baked 3DGS
W = lambda p: np.array(UsdGeom.Xformable(st.GetPrimAtPath(p)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
def top_centre(path):                                                           # world centre of a key's top face
    me = UsdGeom.Mesh(st.GetPrimAtPath(path + '/visual')); P = np.array(me.GetPointsAttr().Get()); M = W(path).T
    Pw = P @ M[:3, :3].T + M[:3, 3]; return np.r_[Pw[:, :2].mean(0), Pw[:, 2].max()]
_pp = [p for p in st.Traverse() if str(p.GetPath()).startswith('/World/object/parts/') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
_lab = lambda p: p.GetName().rsplit('_', 1)[0]; _common = max({_lab(p) for p in _pp}, key=lambda l: sum(_lab(p) == l for p in _pp)) if _pp else ''
keys = sorted([str(p.GetPath()) for p in _pp if _lab(p) == _common])   # the most common pressable part (keys on a keyboard, buttons on a panel ...)
tops = {k: top_centre(k) for k in keys}; pick = []
if len(keys) >= 3:                                                                  # no pressable parts: the demo only moves the panel
    ys = np.array([tops[k][1] for k in keys]); row = sorted([k for k in keys if abs(tops[k][1] - np.median(ys)) < 0.006], key=lambda k: tops[k][0])
    if len(row) >= 3: pick = [row[i] for i in np.unique(np.linspace(1, len(row) - 2, a.keys).astype(int))]
print('[demo] pressing', pick, flush=True)
probes = {}; path_of = {}
for j_, k in enumerate(pick):                                                   # one finger-tip per key: prismatic joint to the world, position drive (an actuator)
    t0 = tops[k]; P0 = Gf.Vec3d(t0[0], t0[1], t0[2] + 0.03); path = f'/World/probe_{j_}'
    sp = UsdGeom.Sphere.Define(st, path); sp.CreateRadiusAttr(0.006); sp.CreateDisplayColorAttr([(0.9, 0.3, 0.2)]); sp.AddTranslateOp().Set(P0)
    UsdPhysics.RigidBodyAPI.Apply(sp.GetPrim()); UsdPhysics.MassAPI.Apply(sp.GetPrim()).CreateMassAttr(0.02); UsdPhysics.CollisionAPI.Apply(sp.GetPrim())
    PhysxSchema.PhysxRigidBodyAPI.Apply(sp.GetPrim()).CreateDisableGravityAttr(True)
    jj = UsdPhysics.PrismaticJoint.Define(st, path + '_joint'); jj.CreateBody1Rel().SetTargets([path]); jj.CreateAxisAttr('Z')
    jj.CreateLocalPos0Attr(Gf.Vec3f(*map(float, P0))); jj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); jj.CreateLowerLimitAttr(-0.05); jj.CreateUpperLimitAttr(0.0)
    dv = UsdPhysics.DriveAPI.Apply(jj.GetPrim(), 'linear'); dv.CreateTypeAttr('force'); dv.CreateStiffnessAttr(3000.0); dv.CreateDampingAttr(30.0); dv.CreateTargetPositionAttr(0.0); dv.CreateMaxForceAttr(2.5)   # a finger press, at most 2.5 N
    probes[k] = dv; path_of[k] = path
ctr = np.mean([tops[k] for k in keys], 0) if keys else np.array(UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(st.GetPrimAtPath('/World/object/base')).ComputeAlignedRange().GetMidpoint())   # face centre (no parts: the base)
def cam(name, eye, look, f=24):
    c = UsdGeom.Camera.Define(st, f'/World/{name}'); c.CreateFocalLengthAttr(f); c.CreateHorizontalApertureAttr(20.955); c.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
    c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()); return str(c.GetPath())
camA = cam('camA', (0.0, -0.62, 0.42), (0, 0, 0.08)); camB = cam('camB', (ctr[0] + 0.05, ctr[1] - 0.17, ctr[2] + 0.045), (ctr[0], ctr[1] + 0.02, ctr[2]), 30)   # low close-up: keycaps standing above the deck
rA, rB = rep.create.render_product(camA, (960, 540)), rep.create.render_product(camB, (960, 540))
aA, aB = rep.AnnotatorRegistry.get_annotator('rgb'), rep.AnnotatorRegistry.get_annotator('rgb'); aA.attach([rA]); aB.attach([rB])
tl = omni.timeline.get_timeline_interface(); tl.play()
for _ in range(60): app.update()

frames = []; travel = []
def grab():
    rep.orchestrator.step(rt_subframes=max(2, a.pt // 4), pause_timeline=False)
    A, B = aA.get_data(), aB.get_data()
    if A is None or B is None or not len(A): return
    frames.append(np.hstack([cv2.cvtColor(np.asarray(A)[..., :3], cv2.COLOR_RGB2BGR), cv2.cvtColor(np.asarray(B)[..., :3], cv2.COLOR_RGB2BGR)]))
base = '/World/object/base'
for k in pick:                                                                  # press: approach, push 3 mm below the top, hold, lift
    t0 = tops[k]; z0 = top_centre(k)[2]; low = 0; plow = 1.0                   # measure the key's own top face (its frame origin is far away)
    dv = probes[k]
    for tz in list(np.linspace(0, -0.036, 25)) + [-0.036] * 10 + list(np.linspace(-0.036, 0, 15)):   # down to 3 mm below the key top, hold, up
        dv.GetTargetPositionAttr().Set(float(tz)); app.update(); grab()
        low = min(low, top_centre(k)[2] - z0); pz = np.array(UsdGeom.Xformable(st.GetPrimAtPath(path_of[k])).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())[2]; plow = min(plow, pz - 0.006 - z0)
    for _ in range(10): app.update()
    back = top_centre(k)[2] - z0; travel.append((k.split('/')[-1], round(low * 1000, 2), round(back * 1000, 2), round(plow * 1000, 1)))   # + lowest probe bottom vs the key top
hd = UsdPhysics.DriveAPI.Get(st.GetPrimAtPath('/World/object/hinge'), 'angular'); hd.GetStiffnessAttr().Set(5.0)
if a.close_deg < 0:                                                                 # fully closed: down to the hinge's lower limit (1 deg short: no contact flicker)
    a.close_deg = max(0.0, -UsdPhysics.RevoluteJoint(st.GetPrimAtPath('/World/object/hinge')).GetLowerLimitAttr().Get() - 1.0)
print(f'[demo] panel closes by {a.close_deg:.1f} deg and opens again', flush=True)
for tgt in list(np.linspace(0, -a.close_deg, 60)) + [-a.close_deg] * 15 + list(np.linspace(-a.close_deg, 0, 60)) + [0] * 10:
    hd.GetTargetPositionAttr().Set(float(tgt)); app.update(); grab()
tl.pause()
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), 20, (frames[0].shape[1], frames[0].shape[0]))
for f in frames: vw.write(f)
vw.release(); cv2.imwrite(a.out.replace('.mp4', '_mid.jpg'), frames[len(frames) // 4])
print('[demo] key press (min travel mm, after release mm, lowest probe bottom above the key top mm):', travel, flush=True); print(f'[demo] {len(frames)} frames -> {a.out}', flush=True); app.close()
