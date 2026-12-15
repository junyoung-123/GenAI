"""Isaac Sim demo of a jointed-parts asset (build_parts_articulated.py), any object: run on its own after the pipeline.
Loads <artic dir>/articulated.usda and joints.json (the measured joints and their openings), then opens the chains one after
another and closes them in reverse through their joint drives: the odd part (one of its kind, e.g. a thumb) swings at the
joint it shares with the base, the others straighten link by link. Two cameras (the side the parts hang off, and along the
joint axes), saved side by side as an MP4; prints the angle each joint reached.
Usage: ~/isaacsim/python.sh parts_demo.py <artic dir> <collision.ply> <gs .usdz (render settings)> <out.mp4> [--frames-per-part 30]"""
import os, re, json, math, zipfile, argparse, numpy as np, trimesh
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('artic', 'mesh', 'gs', 'out')]; ap.add_argument('--frames-per-part', type=int, default=30); ap.add_argument('--dome', type=float, default=-1, help='dome intensity (the pipeline\'s colour check); -1 = as in the asset'); ap.add_argument('--pt', type=int, default=0, help='path tracing with this many samples per pixel (0 = real time)'); a = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 960, 'height': 720})
import carb, omni.usd, omni.timeline, omni.replicator.core as rep, cv2
from pxr import Usd, UsdGeom, UsdPhysics, Gf
joints = json.load(open(f'{a.artic}/joints.json')); J = {jd['name']: jd for jd in joints}; names = [jd['name'] for jd in joints]
roots = [n for n in names if J[n]['parent'] == 'base']; chain = {r: [r] for r in roots}
for n in names:
    if J[n]['parent'] != 'base':
        r = n
        while J[r]['parent'] != 'base': r = J[r]['parent']
        chain[r].append(n)
pv0 = {r: np.array(J[r]['pivot']) for r in roots}
first = max(roots, key=lambda r: np.mean([np.linalg.norm(pv0[r] - pv0[q]) for q in roots if q != r])) if len(roots) > 2 else roots[0]
ty = {r: re.sub(r'_\d+(_s\d+)?$', '', r) for r in roots}; one = [r for r in roots if sum(t == ty[r] for t in ty.values()) == 1]
if len(roots) > 2 and len(one) == 1: first = one[0]                                # the odd one out by its type (one thumb among fingers)
s = carb.settings.get_settings(); txt = zipfile.ZipFile(a.gs).read('default.usda').decode()
for t, k_, v_ in re.findall(r'(int|bool|float|string) "([^"]+)" = ([^\n]+)', txt):
    s.set('/' + k_.replace(':', '/'), v_.strip('"') if t == 'string' else (bool(int(v_)) if t == 'bool' else (int(v_) if t == 'int' else float(v_))))
if a.pt: s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', True)
ctx = omni.usd.get_context(); ctx.open_stage(os.path.abspath(f'{a.artic}/articulated.usda')); st = ctx.get_stage()
if a.dome > 0 and st.GetPrimAtPath('/World/dome').IsValid():
    from pxr import UsdLux; UsdLux.DomeLight(st.GetPrimAtPath('/World/dome')).GetIntensityAttr().Set(a.dome)   # lit meshes (plates, backing) ~ the Gaussians
for _ in range(10): app.update()
drives = {n: UsdPhysics.DriveAPI(st.GetPrimAtPath(f'/World/obj/joint_{n}'), 'angular') for n in names}
V = trimesh.load(a.mesh, force='mesh', process=False).vertices; ctr = (V.min(0) + V.max(0)) / 2; bottom = V[:, 1].min()
TW = np.eye(4); TW[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; TW[:3, 3] = [-ctr[0], ctr[2], -bottom]   # as in build_parts_articulated.py
Vw = V @ TW[:3, :3].T + TW[:3, 3]; c = (Vw.min(0) + Vw.max(0)) / 2; h = np.ptp(Vw[:, 2])
def cam(name, d):
    cm = UsdGeom.Camera.Define(st, f'/World/{name}'); cm.CreateFocalLengthAttr(35); cm.CreateHorizontalApertureAttr(20.955); cm.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
    tc = c + np.array([0, 0, 0.3 * h]); cm.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(tc + d)), Gf.Vec3d(*tc), Gf.Vec3d(0, 0, 1)).GetInverse()); return str(cm.GetPath())   # room above for opened parts
tipdir = np.mean([np.array(jd['pivot']) for jd in joints], 0) @ TW[:3, :3].T + TW[:3, 3] - c; tipdir[2] = 0; tipdir /= max(np.linalg.norm(tipdir), 1e-9)
side = np.cross([0, 0, 1], tipdir)
axm = np.mean([np.array(q['axis']) * np.sign(np.array(q['axis']) @ np.array(joints[0]['axis'])) for q in joints], 0) @ TW[:3, :3].T; axm[2] = 0; axm /= max(np.linalg.norm(axm), 1e-9)
if axm @ side < 0: axm = -axm
camA = cam('camA', tipdir * 3.4 * h + np.array([0, 0, 0.9 * h])); camB = cam('camB', axm * 3.0 * h + np.array([0, 0, 0.7 * h]))
rA, rB = rep.create.render_product(camA, (720, 720)), rep.create.render_product(camB, (720, 720))
aA, aB = rep.AnnotatorRegistry.get_annotator('rgb'), rep.AnnotatorRegistry.get_annotator('rgb'); aA.attach([rA]); aB.attach([rB])
tl = omni.timeline.get_timeline_interface(); tl.play()
for _ in range(60): app.update()
frames = []
def grab():
    rep.orchestrator.step(rt_subframes=max(2, a.pt // 4), pause_timeline=False); A_, B_ = aA.get_data(), aB.get_data()
    if A_ is not None and B_ is not None and len(A_): frames.append(np.hstack([cv2.cvtColor(np.asarray(A_)[..., :3], cv2.COLOR_RGB2BGR), cv2.cvtColor(np.asarray(B_)[..., :3], cv2.COLOR_RGB2BGR)]))
Rm = lambda n: np.array(UsdGeom.Xformable(st.GetPrimAtPath(f'/World/obj/{n}')).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractRotationMatrix())
R0 = {n: Rm(n) for n in names}; reached = {}
cen = {r: np.mean([np.array(J[n]['pivot']) for n in chain[r]], 0) for r in roots}   # a chain's place: the mean of its joints (one pivot can sit off)
rest = [r for r in roots if r != first]                                            # the odd part first, then the others along the row they form,
if len(rest) > 1:                                                                  # starting from the odd part's side (thumb, index, middle, ...)
    X = np.array([cen[r] for r in rest]); c0 = X.mean(0); d0 = np.linalg.svd(X - c0)[2][0]
    if (cen[first] - c0) @ d0 < 0: d0 = -d0
    rest = sorted(rest, key=lambda r: -((cen[r] - c0) @ d0))
order = [first] + rest; print('[parts-demo] order:', [chain[r] for r in order], flush=True)
moving = lambda r: chain[r][:1] if r == first else chain[r]                        # the odd part swings at the joint it shares with the base
nf = a.frames_per_part
for _ in range(10): app.update(); grab()
for r in order:
    for u in np.linspace(0, 1, nf):
        for n in moving(r): drives[n].GetTargetPositionAttr().Set(float(u * J[n]['open_deg']))
        app.update(); grab()
    for n in chain[r]: reached[n] = round(math.degrees(math.acos(np.clip((np.trace(R0[n].T @ Rm(n)) - 1) / 2, -1, 1))), 1)
for _ in range(20): app.update(); grab()
for r in order[::-1]:
    for u in np.linspace(1, 0, nf):
        for n in moving(r): drives[n].GetTargetPositionAttr().Set(float(u * J[n]['open_deg']))
        app.update(); grab()
for _ in range(20): app.update(); grab()
tl.pause(); vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), 20, (frames[0].shape[1], frames[0].shape[0]))
for f_ in frames: vw.write(f_)
vw.release(); cv2.imwrite(a.out.replace('.mp4', '_open.jpg'), frames[10 + nf * len(order) + 10])
print('[parts-demo] opened angle reached (deg):', reached, flush=True); print(f'[parts-demo] {len(frames)} frames -> {a.out}', flush=True)
app.close()
