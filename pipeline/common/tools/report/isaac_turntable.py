"""360-degree turntable of an Isaac Sim asset as it renders in the simulator (Gaussians + meshes): H.264 mp4 (out.mp4, encoded
with --ffmpeg; frames kept lossless until then) or animated GIF (out.gif, 256 colours: small, but banding and dither).
Usage: ~/isaacsim/python.sh isaac_turntable.py <asset.usda> <gs .usdz (render settings)> <out.mp4|gif> [--frames 144] [--fps 24] [--el 25] [--dome 2000] [--size 1080] [--ffmpeg path]"""
import argparse, os, re, zipfile, math, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('usda'); ap.add_argument('gs'); ap.add_argument('out'); ap.add_argument('--frames', type=int); ap.add_argument('--fps', type=float); ap.add_argument('--ffmpeg', default='ffmpeg'); ap.add_argument('--el', type=float, default=25)
ap.add_argument('--denoise', type=int, default=0); ap.add_argument('--dome', type=float, default=2000); ap.add_argument('--size', type=int); ap.add_argument('--dist', type=float, default=2.6); ap.add_argument('--min-px-mm', type=float, default=0, help='never magnify past the capture: one render pixel at least this many mm on the object (the photos\' pixel there); a small object is shown smaller rather than blurred'); ap.add_argument('--pt', type=int, default=0, help='path tracing with this many samples per pixel (0 = the asset\'s real-time mode)'); a = ap.parse_args()
mp4 = a.out.endswith('.mp4'); a.frames = a.frames or (144 if mp4 else 96); a.fps = a.fps or (24 if mp4 else 11); a.size = a.size or (1080 if mp4 else 600)   # GIF: the old small default
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': a.size, 'height': a.size})
import carb, omni.usd, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, Gf
s = carb.settings.get_settings()
def rs():                                                                          # the asset's renderer settings
    txt = zipfile.ZipFile(a.gs).read('default.usda').decode()
    for t, k, v in re.findall(r'(int|bool|float|string) "([^"]+)" = ([^\n]+)', txt):
        s.set('/' + k.replace(':', '/'), v.strip('"') if t == 'string' else (bool(int(v)) if t == 'bool' else (int(v) if t == 'int' else float(v))))
rs()
ctx = omni.usd.get_context(); ctx.open_stage(os.path.abspath(a.usda)); st = ctx.get_stage()
for _ in range(5): app.update()
# (setting them again after the stage load, tonemap op 2, was tried: flat grey whites, the user found it clearly worse; the load's ACES stays)
from pxr import UsdPhysics
for p_ in [p_ for p_ in st.Traverse() if p_.IsA(UsdPhysics.Scene)]: p_.SetActive(False)   # the asset as built (captured pose): no simulation while it turns
for _ in range(10): app.update()
tb = st.GetPrimAtPath('/World/table')
if tb.IsValid(): tb.SetActive(False)
dm = st.GetPrimAtPath('/World/dome')
if dm.IsValid(): UsdLux.DomeLight(dm).GetIntensityAttr().Set(a.dome)
pts = []                                                                            # object extent from its meshes (collision meshes are invisible but placed)
for p in st.Traverse():
    if p.IsA(UsdGeom.Mesh) and not str(p.GetPath()).startswith('/World/table'):
        P = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or []);
        if len(P): M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T; pts.append(P @ M[:3, :3].T + M[:3, 3])
P = np.vstack(pts); c = (P.min(0) + P.max(0)) / 2; R = np.linalg.norm(P.max(0) - P.min(0)) / 2
cam = UsdGeom.Camera.Define(st, '/World/tt_cam'); cam.CreateFocalLengthAttr(35); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(20.955); cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
op = cam.AddTransformOp(); rp = rep.create.render_product('/World/tt_cam', (a.size, a.size)); an = rep.AnnotatorRegistry.get_annotator('rgb'); an.attach([rp])
frames = []; el = math.radians(a.el)
s.set('/rtx/post/histogram/enabled', False)
if a.pt:                                                                            # path tracing: more samples per pixel, cleaner edges of Gaussians and meshes
    s.set('/rtx/rendermode', 'PathTracing'); s.set('/rtx/pathtracing/spp', a.pt); s.set('/rtx/pathtracing/totalSpp', a.pt); s.set('/rtx/pathtracing/optixDenoiser/enabled', a.denoise)  # denoiser off by default: it smears the Gaussians' fine detail (robot hand: 256 spp, no denoiser, sharp and clean)                                         # fixed exposure: no brightness drift between frames
def place(i):
    az = 2 * math.pi * i / a.frames; d = max(a.dist * R, a.min_px_mm / 1000 * a.size / (20.955 / 35)); eye = c + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*c), Gf.Vec3d(0, 0, 1)).GetInverse())
place(0)
for _ in range(20): app.update(); rep.orchestrator.step(rt_subframes=8, pause_timeline=False)   # warm-up (textures streamed, renderer settled): not recorded,
for i in range(a.frames):                                                           # else the loop jumps where the first frames meet the last
    place(i)
    for _ in range(4): app.update()
    rep.orchestrator.step(rt_subframes=max(8, a.pt // 4), pause_timeline=False); frames.append(np.asarray(an.get_data())[..., :3].copy())
from PIL import Image
ims = [Image.fromarray(f) for f in frames]
if mp4:                                                          # lossless frames -> H.264 (web-playable, about 1 MB per second)
    import tempfile, subprocess, shutil; td = tempfile.mkdtemp()
    for i, im in enumerate(ims): im.save(f'{td}/{i:04d}.png')
    subprocess.run([a.ffmpeg, '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', f'{td}/%04d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16',
                    '-preset', 'slow', '-movflags', '+faststart', a.out], check=True); shutil.rmtree(td)
else: ims[0].save(a.out, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
print(f'[turntable] {len(ims)} frames {a.size} px -> {a.out}', flush=True); app.close()
