"""Colour check of an interactive asset (build_articulated.py) against the photos, from the REAL capture cameras.
The asset mixes unlit Gaussians (body, lid) with lit textured meshes (face, keys); the meshes' brightness depends on the
dome light. Renders each camera at several dome intensities, measures photo / render brightness on the textured face and
on the Gaussian body separately, and picks the dome intensity that makes the face match the photos.
The textured region is every photo-textured plate (flat_plates.py), the same for every object; without plates the dome
stays at --default (nothing lit to match).
Usage: ~/isaacsim/python.sh artic_colour_check.py <asset.usda> <gs .usdz (render settings)> <cams.npz> <frames dir> <masks dir>
         <plates.json> <out_dir> --frames F1,F2,.. [--domes 1000,1600,2200,3000]"""
import argparse, os, re, json, zipfile, numpy as np, cv2
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('usda', 'gs', 'cams', 'fdir', 'mdir', 'plates', 'out')]; ap.add_argument('--default', type=float, default=2000); ap.add_argument('--face', default='', help='face.json: with plates not drawn, the plate the lit moving parts sit on')
ap.add_argument('--frames', required=True); ap.add_argument('--domes', default='1000,1600,2200,3000'); ap.add_argument('--set', action='append', default=[], help='extra render setting key=value (e.g. rtx/rendermode=PathTracing)'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
from isaacsim import SimulationApp
W, H = 1920, 1080; app = SimulationApp({'headless': True, 'width': W, 'height': H})
import carb, omni.usd, omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdLux, Gf
s = carb.settings.get_settings(); txt = zipfile.ZipFile(a.gs).read('default.usda').decode()
for t, k, v in re.findall(r'(int|bool|float|string) "([^"]+)" = ([^\n]+)', txt):
    s.set('/' + k.replace(':', '/'), v.strip('"') if t == 'string' else (bool(int(v)) if t == 'bool' else (int(v) if t == 'int' else float(v))))
for kv in a.set:
    k_, v_ = kv.split('=', 1); s.set('/' + k_.lstrip('/'), int(v_) if v_.lstrip('-').isdigit() else v_)
ctx = omni.usd.get_context(); ctx.open_stage(os.path.abspath(a.usda)); st = ctx.get_stage()
for _ in range(10): app.update()
ROOT = '/World/object' if st.GetPrimAtPath('/World/object').IsValid() else '/World/obj'
TW = np.array(UsdGeom.Xformable(st.GetPrimAtPath(ROOT)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
os.makedirs(a.out, exist_ok=True); PL = json.load(open(a.plates))['plates'] if os.path.exists(a.plates) else []
if os.path.exists(a.plates) and not json.load(open(a.plates)).get('draw', True):    # plates not drawn: only the moving small parts on the face plate are lit (keys ...)
    fp_ = json.load(open(a.face))['plate'] if a.face and os.path.exists(a.face) else None; PL = [p_ for p_ in PL if p_['i'] == fp_]
if not PL:
    json.dump(dict(best_dome=a.default, note='no photo-textured plates: nothing lit to match, default dome'), open(f'{a.out}/colour.json', 'w'), indent=1); print('[colour] no plates: dome', a.default, flush=True); app.close(); raise SystemExit
POLYS = []
for p_ in PL:                                                                       # every plate's outline in 3D
    c0, e1, e2 = (np.array(p_[k]) for k in ('origin', 'e1', 'e2')); sm = p_['mm'] / 1000; fm = cv2.imread(p_['mask'], 0) > 127
    cn, _ = cv2.findContours(fm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); poly = max(cn, key=cv2.contourArea)[:, 0].astype(float)
    POLYS.append((c0 + np.outer(poly[:, 0] * sm, e1) + np.outer(poly[:, 1] * sm, e2), np.array(p_['n'])))
st.GetPrimAtPath('/World/table').SetActive(False)                               # photos: the object alone is compared (masks)
C = np.load(a.cams); fidx = [int(f) for f in C['full_idx']]; cams = []
FR_ = [int(v) for v in a.frames.split(',')]
for p_ in PL:                                                                       # and the frame that sees each plate best (a plate may be out of the whole-object views)
    f_ = next((int(x) for x in p_['frames'] if int(x) in fidx and os.path.exists(f'{a.mdir}/{int(x):06d}.png')), None)
    if f_ is not None and f_ not in FR_: FR_.append(f_)
for f in FR_:
    j = fidx.index(f); V = C['viewmat'][j]; K = C['K'][j]; c2w = np.linalg.inv(V) @ np.diag([1, -1, -1, 1.]); M = TW @ c2w
    cam = UsdGeom.Camera.Define(st, f'/World/ck_{f}'); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(20.955 * H / W)
    cam.CreateFocalLengthAttr(K[0, 0] * 20.955 / W); cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100)); cam.AddTransformOp().Set(Gf.Matrix4d(M.T.tolist()))
    face = np.zeros((H, W), np.uint8)
    for P3, pn in POLYS:
        q_ = P3 @ V[:3, :3].T + V[:3, 3]; camc = -V[:3, :3].T @ V[:3, 3]
        if (q_[:, 2] < 0.02).any() or pn @ (camc - P3.mean(0)) <= 0: continue          # plates facing away from this camera
        uv = q_ @ K.T; uv = uv[:, :2] / uv[:, 2:]; cv2.fillPoly(face, [np.round(uv).astype(np.int32)], 1)
    obj = cv2.imread(f'{a.mdir}/{f:06d}.png', 0) > 127; er = lambda x: cv2.erode(x.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ph = cv2.imread(f'{a.fdir}/{f:06d}.jpg'); light = cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY) > 120   # body = the light shell (the dark screen reflects the room)
    cams.append((f, str(cam.GetPath()), er(face & obj), er(obj & ~cv2.dilate(face, np.ones((25, 25), np.uint8)).astype(bool)) & light, ph))
for _ in range(20): app.update()
rps = [rep.create.render_product(p_, (W, H)) for _, p_, *_ in cams]; ann = []
for rp in rps: an = rep.AnnotatorRegistry.get_annotator('rgb'); an.attach([rp]); ann.append(an)
dome = UsdLux.DomeLight(st.GetPrimAtPath('/World/dome')); res = {}
def run(dv):
    dome.GetIntensityAttr().Set(dv)
    for _ in range(30): app.update()
    rep.orchestrator.step(rt_subframes=16); r = []
    for (f, _, mf, mb, ph), an in zip(cams, ann):
        im = cv2.cvtColor(np.asarray(an.get_data())[..., :3], cv2.COLOR_RGB2BGR); cv2.imwrite(f'{a.out}/d{int(dv)}_{f}.jpg', np.hstack([ph, im]))
        r.append([float(ph[mf].mean() / max(im[mf].mean(), 1)), float(ph[mb].mean() / max(im[mb].mean(), 1))] + [float(ph[mb][:, c].mean() / max(im[mb][:, c].mean(), 1)) for c in (2, 1, 0)])
    res[int(dv)] = dict(face_photo_over_render=round(float(np.nanmedian([x[0] for x in r])), 3), body_photo_over_render=round(float(np.nanmedian([x[1] for x in r])), 3), body_rgb=[round(float(np.median([x[k] for x in r])), 3) for k in (2, 3, 4)])
    print(f'[colour] dome {int(dv)}: {res[int(dv)]}', flush=True)
run(float(a.domes.split(',')[0]))                                                 # warm-up (textures streamed, renderer settled): overwritten below
for dv in [float(x) for x in a.domes.split(',')]: run(dv)
fin = lambda: [k for k in res if np.isfinite(res[k]['face_photo_over_render']) and res[k]['face_photo_over_render'] > 0]
for _ in range(3):                                                                # best at the end of the range: go further (rendered brightness ~ dome intensity)
    if not fin(): break                                                           # no plate in view of these cameras
    best = min(fin(), key=lambda k: abs(np.log(res[k]['face_photo_over_render']))); rt = res[best]['face_photo_over_render']
    if abs(np.log(rt)) < 0.03 or (min(res) < best < max(res)): break
    dv = float(np.clip(round(best * rt / 100) * 100, 1000, 4000))
    if int(dv) in res: break
    run(dv)
best = min(fin(), key=lambda k: abs(np.log(res[k]['face_photo_over_render']))) if fin() else int(a.default)
res['best_dome'] = best; json.dump(res, open(f'{a.out}/colour.json', 'w'), indent=1); print('[colour] best dome', best, flush=True); app.close()
