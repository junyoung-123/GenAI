"""Stage-by-stage figures of one sf_object.sh run, to see where quality is lost: one JPEG per stage group, real photo vs
result side by side where possible. Writes <out_dir>/stageNN_<name>.jpg and stages.json (captions + key numbers).
Usage: stage_report.py <work dir> <out_dir>"""
import os, sys, json, glob, numpy as np, cv2, trimesh
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
WD, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); rep = []
J = lambda p: json.load(open(p)) if os.path.exists(p) else {}
def fit_w(im, w): return cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])))
def grid(ims, cols, w=480):
    ims = [fit_w(i, w) for i in ims]; h = max(i.shape[0] for i in ims); ims = [np.vstack([i, np.full((h - i.shape[0], w, 3), 255, np.uint8)]) for i in ims]
    while len(ims) % cols: ims.append(np.full((h, w, 3), 255, np.uint8))
    return np.vstack([np.hstack(ims[r:r + cols]) for r in range(0, len(ims), cols)])
def label(im, t):
    im = im.copy(); cv2.rectangle(im, (0, 0), (min(im.shape[1], 30 + 14 * len(t)), 34), (255, 255, 255), -1); cv2.putText(im, t, (8, 25), 0, 0.8, (0, 0, 0), 2); return im
def save(name, im, cap): cv2.imwrite(f'{OUT}/{name}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 85]); rep.append(dict(file=f'{name}.jpg', caption=cap))
ren = pyrender.OffscreenRenderer(480, 480)
def render_mesh(path, up='y'):
    s = trimesh.load(path); m = s.to_geometry() if hasattr(s, 'to_geometry') else s; m = trimesh.Trimesh(m.vertices, m.faces, process=False)
    m.apply_translation(-m.bounds.mean(0)); R = np.linalg.norm(m.extents); S = pyrender.Scene(ambient_light=[0.4] * 3, bg_color=[255, 255, 255])
    S.add(pyrender.Mesh.from_trimesh(m, material=pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.6, 0.6, 0.62, 1], roughnessFactor=0.7)))
    eye = np.array([0.6, 0.55, 1.0]) * R * 1.25; z = eye / np.linalg.norm(eye); x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    P = np.eye(4); P[:3, :3] = np.stack([x, y, z], 1); P[:3, 3] = eye; S.add(pyrender.PerspectiveCamera(np.radians(40)), pose=P); S.add(pyrender.DirectionalLight(intensity=3), pose=P)
    return cv2.cvtColor(ren.render(S)[0], cv2.COLOR_RGB2BGR)
cap = f'{WD}/cap'; info = J(f'{cap}/capture.json'); sel = J(f'{cap}/frame_select.json')
fr = sorted(glob.glob(f'{cap}/frames_full/*.jpg')); pick = [fr[i] for i in np.linspace(0, len(fr) - 1, 6).astype(int)]
save('stage01_capture', grid([label(cv2.imread(p), os.path.basename(p)[:6]) for p in pick], 3), f"1. 촬영: 프레임 {len(fr)}장(전체 중 6장)")
if os.path.exists(f'{cap}/frame_select_coverage.png'):
    save('stage02_selection', fit_w(cv2.imread(f'{cap}/frame_select_coverage.png'), 960), f"2. 프레임 선정: 방향(가로)·높이(세로)별 선택 프레임. 사용 {len(sel.get('usable', []))}장")
C = np.load(f'{WD}/fit/cameras_corrected.npz'); pos = np.array([-v[:3, :3].T @ v[:3, 3] for v in C['viewmat']]); ctr = trimesh.load(f'{WD}/fit/mesh_fit.glb', force='mesh').bounds.mean(0)
pl = np.full((520, 520, 3), 255, np.uint8); xy = pos[:, [0, 2]] - ctr[[0, 2]]; sc = 240 / max(np.abs(xy).max(), 1e-6)
for p_ in xy: cv2.circle(pl, (int(260 + p_[0] * sc), int(260 + p_[1] * sc)), 3, (200, 80, 0), -1)
cv2.circle(pl, (260, 260), 6, (0, 0, 220), -1); bad = J(f'{WD}/fit/bad_frames.json').get('bad_camera_frames', [])
save('stage03_cameras', pl, f"3. 카메라 통일: 위에서 본 카메라 위치 {len(pos)}개(빨강 = 물체). 카메라 불량으로 제외 {len(bad)}장")
mk = sorted(glob.glob(f'{WD}/masks_all/*.png')); tiles = []
for p in [mk[i] for i in np.linspace(0, len(mk) - 1, 6).astype(int)]:
    f = os.path.basename(p)[:6]; im = cv2.imread(f'{cap}/frames_full/{f}.jpg'); m = cv2.imread(p, 0) > 127; ov = im.copy(); ov[~m] = (ov[~m] * 0.3).astype(np.uint8)
    cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cn, -1, (0, 255, 0), 4); tiles.append(label(ov, f))
save('stage04_masks', grid(tiles, 3), f"4. 물체 마스크(SAM3): 프레임 {len(mk)}장")
cands = J(f'{WD}/hy/candidates.json'); tiles = []
for c in (cands if isinstance(cands, list) else []):
    k = c['k']; inp = cv2.imread(f"{WD}/hy/cand_{k}/input_rgba.png"); pj = J(f'{WD}/place_cand_{k}/place.json')
    tiles += [label(inp, f'cand {k} input'), label(render_mesh(f"{WD}/hy/cand_{k}/shape.glb"), f"cand {k} IoU {pj.get('iou', 0):.3f}")]
if tiles: save('stage05_ai_mesh', grid(tiles, 4, 360), "5–6. AI 메쉬(Hunyuan3D) 후보: 입력 사진과 생성 형상, 배치 후 전 프레임 윤곽 일치도(IoU)")
if os.path.exists(f'{WD}/place/overlay.jpg'): save('stage06_placement', fit_w(cv2.imread(f'{WD}/place/overlay.jpg'), 1440), f"6. 선택 후보 배치(빨강 메쉬, 초록 마스크) IoU {J(f'{WD}/place/place.json').get('iou', 0):.3f}")
fj = J(f'{WD}/fit/fit.json'); save('stage07_fit', fit_w(cv2.imread(f'{WD}/fit/overlay.jpg'), 1440), f"7. 1차 정합({fj.get('mode')}) IoU {fj.get('iou_start')} → {fj.get('iou')}")
if os.path.exists(f'{WD}/fit_refine/overlay.jpg'):
    rj = J(f'{WD}/fit_refine/fit_refine.json'); save('stage08_fine_fit', fit_w(cv2.imread(f'{WD}/fit_refine/overlay.jpg'), 1440), f"8. 정밀 정합 IoU {rj.get('iou_before')} → {rj.get('iou')} (중앙값 {rj.get('iou_median')})")
tiles = [label(render_mesh(f'{WD}/fit/mesh_fit.glb'), 'fitted mesh (shape)')]
if os.path.exists(f'{WD}/variant/variant_preview.jpg'): tiles.append(label(cv2.imread(f'{WD}/variant/variant_preview.jpg'), 'TRELLIS Gaussians'))
save('stage09_shape_ai_gs', grid(tiles, 2, 640), "9. 정합된 형상(왼쪽)과 그 위에 TRELLIS가 만든 외관 가우시안(오른쪽, 학습 전)")
ev = sorted(glob.glob(f'{WD}/ev_gs/*.jpg')) or sorted(glob.glob(f'{WD}/gs/ev/*.jpg'))
if ev: save('stage10_gs_train', grid([cv2.imread(p) for p in [ev[i] for i in np.linspace(0, len(ev) - 1, 3).astype(int)]], 1, 1440), "10. 가우시안 학습: 학습에 안 쓴 프레임(왼쪽 사진, 오른쪽 렌더)")
if os.path.exists(f'{WD}/object_pbr.glb'): save('stage11_pbr_mesh', render_mesh(f'{WD}/object_pbr.glb'), "11. PBR 메쉬(형상만 표시)")
json.dump(rep, open(f'{OUT}/stages.json', 'w'), ensure_ascii=False, indent=1); print(f'[stages] {len(rep)} figures -> {OUT}', flush=True)
