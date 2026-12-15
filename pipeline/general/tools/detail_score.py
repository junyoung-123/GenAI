"""Inner-structure agreement of a fitted mesh with the photos, to choose between AI shape candidates whose silhouettes fit
equally well (e.g. a fist generated with 4 separate fingers vs. two fingers fused). For whole-object frames: photo edges
(Canny) inside the eroded mask vs. the mesh's own edges seen from that camera (depth jumps and creases); score = F1 of the
two edge sets at --tol px. Any object.
Usage: detail_score.py <ingest dir> <cameras.npz> <masks dir> <mesh.glb> [--frames 24] [--tol 4]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, sys, argparse, numpy as np, cv2, trimesh
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ('cap', 'cams', 'masks', 'mesh')]; ap.add_argument('--frames', type=int, default=24); ap.add_argument('--tol', type=float, default=4); a = ap.parse_args()
C = np.load(a.cams); fidx = [int(f) for f in C['full_idx']]; m = trimesh.load(a.mesh, force='mesh'); W, H = 960, 540
def whole(f):
    k = cv2.imread(f'{a.masks}/{f:06d}.png', 0)
    return k is not None and (k > 127).mean() > 0.005 and not ((k[:4] > 127).any() or (k[-4:] > 127).any() or (k[:, :4] > 127).any() or (k[:, -4:] > 127).any())
use = [f for f in fidx if whole(f)]; use = [use[i] for i in np.linspace(0, len(use) - 1, min(a.frames, len(use))).astype(int)]
r = pyrender.OffscreenRenderer(W, H); S = pyrender.Scene(); S.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(m.vertices, m.faces, process=False), smooth=False)); cam_node = None; sc = []
for f in use:
    j = fidx.index(f); Vm, K = C['viewmat'][j], C['K'][j] * np.array([[W / 1920], [H / 1080], [1]])
    if cam_node: S.remove_node(cam_node)
    c2w = np.linalg.inv(Vm) @ np.diag([1, -1, -1, 1.]); cam_node = S.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=10), pose=c2w)
    col, dep = r.render(S, flags=pyrender.RenderFlags.FLAT); g = cv2.cvtColor(col, cv2.COLOR_RGB2GRAY)
    d = dep.copy(); d[d == 0] = d[d > 0].max() + 0.1 if (d > 0).any() else 1
    e_mesh = (cv2.Laplacian(d, cv2.CV_32F) ** 2 > (0.002 ** 2)) | (cv2.Canny(g, 20, 60) > 0)            # depth jumps + creases (flat shading)
    img = cv2.resize(cv2.imread(f'{a.cap}/frames_full/{f:06d}.jpg'), (W, H)); mk = cv2.resize(cv2.imread(f'{a.masks}/{f:06d}.png', 0), (W, H)) > 127
    inner = cv2.erode(mk.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; e_img = (cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0), 40, 120) > 0) & inner
    e_mesh &= inner
    if e_img.sum() < 50 or e_mesh.sum() < 50: continue
    dt_m = cv2.distanceTransform((~e_mesh).astype(np.uint8), cv2.DIST_L2, 3); dt_i = cv2.distanceTransform((~e_img).astype(np.uint8), cv2.DIST_L2, 3)
    rec = (dt_m[e_img] <= a.tol).mean(); pre = (dt_i[e_mesh] <= a.tol).mean(); sc.append(2 * rec * pre / max(rec + pre, 1e-6))
print(f'[detail] {a.mesh}: edge F1 {np.mean(sc):.4f} over {len(sc)} frames', flush=True)
