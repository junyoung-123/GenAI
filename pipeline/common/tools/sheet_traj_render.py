"""The simulation mesh itself along the simulated motion (cloth_demo.py's traj.npz): grey shaded triangles with their edges drawn,
from the demo's own cameras, so one sees the mesh deform exactly as the simulator moved it. Any sheet.
Usage (env with pyrender): sheet_traj_render.py <sheet dir (sheet.npz)> <traj.npz> <out.mp4> [--ffmpeg path]"""
import os, argparse, subprocess, tempfile, numpy as np, cv2, trimesh
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
ap = argparse.ArgumentParser(); ap.add_argument('sheet'); ap.add_argument('traj'); ap.add_argument('out'); ap.add_argument('--ffmpeg', default='ffmpeg'); ap.add_argument('--size', type=int, default=0, help='render size (default: the demo\'s)'); ap.add_argument('--min-px', type=float, default=10, help='edges shorter on screen are not drawn (no moire)'); a = ap.parse_args()
T = np.load(a.traj); F = T['F'] if 'F' in T.files else np.load(f'{a.sheet}/sheet.npz')['F'];   # several sheets (book leaves): F in traj.npz
VS, VMs, Ks, W, H, fps = T['verts'], T['viewmat'], T['K'], int(T['W']), int(T['H']), float(T['fps'])
E = trimesh.Trimesh(VS[0], F, process=False).edges_unique
if a.size: sc_ = a.size / W; Ks = Ks.copy(); Ks[:, :2] *= sc_; W = H = a.size
BOX = []                                                                            # per camera: the region the sheet moves through (all frames), square, 8% margin
for VM, K in zip(VMs, Ks):
    q = VS.reshape(-1, 3) @ VM[:3, :3].T + VM[:3, 3]; u = q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2]; v = q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]
    cx, cy, h_ = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2, max(np.ptp(u), np.ptp(v)) * 1.16 / 2; BOX.append((cx, cy, h_))
r = pyrender.OffscreenRenderer(W, H); tmp = tempfile.mkdtemp()
for t, V in enumerate(VS):
    cells = []
    for (cx, cy, h_), VM, K in zip(BOX, VMs, Ks):
        K = K.copy(); z_ = W / (2 * h_); K[:2, :2] *= z_; K[0, 2] = (K[0, 2] - cx) * z_ + W / 2; K[1, 2] = (K[1, 2] - cy) * z_ + H / 2   # zoom on the moving sheet
        sc = pyrender.Scene(ambient_light=[0.35] * 3, bg_color=[1, 1, 1, 1])
        m = trimesh.Trimesh(V, F, process=False); m.visual.face_colors = [185, 190, 200, 255]
        sc.add(pyrender.Mesh.from_trimesh(m, smooth=False, material=pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.75, 0.78, 0.82, 1], doubleSided=True, roughnessFactor=0.9)))
        pose = np.linalg.inv(np.diag([1, -1, -1, 1]) @ VM); sc.add(pyrender.IntrinsicsCamera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], znear=0.01, zfar=50), pose=pose)
        sc.add(pyrender.DirectionalLight(intensity=2.0), pose=pose); top = np.eye(4); top[:3, :3] = trimesh.transformations.rotation_matrix(np.radians(-60), [1, 0, 0])[:3, :3]
        sc.add(pyrender.DirectionalLight(intensity=3.0), pose=top)                                                   # from above at a slant: bends read as shading
        rgba, dep = r.render(sc, flags=pyrender.RenderFlags.RGBA); al = rgba[..., 3:4].astype(np.float32) / 255
        col = (rgba[..., :3].astype(np.float32) * al + 255 * (1 - al)).astype(np.uint8)[..., ::-1].copy(); ov = col.copy()   # white background
        q = V @ VM[:3, :3].T + VM[:3, 3]; z = q[:, 2]; uv = np.c_[q[:, 0] / z * K[0, 0] + K[0, 2], q[:, 1] / z * K[1, 1] + K[1, 2]]
        ui = np.clip(np.round(uv).astype(int), 0, [W - 1, H - 1]); d_ = dep[ui[:, 1], ui[:, 0]]; vis = (d_ > 0) & (z <= d_ + 0.004)   # edges on the visible side only
        for i, j in E:
            if vis[i] and vis[j] and np.hypot(*(uv[i] - uv[j])) >= a.min_px: cv2.line(ov, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[j]).astype(int)), (40, 40, 40), 1, cv2.LINE_AA)
        cells.append(cv2.addWeighted(ov, 0.45, col, 0.55, 0))                          # edges half transparent: the shading still reads
    cv2.imwrite(f'{tmp}/{t:05d}.png', np.hstack(cells))
r.delete()
subprocess.run([a.ffmpeg, '-v', 'error', '-y', '-framerate', str(fps), '-i', f'{tmp}/%05d.png', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', a.out], check=True)
print(f'[mesh-video] {len(VS)} frames, {len(F)} triangles, {len(E)} edges -> {a.out}', flush=True)
