"""360-degree turntable of a metric object mesh (glTF y up, seen with a z-up camera: the object lies on its side, so one turn shows the top, sides and underside): animated GIF + 8-view grid, textured and shaded geometry.
Usage: turntable.py <mesh.glb> <out_prefix> [--frames 96] [--ms 90] [--el 25] [--size 640]"""
import os, argparse, numpy as np, trimesh, cv2
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); import pyrender
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('mesh'); ap.add_argument('out'); ap.add_argument('--frames', type=int, default=96); ap.add_argument('--ms', type=int, default=90, help='per frame: 96 x 90 ms = one turn in 8.6 s (same in isaac_turntable.py)')
ap.add_argument('--el', type=float, default=25); ap.add_argument('--size', type=int, default=640)
ap.add_argument('--detail-json', default=None, help='_detail.json of detail_fusion: adds low-angle close-ups of each fused patch (relief of keys / buttons)'); a = ap.parse_args()
sc = trimesh.load(a.mesh, process=False)   # the glb's y axis (up) is turned sideways by the z-up camera here: the turn shows the underside too (kept on purpose)
parts = list(sc.geometry.values()) if hasattr(sc, 'geometry') else [sc]   # per-material parts kept (own roughness)
m = parts[0] if len(parts) == 1 else trimesh.util.concatenate([trimesh.Trimesh(p_.vertices, p_.faces, process=False) for p_ in parts])   # single mesh: keep its stored shading normals
OFF = m.bounds.mean(0); m.apply_translation(-OFF); R = np.linalg.norm(m.extents)
if len(parts) > 1:
    for p_ in parts: p_.apply_translation(-OFF)
T = parts if len(parts) > 1 else m                                       # textured renders: every material part
g = trimesh.Trimesh(m.vertices, m.faces, process=False); g.visual = trimesh.visual.ColorVisuals(g, vertex_colors=[45, 45, 45, 255])
ren = pyrender.OffscreenRenderer(a.size, int(a.size * 0.75))
def shot(mesh, az, el=a.el, eye=None, target=None, up=(0, 0, 1), fov=40, amb=0.6):
    S = pyrender.Scene(ambient_light=[amb, amb, amb], bg_color=[250, 250, 250]); S.add(pyrender.Mesh.from_trimesh(mesh if isinstance(mesh, list) else mesh, smooth=True))
    e, t = np.radians(el), np.radians(az)
    if eye is None: eye = 1.25 * R * np.array([np.cos(e) * np.cos(t), np.cos(e) * np.sin(t), np.sin(e)]); target = np.zeros(3)
    z = (eye - target) / np.linalg.norm(eye - target); x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x); P = np.eye(4); P[:3, 0], P[:3, 1], P[:3, 2], P[:3, 3] = x, y, z, eye
    S.add(pyrender.PerspectiveCamera(np.radians(fov), aspectRatio=4 / 3, znear=0.005), pose=P)
    for yaw, pitch, inten in ((25, 35, 1.5), (-45, 15, 0.6), (180, 60, 0.5)):   # studio lights relative to the camera: key (upper right), fill (left), back light;
        Rl = trimesh.transformations.rotation_matrix(np.radians(yaw), y)[:3, :3] @ trimesh.transformations.rotation_matrix(np.radians(-pitch), x)[:3, :3]   # none along the view axis,
        Lp = np.eye(4); Lp[:3, :3] = Rl @ P[:3, :3]; S.add(pyrender.DirectionalLight(intensity=inten), pose=Lp)   # so glossy panels show no headlight disc
    return ren.render(S)[0]
frames = [np.hstack([shot(T, az), shot(g, az)]) for az in np.linspace(0, 360, a.frames, endpoint=False)]
Image.fromarray(frames[0]).save(a.out + '_turntable.gif', save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]], duration=a.ms, loop=0, optimize=True)
grid = [shot(T, az) for az in range(0, 360, 45)]
cv2.imwrite(a.out + '_8views.jpg', cv2.cvtColor(np.vstack([np.hstack(grid[:4]), np.hstack(grid[4:])]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
if a.detail_json:                                                           # relief check: low grazing light and view over each fused patch
    import json
    for k_, pt in enumerate(json.load(open(a.detail_json))['patches']):
        if pt.get('result') != 'fused': continue
        p = pt['plane']; c0, n, U, W = (np.array(p[x]) for x in ('c0', 'n', 'U', 'W')); sc_ = p['scale']
        ctr = (c0 + U * (p['u0'] + p['GW'] * p['px'] / 2) + W * (p['v0'] + p['GH'] * p['px'] / 2)) / sc_ - OFF; size = max(p['GW'], p['GH']) * p['px'] / sc_
        gd = trimesh.Trimesh(g.vertices, g.faces, process=False); gd.visual = trimesh.visual.ColorVisuals(gd, vertex_colors=[45, 45, 45, 255])
        rows = []; cands = []
        for side in (-1, 1):                                                # keep the side from which the patch is not hidden (e.g. behind a lid)
            for el_, dist in ((25, 0.55), (12, 0.35)):
                tgt = ctr; eye = tgt + (side * W * np.cos(np.radians(el_)) + n * np.sin(np.radians(el_))) * size * dist
                d_ = tgt - eye; hit = m.ray.intersects_location([eye], [d_ / np.linalg.norm(d_)])[0]
                free_ = len(hit) == 0 or np.linalg.norm(hit - eye, axis=1).min() > 0.97 * np.linalg.norm(d_)
                cands.append((free_, side, eye, tgt))
        sides = [c for c in cands if c[0]] or cands[:2]
        for _, side, eye, tgt in sides[:2]:
            rows.append(np.hstack([shot(T, 0, eye=eye, target=tgt, up=n, fov=50), shot(gd, 0, eye=eye, target=tgt, up=n, fov=50, amb=0.15)]))   # relief: darker clay, little ambient
        cv2.imwrite(f'{a.out}_detail{k_}.jpg', cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f'[turntable] {a.out}_detail{k_}.jpg (patch {k_}: unoccluded low-angle views 25 and 12 deg, textured | geometry)')
print(f'[turntable] {a.out}_turntable.gif ({a.frames} frames, textured | geometry), {a.out}_8views.jpg')
