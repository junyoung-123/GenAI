"""Observation-fitted geometry + AI appearance in one TRELLIS asset: the voxel structure of a mesh that already matches the
real frames (e.g. the silhouette-fitted generated shape) replaces TRELLIS's own sparse structure, and the structured latent
is sampled conditioned on several real views. Mesh and 3D Gaussians are then decoded on THAT geometry and mapped back into
the scene frame. The input mesh is first rotated into TRELLIS's canonical orientation (A, t: TRELLIS frame -> scene, from an
earlier free generation aligned to the scene), so the image conditioning sees the object the way it was trained.
Outputs: <out>/variant_gs.ply (scene frame), variant_mesh.glb (scene frame), variant_preview.jpg
Usage (env trellis): trellis_variant.py <out_dir> <fitted_scene_mesh.glb> <trellis_free.glb> <trellis_free_in_scene.glb> view0.png ..."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, sys, argparse
os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPCONV_ALGO', 'native')
sys.path.insert(0, os.environ['SF_TRELLIS'])   # TRELLIS repo, set by sf_config.sh
import numpy as np, torch, trimesh, open3d as o3d, imageio
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils, render_utils
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('fitted'); ap.add_argument('free'); ap.add_argument('free_scene'); ap.add_argument('images', nargs='+')
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--steps', type=int, default=25); ap.add_argument('--mesh', type=int, default=0, help='also decode a TRELLIS mesh (needs much more GPU memory)'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
log = lambda *s: print('[variant]', *s, flush=True)
# TRELLIS frame -> scene: affine fit between the same vertices before/after the alignment
Vt = np.asarray(trimesh.load(a.free, force='mesh', process=False).vertices); Vs = np.asarray(trimesh.load(a.free_scene, force='mesh', process=False).vertices)
X = np.c_[Vt, np.ones(len(Vt))]; Mx, *_ = np.linalg.lstsq(X, Vs, rcond=None); A, t = Mx[:3].T, Mx[3]
log('TRELLIS->scene scale', round(float(np.cbrt(abs(np.linalg.det(A)))), 4), 'fit residual', float(np.abs(X @ Mx - Vs).max()))
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)                                     # TRELLIS glb export: v_glb = v_internal @ C
H = trimesh.load(a.fitted, force='mesh', process=False); Hg = (np.asarray(H.vertices) - t) @ np.linalg.inv(A).T        # fitted mesh in TRELLIS (glb) orientation
Ht = Hg @ C.T                                                                                 # -> TRELLIS internal frame (voxel grid)
lo, hi = Ht.min(0), Ht.max(0); c = (lo + hi) / 2; k = (hi - lo).max()
om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.clip((Ht - c) / k, -0.5 + 1e-6, 0.5 - 1e-6)), o3d.utility.Vector3iVector(np.asarray(H.faces)))
vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(om, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
vox = np.array([v.grid_index for v in vg.get_voxels()]); log(len(vox), 'occupied voxels from the fitted mesh')
pipe = TrellisImageTo3DPipeline.from_pretrained('microsoft/TRELLIS-image-large'); pipe.cuda()
imgs = [pipe.preprocess_image(Image.open(p)) for p in a.images]
cond = pipe.get_cond(imgs); cond['neg_cond'] = cond['neg_cond'][:1]
coords = torch.cat([torch.zeros(len(vox), 1, dtype=torch.int32), torch.tensor(vox, dtype=torch.int32)], 1).cuda()
torch.manual_seed(a.seed)
with torch.no_grad(), pipe.inject_sampler_multi_image('slat_sampler', len(imgs), a.steps, mode='stochastic'):
    slat = pipe.sample_slat(cond, coords, {'steps': a.steps, 'cfg_strength': 3})
torch.cuda.empty_cache()
out = pipe.decode_slat(slat, ['gaussian'] + (['mesh'] if a.mesh else []))
gs = out['gaussian'][0]
frames = render_utils.render_video(gs, num_frames=8)['color']; imageio.imwrite(f'{a.out}/variant_preview.jpg', np.hstack(frames))
if a.mesh:
    glb = postprocessing_utils.to_glb(gs, out['mesh'][0], simplify=0.9, texture_size=2048)    # TRELLIS normalized frame
    glb.vertices = ((np.asarray(glb.vertices) * k + c @ C) @ A.T) + t; glb.export(f'{a.out}/variant_mesh.glb')   # -> scene
else: H.export(f'{a.out}/variant_mesh.glb')                                                    # the fitted input mesh is the mesh
gs.save_ply(f'{a.out}/variant_gs_internal.ply', transform=None)                                # internal normalized frame
np.savez(f'{a.out}/variant_to_scene.npz', M=(C @ A.T) * k, b=(c @ C) @ A.T + t)               # internal normalized -> scene: P @ M + b
log('done ->', a.out)
