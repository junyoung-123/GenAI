"""AI texture for the AI shape from the SAME one photo (Hunyuan3D-Paint 2.1): multi-view images generated on the shape's own geometry,
conditioned on the photo crop, baked into a texture. Used where the photo does not see the surface (or sees it edge-on): soft_shape.py
--paint takes the photo where it looks at the surface and this texture elsewhere.
Usage (env hunyuan, server; SF_SIMFOUNDRY set): hunyuan_paint.py <hy dir: input_rgba.png, shape.glb> [--views 6] [--res 512]
Writes <hy dir>/shape_paint.glb"""
import os, sys, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('hy'); ap.add_argument('--views', type=int, default=6); ap.add_argument('--res', type=int, default=512); a = ap.parse_args()
hy = os.path.abspath(a.hy); t0 = time.time()
REPO = os.path.join(os.environ['SF_SIMFOUNDRY'], 'deps', 'Hunyuan3D-2.1'); sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])
from simfoundry.models.mesh_generator import Hunyuan
Hunyuan.set_repo_path(REPO); sys.path.insert(0, REPO)
from torchvision_fix import apply_fix; apply_fix()
os.chdir(REPO); gen = Hunyuan(create_shape_pipeline=False, create_texture_pipeline=True, max_num_views=a.views, resolution=a.res)
gen.generate_texture(shape_fpath=f'{hy}/shape.glb', out_fpath=f'{hy}/shape_paint.glb', image_path=f'{hy}/input_rgba.png', use_remesh=True)                                    # the shape decimated to 40k faces first (full AI mesh: the UV unwrap ran > 50 min)
import torch; print(f'[hunyuan-paint] {hy}/shape_paint.glb ({a.views} views, {a.res} px; {time.time() - t0:.0f} s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)', flush=True)
