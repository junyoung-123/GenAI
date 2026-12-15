"""AI shape from ONE photo with Hunyuan3D 2.1 (as gen_hunyuan.py does per frame): RGBA crop around the mask (alpha = mask,
square, 10% margin, 1024 px, background white) -> shape.glb.
Usage (env hunyuan, server; SF_SIMFOUNDRY set): hunyuan_one.py <photo> <mask .png> <out dir> [--seed 0]
Writes <out dir>/{input_rgba.png, shape.glb}"""
import os, sys, argparse, numpy as np, cv2, torch
from PIL import Image, ImageOps
ap = argparse.ArgumentParser(); ap.add_argument('photo'); ap.add_argument('mask'); ap.add_argument('out'); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
img = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(a.photo)).convert('RGB')), cv2.COLOR_RGB2BGR); mk = cv2.imread(a.mask, 0) > 127
ys, xs = np.nonzero(mk); cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; s = int(max(np.ptp(xs), np.ptp(ys)) * 1.2 / 2)
rgba = np.dstack([img, mk.astype(np.uint8) * 255]); pad = cv2.copyMakeBorder(rgba, s, s, s, s, cv2.BORDER_CONSTANT, value=0)
crop = cv2.resize(pad[int(cy):int(cy) + 2 * s, int(cx):int(cx) + 2 * s], (1024, 1024), interpolation=cv2.INTER_AREA); crop[crop[..., 3] < 128, :3] = 255
cv2.imwrite(f'{out}/input_rgba.png', crop)
REPO = os.path.join(os.environ['SF_SIMFOUNDRY'], 'deps', 'Hunyuan3D-2.1'); sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])
from simfoundry.models.mesh_generator import Hunyuan
Hunyuan.set_repo_path(REPO); sys.path.insert(0, REPO)
from torchvision_fix import apply_fix; apply_fix()
os.chdir(REPO); gen = Hunyuan(create_shape_pipeline=True, create_texture_pipeline=False)
gen.generate_shape(out_fpath=f'{out}/shape.glb', image_path=f'{out}/input_rgba.png', generator=torch.Generator('cuda').manual_seed(a.seed))
print(f'[hunyuan-one] {a.photo} -> {out}/shape.glb', flush=True)
