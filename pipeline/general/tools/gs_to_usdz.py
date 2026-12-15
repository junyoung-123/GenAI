"""3DGS .ply (metric object frame) -> NuRec USDZ for Isaac Sim, via 3DGRUT's exporter, keeping the metric frame
(no normalising transform, no cameras/background). Run with the 3DGRUT venv, from the 3DGRUT checkout (SF_3DGRUT).
Usage: gs_to_usdz.py <in.ply> <out.usdz> [--format nurec|standard]"""
import sys, argparse
from pathlib import Path
from hydra import compose, initialize_config_dir
from threedgrut.export import NuRecExporter
from threedgrut.model.model import MixtureOfGaussians
ap = argparse.ArgumentParser(); ap.add_argument('ply'); ap.add_argument('out'); ap.add_argument('--format', default='nurec'); a = ap.parse_args()
with initialize_config_dir(version_base=None, config_dir=str(Path.cwd() / 'configs')):
    conf = compose(config_name='apps/colmap_3dgut.yaml', overrides=['export_usd.export_cameras=false', 'export_usd.export_background=false',
                                                                    'export_usd.apply_normalizing_transform=false', f'export_usd.format={a.format}'])
m = MixtureOfGaussians(conf); m.init_from_ply(a.ply, init_model=False)
NuRecExporter(export_cameras=False).export(m, Path(a.out), dataset=None, conf=conf)
# The exporter crops the volume to the box of the Gaussian centres: the outer half of every Gaussian on a face of that box is cut
# off, so a part's surface there renders half transparent in Isaac (the backing behind showed through as streaks and specks;
# a fist's fingers lie on their own boxes' faces). The crop box is widened to each Gaussian's 3-sigma extent.
import zipfile, re, numpy as np
from plyfile import PlyData
v = PlyData.read(a.ply)['vertex'].data; P = np.c_[v['x'], v['y'], v['z']].astype(float); r = 3 * np.exp(np.c_[v['scale_0'], v['scale_1'], v['scale_2']].astype(float)).max(1)
lo, hi = (P - r[:, None]).min(0), (P + r[:, None]).max(0); f3 = lambda q: f'({q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f})'
zin = zipfile.ZipFile(a.out); files = [(i.filename, zin.read(i.filename)) for i in zin.infolist()]; zin.close(); n_ = 0
for k, (nm, data) in enumerate(files):
    if nm.endswith('.usda') and b'omni:nurec:crop:minBounds' in data:
        t = data.decode(); t = re.sub(r'(omni:nurec:crop:minBounds = )\([^)]*\)', lambda m_: m_.group(1) + f3(lo), t); t = re.sub(r'(omni:nurec:crop:maxBounds = )\([^)]*\)', lambda m_: m_.group(1) + f3(hi), t)
        t = re.sub(r'(float3\[\] extent = )\[[^\]]*\]', lambda m_: m_.group(1) + f'[{f3(lo)}, {f3(hi)}]', t); files[k] = (nm, t.encode()); n_ += 1
with open(a.out, 'wb') as fo:                                                     # USDZ: stored, every file's data 64-byte aligned
    zo = zipfile.ZipFile(fo, 'w', zipfile.ZIP_STORED)
    for nm, data in files:
        zi = zipfile.ZipInfo(nm, (1980, 1, 1, 0, 0, 0)); off = fo.tell() + 30 + len(nm.encode()) + 4; pad = (-off) % 64
        zi.extra = b'\x00\x00' + pad.to_bytes(2, 'little') + b'\x00' * pad; zo.writestr(zi, data)
    zo.close()
print(f'[usdz] crop box widened to the Gaussians\' 3-sigma extent ({n_} volume), margin {((P.min(0) - lo) * 1000).round(1)} / {((hi - P.max(0)) * 1000).round(1)} mm -> {a.out}')
