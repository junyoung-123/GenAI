"""Deliverable mesh: the PBR mesh (capture frame: AR world, metres, y up) moved so its footprint centre sits at the
origin and its lowest point at y = 0 (glTF: y up), for any object, so viewers show it upright on the ground at the centre.
Usage: export_final.py <object_pbr.glb> <out.glb>"""
import sys, numpy as np, trimesh
s = trimesh.load(sys.argv[1]); lo, hi = s.bounds; off = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
s.apply_translation(-off); s.export(sys.argv[2])
print(f'[final] {sys.argv[2]}: moved by {np.round(-off, 3).tolist()} m, size {np.round((hi - lo) * 1000).astype(int).tolist()} mm (x, y up, z)', flush=True)
