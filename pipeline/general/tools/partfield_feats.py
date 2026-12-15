"""Per-face part features of a mesh with PartField (AI 3D part model), for splitting parts finer than the photos show
(e.g. the phalanges of a finger). Writes <out_dir>/face_feats.npy (F x C, unit length).
Usage (env articulate-anything-partfield): partfield_feats.py <mesh.glb> <out_dir>"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu_lock  # one local GPU job at a time (waits)
import os, sys, shutil, numpy as np, trimesh
mesh_p, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True)
PF = os.path.join(os.environ['SF_SIMFOUNDRY'], 'deps', 'articulate-anything', 'deps', 'PartField')
inp = os.path.join(out, 'input'); os.makedirs(inp, exist_ok=True)
m = trimesh.load(mesh_p, force='mesh', process=False); trimesh.Trimesh(m.vertices, m.faces, process=False).export(os.path.join(inp, 'obj.glb'))
import google.protobuf.runtime_version as _rv; _rv.ValidateProtobufRuntimeVersion = lambda *a_, **k_: None   # tensorboard protos newer than the env runtime: only the version check fails
sys.path.insert(0, PF); os.chdir(PF)
from partfield_inference import predict
from partfield.config import default_argument_parser, setup
args = default_argument_parser().parse_args(['-c', os.path.join(PF, 'configs', 'final', 'demo.yaml'), '--opts', 'continue_ckpt', os.path.join(PF, 'model', 'model.ckpt'),
                                             'result_name', 'sf_parts', 'dataset.data_path', inp, 'feature_output_dir', out, 'vertex_feature', 'True'])   # per vertex: rows map 1:1 (face mode lost a face)
cfg = setup(args, freeze=False); predict(cfg)
fp = [os.path.join(out, f) for f in os.listdir(out) if f.startswith('part_feat_') and f.endswith('.npy')][0]
f = np.load(fp).reshape(-1, 448); assert len(f) == len(m.vertices), f'PartField: {len(f)} rows for {len(m.vertices)} vertices'
f = f[np.asarray(m.faces)].mean(1); f = f / np.linalg.norm(f, axis=-1, keepdims=True); np.save(os.path.join(out, 'face_feats.npy'), f.astype(np.float32))   # face = mean of its 3 vertices
print(f'[partfield] {f.shape[0]} faces (from vertex features) x {f.shape[1]} features (mesh {len(m.faces)} faces) -> {out}/face_feats.npy', flush=True)
