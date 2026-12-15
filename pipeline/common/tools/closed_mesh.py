"""A closed, outward-facing surface of a shape (filled voxels -> marching cubes, smoothed, simplified): what a volume deformable is
cooked from. The AI shape is not watertight and its faces are not consistently oriented; a collision surface cooked from it pushed a
sheet lying on it the wrong way (a comforter over a pillow flew off). The drawn mesh (the AI shape, textured) follows the nodes.
closed(V, F, res=64, faces=8000) -> (Vc, Fc)"""
import numpy as np, trimesh

def closed(V, F, res=64, faces=8000):
    m = trimesh.Trimesh(V, F, process=False); pitch = float(np.ptp(V, 0).max()) / res
    vx = m.voxelized(pitch).fill(); mc = vx.marching_cubes                                  # in voxel index units
    mc.apply_transform(vx.transform); trimesh.smoothing.filter_taubin(mc, iterations=10)
    if len(mc.faces) > faces:
        import open3d as o3d
        om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mc.vertices), o3d.utility.Vector3iVector(mc.faces)).simplify_quadric_decimation(faces)
        mc = trimesh.Trimesh(np.asarray(om.vertices), np.asarray(om.triangles), process=True)
    mc.fix_normals()
    lo, hi = V.min(0), V.max(0); clo, chi = mc.vertices.min(0), mc.vertices.max(0)           # marching cubes sits half a voxel off: back to the shape's box
    Vc = lo + (mc.vertices - clo) * (hi - lo) / np.maximum(chi - clo, 1e-9)
    return Vc, np.asarray(mc.faces)
