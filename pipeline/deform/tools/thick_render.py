"""A thick sheet drawn as what it is (a comforter, a quilt, a mat): the simulated surface (one layer) offset by half the thickness to
both sides along its vertex normals, the open boundary closed by a strip. Used for drawing only: the simulation keeps one surface with
that thickness (rest offset). Any sheet thicker than THICK_MIN is drawn this way; paper and card stay one surface.
slab_topology(F, nV) -> F2 (top, bottom reversed, side strip); slab_points(V, F, t) -> 2 nV points (t: one number or one per vertex);
uv2(UV) -> UV for both layers; quilt_thickness(UV, sheet dir, t) -> t per vertex: the AI shape's thickness where sheet_loft.py measured it
(loft.npz), else a quilted sheet's cells puffed to t, its stitched seams pinched (seams from quilt_cells.py, the photo's), or t everywhere"""
import os, json, numpy as np
THICK_MIN = 0.005                                                                        # m: thinner sheets look the same drawn as one surface
SEAM = 0.3                                                                               # a stitched-through seam: about a third of the loft (two shells and the pressed
                                                                                         # fill; general for sewn-through quilting)

def boundary_edges(F):                                                                   # edges used by one face, in that face's direction
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; key = np.sort(E, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); return E[cnt[inv.ravel()] == 1]

def slab_topology(F, nV):
    B = boundary_edges(F); a, b = B[:, 0], B[:, 1]
    side = np.r_[np.c_[b, a, a + nV], np.c_[b, a + nV, b + nV]]                          # outward: the boundary edge reversed on the top layer
    return np.r_[F, F[:, ::-1] + nV, side].astype(np.int32)

def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

def slab_points(V, F, t):
    N = vertex_normals(V, F); t = np.reshape(t, (-1, 1)) if np.ndim(t) else t; return np.r_[V + N * t / 2, V - N * t / 2]

def _cell(x, sl):                                                                        # 0..1 across the cell between the seams around x (1 everywhere if none)
    if len(sl) < 2: return None
    sl = np.asarray(sl, float); i = np.clip(np.searchsorted(sl, x) - 1, 0, len(sl) - 2); return np.clip((x - sl[i]) / (sl[i + 1] - sl[i]), 0, 1)

def quilt_thickness(UV, sheet_dir, t):
    fl = f'{sheet_dir}/loft.npz'                                                         # the AI shape's thickness over the sheet (sheet_loft.py): drawn as the AI made it
    if os.path.exists(fl):
        tm = np.load(fl)['tmap']; n = tm.shape[0]; import cv2
        x = np.asarray(UV[:, 0] * n - 0.5, np.float32); y = np.asarray((1 - UV[:, 1]) * n - 0.5, np.float32)
        return np.maximum(cv2.remap(tm, x.reshape(1, -1), y.reshape(1, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel(), THICK_MIN)
    f = f'{sheet_dir}/quilt.json'
    if not os.path.exists(f): return np.full(len(UV), t)
    q = json.load(open(f)); x, y = UV[:, 0] * q['W'], (1 - UV[:, 1]) * q['H']               # USD st: v up from the image's bottom row
    h = np.ones(len(UV))
    for c in (_cell(x, q['seams_px'][0]), _cell(y, q['seams_px'][1])):
        if c is not None: h = h * np.sqrt(np.sin(np.pi * c))                              # a filled cell: round on top, pinched at the seam
    return t * (SEAM + (1 - SEAM) * h)

def uv2(UV): return np.r_[UV, UV]
