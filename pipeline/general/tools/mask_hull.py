"""Multi-view consensus shape from per-frame object masks (helper for masks_complete.py): a voxel grid around the object; a
voxel is the object if it falls inside the (slightly dilated) mask in at least --frac of the frames that see it in the image.
A text-prompted mask sometimes leaves out a whole part of the object (SAM3 asked for 'zed camera on a tripod' gave the camera
without the tripod in 28 of 98 frames); the part is still inside the masks of most other frames, so it survives the vote.
hull(...) -> occupied voxel centres (N, 3) and the voxel size; project(...) -> the hull's silhouette in a frame."""
import numpy as np, cv2
def radius(K, VM, masks, ctr):                                                    # object radius: mask extent at the centre's depth, median over frames
    r = []
    for k, v, m in zip(K, VM, masks):
        ys, xs = np.nonzero(m)
        if not len(xs): continue
        z = (v[:3, :3] @ ctr + v[:3, 3])[2]; r.append(0.5 * np.hypot(np.ptp(xs), np.ptp(ys)) * z / k[0, 0])
    return float(np.median(r))
def hull(K, VM, masks, ctr, n=96, frac=0.6, dil_px=6):
    R = 1.3 * radius(K, VM, masks, ctr); g = np.linspace(-R, R, n); X = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3) + ctr
    inside = np.zeros(len(X)); seen = np.zeros(len(X)); H, W = masks[0].shape
    for k, v, m in zip(K, VM, masks):
        md = cv2.dilate(m.astype(np.uint8), np.ones((2 * dil_px + 1,) * 2, np.uint8)) > 0
        p = X @ v[:3, :3].T + v[:3, 3]; z = p[:, 2]; u = p[:, 0] / z * k[0, 0] + k[0, 2]; w = p[:, 1] / z * k[1, 1] + k[1, 2]
        ok = (z > 0.02) & (u >= 0) & (u < W) & (w >= 0) & (w < H); ui, wi = u[ok].astype(int), w[ok].astype(int)
        seen[ok] += 1; inside[ok] += md[wi, ui]
    occ = (seen >= 5) & (inside >= frac * np.maximum(seen, 1))
    import scipy.ndimage as nd                                                    # the largest connected piece
    lab, nl = nd.label(occ.reshape(n, n, n))
    if nl > 1: big = np.argmax(np.bincount(lab.ravel())[1:]) + 1; occ = (lab == big).ravel()
    return X[occ], 2 * R / (n - 1)
def project(P, vox, k, v, H, W):                                                  # silhouette of the voxel set (each voxel a disc of its projected size)
    p = P @ v[:3, :3].T + v[:3, 3]; z = p[:, 2]; ok = z > 0.02; u = p[ok, 0] / z[ok] * k[0, 0] + k[0, 2]; w = p[ok, 1] / z[ok] * k[1, 1] + k[1, 2]
    rr = np.maximum(1, (0.6 * vox * k[0, 0] / z[ok]).astype(int)); S = np.zeros((H, W), np.uint8)
    for a_, b_, c_ in zip(u.astype(int), w.astype(int), rr):
        if -c_ <= a_ < W + c_ and -c_ <= b_ < H + c_: cv2.circle(S, (a_, b_), int(c_), 1, -1)
    return S > 0
