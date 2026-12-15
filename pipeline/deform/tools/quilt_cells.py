"""Quilting cells of a thick sheet (a comforter, a quilt), measured on its straightened texture: stitched seams are dark narrow lines
repeating at the cell size. Per image axis: line darkness (wide blur minus narrow blur, clipped), averaged along the other axis -> a
profile; its autocorrelation's first strong peak is the period, the comb offset with the darkest seams its phase. An axis with no
repeat gets none; the pattern (box: square cells, channel: tubes along one axis, none) is the VLM's (deform_prior.py): box with one
axis measured (the other foreshortened in the photo) takes the same cell size there. The seams themselves: the profile's peaks where
the photo shows them (so the puffs match the texture's shading), past the first / last one every period. Writes <sheet dir>/quilt.json (pixels of the texture, its size) and quilt_check.jpg.
thick_render.quilt_thickness turns it into a thickness per vertex (puffed cells, pinched seams).
Usage: quilt_cells.py <sheet dir> [box|channel|none]"""
import sys, json, numpy as np, cv2, trimesh, scipy.signal as ss
MIN_R = 0.3                                                                              # autocorrelation peak needed to call it a repeat

def axis_period(D, ax):
    p = D.mean(axis=ax); n = len(p); p = p[int(0.1 * n):int(0.9 * n)]; p = p - p.mean(); m = len(p)
    ac = np.correlate(p, p, 'full')[m - 1:]; ac = ac / max(ac[0], 1e-12)
    lo, hi = int(0.08 * n), int(0.45 * n)
    for k in range(max(lo, 2), min(hi, m - 2)):                                         # first local maximum above MIN_R
        if ac[k] >= MIN_R and ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]:
            k_ = k + 0.5 * (ac[k - 1] - ac[k + 1]) / (ac[k - 1] - 2 * ac[k] + ac[k + 1] + 1e-12)   # sub-pixel
            full = D.mean(axis=ax); x = np.arange(n); ph = np.linspace(0, k_, 64, endpoint=False)
            score = [full[np.clip(np.round(np.arange(o, n, k_)).astype(int), 0, n - 1)].mean() for o in ph]
            return float(k_), float(ph[int(np.argmax(score))]), float(ac[k])
    return None, None, float(ac[lo:hi].max()) if hi > lo else 0.0

def phase_for(D, ax, k_):
    full = D.mean(axis=ax); n = len(full); ph = np.linspace(0, k_, 64, endpoint=False)
    return float(ph[int(np.argmax([full[np.clip(np.round(np.arange(o, n, k_)).astype(int), 0, n - 1)].mean() for o in ph]))])

def seams(D, ax, k_, ref):                                                               # the dark lines the photo shows, then every period past them
    p = D.mean(axis=ax); n = len(p); s = max(D.shape) / 1024.0; p = cv2.GaussianBlur(p.reshape(-1, 1).astype(np.float32), (0, 0), 2 * s).ravel()
    pk, pr = ss.find_peaks(p, prominence=0.15 * ref, distance=max(1, int(0.5 * k_))); pk = list(map(float, pk))
    if not pk: pk = [phase_for(D, ax, k_)]
    lo, hi = pk[0], pk[-1]
    while lo - k_ > -k_: lo -= k_; pk.insert(0, lo)
    while hi + k_ < n + k_: hi += k_; pk.append(hi)
    return pk

def prom_max(D, ax):
    p = D.mean(axis=ax); s = max(D.shape) / 1024.0; p = cv2.GaussianBlur(p.reshape(-1, 1).astype(np.float32), (0, 0), 2 * s).ravel()
    _, pr = ss.find_peaks(p, prominence=0); return float(pr['prominences'].max()) if len(pr['prominences']) else 0.0

def main(d, pattern='box'):
    tex = np.array(trimesh.load(f'{d}/sheet.glb', force='mesh').visual.material.baseColorTexture.convert('RGB'))
    g = cv2.cvtColor(tex, cv2.COLOR_RGB2GRAY).astype(np.float32); H, W = g.shape; s = max(H, W) / 1024.0
    D = np.clip(cv2.GaussianBlur(g, (0, 0), 12 * s) - cv2.GaussianBlur(g, (0, 0), 1.5 * s), 0, None)
    px, ox, rx = axis_period(D, 0); py, oy, ry = axis_period(D, 1)
    js = json.load(open(f'{d}/sheet.json')); Wmm, Hmm = js['size_mm']
    if pattern == 'none': px = py = None
    elif pattern == 'channel' and px and py: px, py = (px, None) if rx >= ry else (None, py)   # tubes: one direction only
    elif pattern == 'box' and (px is None) != (py is None):                              # one axis foreshortened in the photo: square cells
        if px: py = px * Wmm / W * H / Hmm; oy = phase_for(D, 1, py)
        else: px = py * Hmm / H * W / Wmm; ox = phase_for(D, 0, px)
    ref = max(prom_max(D, 0) if px else 0, prom_max(D, 1) if py else 0)
    sx = seams(D, 0, px, ref) if px else []; sy = seams(D, 1, py, ref) if py else []
    q = dict(pattern=pattern, W=W, H=H, seams_px=[sx, sy], period_px=[px, py], phase_px=[ox, oy], autocorr=[rx, ry],
             cell_mm=[px * Wmm / W if px else None, py * Hmm / H if py else None])
    json.dump(q, open(f'{d}/quilt.json', 'w'), indent=1)
    chk = cv2.cvtColor(tex, cv2.COLOR_RGB2BGR).copy()
    for sl, ax in ((sx, 0), (sy, 1)):
        for c in sl:
            c = int(round(c)); cv2.line(chk, (c, 0) if ax == 0 else (0, c), (c, H - 1) if ax == 0 else (W - 1, c), (0, 0, 255), max(1, int(2 * s)))
    cv2.imwrite(f'{d}/quilt_check.jpg', chk)
    f = lambda v: f'{v:.0f} mm' if v else 'none'
    print(f'[quilt] cells {f(q["cell_mm"][0])} x {f(q["cell_mm"][1])} (autocorrelation {rx:.2f} / {ry:.2f}) -> {d}/quilt.json', flush=True)

if __name__ == '__main__': main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'box')
