"""Small pressable parts (keys, buttons ...) that move, the same for every object that has them (pressable.py finds them on an
up-facing flat face; flat_plates.py --draw 0: the face itself stays Gaussians). A part that moves is its own mesh, coloured
by the face's photo texture over that part only (lit; the dome brightness is chosen over the parts, artic_colour_check.py);
the Gaussians over the moving parts are taken out of the fixed body, so what moves is what was seen there.
(A top view rendered from the Gaussians was tried: seen straight down they show needles and blur, worse than the photos.)
  cut <gs.ply> <plates.json> <face.json> <reg.npz> <prior.json> <out.ply>"""
import sys, json, numpy as np, cv2
def plate(plates_p, face_p):
    fi = json.load(open(face_p))['plate']; return next(q for q in json.load(open(plates_p))['plates'] if q['i'] == fi)
def read_ply(p):
    raw = open(p, 'rb').read(); hdr, body = raw.split(b'end_header\n', 1); nm = [l.split()[-1].decode() for l in hdr.split(b'\n') if l.startswith(b'property')]
    return hdr, np.frombuffer(body, np.float32).reshape(-1, len(nm)).copy(), {n: i for i, n in enumerate(nm)}
def cut(gs_p, plates_p, face_p, reg_p, prior_p, out, above=0.008, below=0.002):
    moving = lambda lab, Pr: (Pr.get(str(lab)) or {}).get('joint') == 'prismatic'   # as pressable.moving (no USD here)
    p = plate(plates_p, face_p); c0, e1, e2, n = (np.array(p[k], float) for k in ('origin', 'e1', 'e2', 'n')); s = p['mm'] / 1000; nu, nv = p['size']
    Z = np.load(reg_p); Pr = json.load(open(prior_p))['parts']; fm = cv2.imread(p['mask'], 0) > 127; mv = np.zeros((nv, nu), np.uint8); k = 0
    for mk, lab in zip(Z['masks'], Z['labels']):
        mkb = mk.astype(bool)
        if not moving(lab, Pr) or (mkb & fm).sum() < 0.5 * max(mkb.sum(), 1): continue   # the same parts pressable.add_parts makes
        mv |= mk.astype(np.uint8); k += 1
    mv = cv2.dilate(mv, np.ones((3, 3), np.uint8)) > 0
    hdr, X, c = read_ply(gs_p); P = X[:, [c['x'], c['y'], c['z']]].astype(float)
    u = np.floor((P - c0) @ e1 / s).astype(int); v = np.floor((P - c0) @ e2 / s).astype(int); d = (P - c0) @ n; ins = (u >= 0) & (u < nu) & (v >= 0) & (v < nv)
    hit = np.zeros(len(P), bool); hit[ins] = mv[v[ins], u[ins]]; drop = hit & (d > -below) & (d < above)
    open(out, 'wb').write(hdr.replace(f'element vertex {len(X)}'.encode(), f'element vertex {int((~drop).sum())}'.encode()) + b'end_header\n' + X[~drop].tobytes())
    print(f'[keys-gs] {k} moving parts: {drop.sum()} of {len(P)} Gaussians over them taken out of the fixed body -> {out}', flush=True)
if __name__ == '__main__':
    {'cut': cut}[sys.argv[1]](*sys.argv[2:])
