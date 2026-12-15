"""Regularise small-part masks (sam3_parts.py) into clean shapes, for any object:
  rectangle-like (fills >= --rect-fill of its min-area rectangle) -> rounded rectangle at the parts' common orientation
  round (fills >= --round-fill of its fitted ellipse)            -> ellipse
  otherwise                                                       -> smoothed polygon
The common orientation (median of the rectangles' angles) makes rows of keys / buttons / vents straight.
Usage: parts_regularize.py <parts.npz> <out.npz> [--image ortho.png for an overlay]"""
import argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('parts'); ap.add_argument('out'); ap.add_argument('--image', default=None)
ap.add_argument('--rect-fill', type=float, default=0.85); ap.add_argument('--round-fill', type=float, default=0.9); ap.add_argument('--corner', type=float, default=0.18); ap.add_argument('--corner-max', type=float, default=12, help='px cap on the corner radius (large parts: touchpad, doors)'); a = ap.parse_args()
Z = np.load(a.parts); M, L, S = Z['masks'], Z['labels'], Z['scores']; Hh, Ww = M.shape[1:]
info = []
for m in M:
    cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cn, key=cv2.contourArea); ar = cv2.contourArea(c)
    (cx, cy), (w, h), ang = cv2.minAreaRect(c); ang = ang if w >= h else ang - 90; w, h = max(w, h), min(w, h)
    ell = cv2.fitEllipse(c) if len(c) >= 5 else None; ea = np.pi * ell[1][0] * ell[1][1] / 4 if ell else 1e9
    info.append(dict(c=c, area=ar, cx=cx, cy=cy, w=w, h=h, ang=((ang + 45) % 90) - 45, rect=ar / max(w * h, 1), round=ar / max(ea, 1), ell=ell))
rect_angles = [i['ang'] for i in info if i['rect'] >= a.rect_fill]; A = float(np.median(rect_angles)) if rect_angles else 0.0
out, kinds = [], []
for i in info:
    o = np.zeros((Hh, Ww), np.uint8)
    if i['rect'] >= a.rect_fill:                                                # rounded rectangle, common orientation, same area-equivalent size
        r = min(a.corner * min(i['w'], i['h']), a.corner_max); t = np.radians(A); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        # size along the common axes: project the contour onto them
        P = i['c'][:, 0].astype(float) - [i['cx'], i['cy']]; q = P @ R; w2, h2 = np.percentile(q[:, 0], 98) - np.percentile(q[:, 0], 2), np.percentile(q[:, 1], 98) - np.percentile(q[:, 1], 2)
        off = np.array([(np.percentile(q[:, 0], 98) + np.percentile(q[:, 0], 2)) / 2, (np.percentile(q[:, 1], 98) + np.percentile(q[:, 1], 2)) / 2]) @ R.T
        th = np.linspace(0, 2 * np.pi, 64, endpoint=False); pts = []
        for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):         # four corner arcs
            a0 = k * np.pi / 2; arc = np.linspace(a0, a0 + np.pi / 2, 8)
            pts += [(sx * (w2 / 2 - r) + r * np.cos(x), sy * (h2 / 2 - r) + r * np.sin(x)) for x in arc]
        pts = np.array(pts) @ R.T + [i['cx'], i['cy']] + off; cv2.fillPoly(o, [np.round(pts * 4).astype(np.int32)], 1, shift=2); kinds.append('rect')
    elif i['round'] >= a.round_fill and i['ell'] is not None: cv2.ellipse(o, i['ell'], 1, -1); kinds.append('round')
    else: cv2.fillPoly(o, [cv2.approxPolyDP(i['c'], 2.0, True)], 1); kinds.append('poly')
    out.append(o.astype(bool))
np.savez_compressed(a.out, masks=np.array(out), labels=L, scores=S, kinds=np.array(kinds), angle=A)
print(f'[regularize] {len(out)} parts: {kinds.count("rect")} rounded rectangles at {A:+.2f} deg, {kinds.count("round")} round, {kinds.count("poly")} polygons -> {a.out}')
if a.image:
    img = cv2.imread(a.image); vis = (img * 0.55).astype(np.uint8)
    for o, i in zip(out, info):
        cv2.drawContours(vis, [i['c']], -1, (0, 0, 255), 1)
        cn, _ = cv2.findContours(o.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(vis, cn, -1, (0, 255, 0), 2)
    cv2.imwrite(a.out.replace('.npz', '.jpg'), vis)
