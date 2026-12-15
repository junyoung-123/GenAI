"""Small-part instances (keys, buttons, ports, vents, screws, knobs ...) with SAM3 text prompts on images, for any object.
Writes per image: <out>/<name>_parts.npz {masks (N,H,W) bool, scores, labels} and <name>_parts.jpg (coloured instances).
Usage (env simfoundry, server): sam3_parts.py <out_dir> img1.jpg img2.jpg ... --prompts "key,button,touchpad" [--conf 0.3]"""
import os, sys, argparse, numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])   # SimFoundry package (SAM3 wrapper ...), set by sf_config.sh
from simfoundry.models.sam_v3 import SAM3
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('images', nargs='+'); ap.add_argument('--prompts', required=True); ap.add_argument('--conf', type=float, default=0.3); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); sam = SAM3(confidence_threshold=a.conf); rng = np.random.default_rng(0)
for p in a.images:
    img = Image.open(p).convert('RGB'); name = os.path.splitext(os.path.basename(p))[0]; M, S, L = [], [], []
    for lab in a.prompts.split(','):
        masks, boxes, scores = sam.predict_segmentation(img, lab.strip())
        for i in range(len(masks)): M.append(masks[i, 0] > 0.5); S.append(float(scores[i])); L.append(lab.strip())
    order = np.argsort(-np.array(S)) if S else []; keep = []                     # one instance per part: drop overlaps (same key found as 'key' and 'button')
    for i in order:
        if all((M[i] & M[k]).sum() / max((M[i] | M[k]).sum(), 1) < 0.6 for k in keep): keep.append(i)
    M, S, L = [M[i] for i in keep], [S[i] for i in keep], [L[i] for i in keep]
    vis = np.array(img).astype(float) * 0.45
    for m in M: vis[m] = vis[m] * 0.3 + rng.integers(80, 255, 3) * 0.7
    for m in M:
        cn, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(vis, cn, -1, (255, 255, 255), 1)
    cv2.imwrite(f'{a.out}/{name}_parts.jpg', cv2.cvtColor(vis.astype(np.uint8), cv2.COLOR_RGB2BGR))
    np.savez_compressed(f'{a.out}/{name}_parts.npz', masks=np.array(M) if M else np.zeros((0,) + img.size[::-1], bool), scores=np.array(S), labels=np.array(L))
    print(f'[parts] {name}: ' + ', '.join(f'{l} {L.count(l)}' for l in dict.fromkeys(L)), flush=True)
