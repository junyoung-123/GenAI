"""Rigid links of each moving part type (a finger: its phalanges), asked to the pipeline's VLM one part type at a time,
with each photo of the capture on its own, and the majority taken. The question says how many such parts there are
and asks to follow ONE of them from its base to its tip (asked loosely, the model answers the number of parts as the
number of links). Prints one line "type=links,..." (prior, marked where used).
Usage (env simfoundry, server): segments_vlm.py <object name> <type1=count1,type2=count2,...> <image> [<image> ...]"""
import os, sys, re
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sf_vlm import ask
cat, ims = sys.argv[1], sys.argv[3:]
types = [(t.split('=')[0], int(t.split('=')[1]) if '=' in t else 1) for t in sys.argv[2].split(',') if t]; out = []
for t, n in types:
    others = [o for o, _ in types if o != t]
    q = (f"This photo shows one real {cat}. It has {n} {t}{'s' if n > 1 else ''}" + (f" (and also: {', '.join(others)}, ignore them)" if others else "") +
         f". Pick ONE {t} and follow it from where it attaches to the body to its tip. Count the places where that single {t} can bend "
         f"(hinge joints between rigid pieces; not the number of {t}s). Answer with: joints=<n>, links=<n> (links = joints + 1), and one short sentence.")
    votes = []
    for im in ims:
        r = ask(q, images=[im], max_new_tokens=100); m = re.search(r'joints\s*=\s*(\d+)', r)
        if m: votes.append(max(1, min(int(m.group(1)), 5)))   # moving links = joints: the count starts at the joint where the part attaches to the body, so each joint moves one link (joints + 1 also counted the piece on the body)
        print(f'[segments-vlm] {t} ({os.path.basename(im)}): {r.strip()}', file=sys.stderr)
    v = Counter(votes).most_common(); best = max(c for _, c in v) if v else 0
    out.append(f'{t}={min(k for k, c in v if c == best) if v else 1}'); print(f'[segments-vlm] {t}: votes {votes}', file=sys.stderr)
print(','.join(out))
