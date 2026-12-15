"""What the object in ONE photo hangs on, is held by or stands on that shows INSIDE its outline (a hanger through a jacket's
collar, a hand holding a sheet, a clip, a stand): its name for SAM3, or 'none'. The same question for every object (VLM, Qwen3-VL).
Why: the photo is the AI shape's input and the texture; a hanger bar seen inside the collar was modelled and painted onto the jacket.
Usage (server, simfoundry env): photo_holder.py <photo> "<object name>"   prints: [photo-holder] <name>|none"""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sf_vlm import ask
photo, name = sys.argv[1], sys.argv[2]
q = (f"This photo shows a {name}. Is it hung on, held by, clipped to or propped on some OTHER object (for example a hanger, a hand, "
     f"a clip, a stand) that is visible in the photo overlapping the {name} or inside its outline? The table or floor it simply lies on "
     "does not count. Answer with only the other object's short name in English (one or two words), or 'none'.")
txt = ask(q, images=[photo], max_new_tokens=12).strip().lower(); w = re.sub(r'[^a-z ]', '', txt.splitlines()[0] if txt else '').strip()
w = 'none' if not w or w.startswith('none') or w.startswith('no ') or w == 'no' or w in ('table', 'floor') else ' '.join(w.split()[:2])
print(f'[photo-holder] {w}', flush=True)
