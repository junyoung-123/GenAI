"""Kinds of small separate items on an object's main flat face (keys, buttons, labels ...), asked to the pipeline's VLM
with the face image itself (plate_ortho.py), so the SAM3 prompts for the face come from THIS object. Each name is
checked once more: a name given for an area of many like items is replaced by the name of ONE of them. Prints one line:
"name1,name2,..." (prior; the items themselves are then found and measured in the image by SAM3).
Usage (env simfoundry, server): face_parts_vlm.py <face image> <object name>"""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sf_vlm import ask
img, cat = sys.argv[1:3]
txt = ask(f"This is a top-down photo of the main flat face of a {cat}. List the kinds of small separate items on it (pressable "
          f"or stuck on), each named as ONE single item, not the group or area they form together. Return ONLY a JSON list of short names.", images=[img], max_new_tokens=120)
names = [str(x).strip().lower() for x in json.loads(re.search(r'\[.*\]', txt, re.S).group(0)) if str(x).strip()]
out = []
for n in dict.fromkeys(names):                                                       # a name given for a whole area of many like items -> the name of ONE of them
    r = ask(f"This is a top-down photo of the main flat face of a {cat}. Look at the '{n}'. Is it ONE single item, or an area made of "
            f"many separate items of the same kind next to each other? Answer exactly 'single' or 'many: <short name of ONE of those items>'.", images=[img], max_new_tokens=30).strip().lower()
    mm = re.search(r'many\s*:\s*([a-z0-9 \-]+)', r); out.append(mm.group(1).strip() if mm else n); print(f'[face-parts] {n}: {r}', file=sys.stderr)
print(','.join(dict.fromkeys(out)))
