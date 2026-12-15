"""What a robot can move on THIS object, asked once to the pipeline's VLM with photos of the capture (crops around the
object mask), so no object-specific value is written in the pipeline. Everything it returns is a prior and is marked so.
Returns JSON:
  moving : [{name, count, segments}]  part types that rotate/slide relative to the body (names an open-vocabulary
           segmentation model can find), how many of each are visible, rigid links in one of them (a finger: its phalanges)
  base   : name of the fixed main body
  hinged_panel : name of a large panel on a hinge (lid, door, screen) or ""
  face_parts   : small parts on the main face a robot can press or that must not be mistaken for the body (buttons,
                 keys, labels ...), or []
Usage (env simfoundry, server): object_profile.py <category> <out.json> <image> [<image> ...]"""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sf_vlm import ask, VLM_MODEL
cat, out, ims = sys.argv[1], sys.argv[2], sys.argv[3:]
prompt = f"""The photos show one real {cat} (several views of the same object). A robot will interact with it.
Look carefully at THIS object, not a typical one.
1. "moving": the part types that rotate or slide relative to the rest, as short names an open-vocabulary segmentation
   model can find in a photo. List a part type separately when it differs from the others in shape or in number of
   links. For each: "count" = how many of that part this object has, "segments" = how many rigid links ONE such part is
   made of (follow one part from where it attaches to its end and count the joints you see: links = joints + 1).
2. "base": the fixed main body the moving parts attach to.
3. "hinged_panel": if one moving part is a large flat panel turning on a hinge, its name, else "".
4. "face_parts": the kinds of small separate items on the main flat face (pressable or stuck on), each named as ONE
   single item, not the group or area they form together; [] if none.
Return ONLY JSON: {{"moving": [{{"name": "...", "count": 1, "segments": 1}}], "base": "...", "hinged_panel": "", "face_parts": []}}"""
txt = ask(prompt, images=ims); d = json.loads(re.search(r'\{.*\}', txt, re.S).group(0))
ident = lambda x: re.sub(r'[^a-z0-9]+', '_', str(x).strip().lower()).strip('_')     # part names become USD prim names: 'tripod leg' and 'tripod_leg' alike
d['moving'] = [dict(name=ident(m['name']), count=max(1, int(m.get('count', 1))), segments=max(1, int(m.get('segments', 1)))) for m in d.get('moving', []) if str(m.get('name', '')).strip()]
d['base'] = str(d.get('base', 'body')).strip().lower() or 'body'; d['hinged_panel'] = ident(d.get('hinged_panel', '') or '')
d['face_parts'] = [str(x).strip().lower() for x in d.get('face_parts', []) if str(x).strip()]
d.update(category=cat, source=f'prior:{VLM_MODEL} (photos of the capture)', images=[os.path.basename(p) for p in ims])
json.dump(d, open(out, 'w'), indent=1); print(json.dumps(d))
