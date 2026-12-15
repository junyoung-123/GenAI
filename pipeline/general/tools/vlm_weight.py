"""Weight of THIS object from photos, asked to the pipeline's VLM (a prior, marked), for a rigid asset made from one photo when no
measured weight is given. The photo may show other things: the VLM is told to judge only the named object.
Usage (env simfoundry, server): vlm_weight.py <object name> <out.json> <photo> [<photo> ...]
Also the share of the weight in the bottom part it stands on (a marble base under a brass arm): where the centre of mass is.
Writes {"mass_kg", "mass_source", "base_share", "vlm_answer"}"""
import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sf_vlm import ask
name, out, ims = sys.argv[1], sys.argv[2], sys.argv[3:]
txt = ask(f"The photos show a '{name}' (the photo may show other things too: judge only the '{name}'). Estimate its weight. "
          "Answer with numbers only, in exactly this format:\nweight_g: <weight of the whole object in grams>\n"
          "base_share: <percent of that weight in the bottom part it stands on (base, stand, feet); 0 if it has no separate base>", images=ims, max_new_tokens=60).strip()
m = re.search(r'weight_g\s*[:=]\s*([0-9.]+)', txt.lower()) or re.search(r'([0-9.]+)', txt)
if not m: raise SystemExit(f'[vlm-weight] no number in {txt!r}')
kg = min(max(float(m.group(1)), 1.0), 1e6) / 1000
b_ = re.search(r'base_share\s*[:=]\s*([0-9.]+)', txt.lower()); bs = min(max(float(b_.group(1)), 0.0), 100.0) / 100 if b_ else 0.0
json.dump(dict(mass_kg=kg, mass_source=f'VLM estimate from the photo ({txt!r})', base_share=bs, base_share_source='VLM, prior', vlm_answer=txt), open(out, 'w'), indent=1)
print(f'[vlm-weight] {name}: {kg * 1000:.0f} g, {bs:.0%} of it in the base (VLM, prior) -> {out}', flush=True)
