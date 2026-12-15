"""Articulation priors for parts that a still capture cannot observe (key travel, spring stiffness, hinge friction ...).
Asks the project's VLM (object category + part labels, and photos of the capture when given) for one JSON record per part type and
writes it with source = "prior:<model>", so every value in the asset is either measured or marked as a prior.
Whether a part moves in when pressed is asked once more on its own, per photo (majority): asked inside the long
record, the model tends to answer from what a part is called.
VLM: fixed to Qwen3-VL-8B-Instruct, run locally on the server GPU (sf_vlm.py; no API key or quota).
Usage (env simfoundry, server): articulation_prior.py <out.json> --category <object> --parts <type1,type2,...> [--images crop1.jpg ...]"""
import os, sys, json, re, argparse
sys.path.insert(0, os.environ['SF_SIMFOUNDRY'])   # SimFoundry package (SAM3 wrapper ...), set by sf_config.sh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from sf_vlm import ask, VLM_MODEL   # the one VLM: Qwen3-VL-8B, local
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--category', required=True); ap.add_argument('--parts', required=True); ap.add_argument('--images', nargs='*', default=[]); a = ap.parse_args();
parts = [p.strip() for p in a.parts.split(',') if p.strip()]
prompt = f"""You are giving physical-simulation priors for the real {a.category} in the photos (or a typical one if none).
For each part type below return how it moves when a robot interacts with it. Use typical real-world values.
Part types: {', '.join(parts)}
Return ONLY a JSON object: {{"<part type>": {{"joint": "prismatic" | "revolute" | "fixed",
 "axis": "face_normal" | "hinge" | "none", "travel_mm": number (prismatic, full press depth), "limit_deg": [min, max] (revolute, relative to current pose),
 "stiffness_N_per_m": number (prismatic return spring), "preload_N": number (force to start moving), "damping": number,
 "friction_Nm": number (revolute joint friction / holding torque), "mass_g": number (moving part),
 "height_mm": number (how far the part's top stands above the surface around it; 0 if flush), "note": short string}}}}
How to choose "joint": "prismatic" if the part moves in when pressed and springs back; "revolute" if it turns about
a hinge or pin; "fixed" ONLY if pressing or pushing it cannot move it at all (printed or stuck on). Judge each part by
how it moves, not by what it is called."""
import time
txt = ask(prompt + ('\nThe photos show the real object; use them where they tell (how far parts stand out, where they attach).' if a.images else ''), images=a.images)
m = re.search(r'\{.*\}', txt, re.S); data = json.loads(m.group(0))
out = {k: dict(v, source=f'prior:{VLM_MODEL}') for k, v in data.items()}
from collections import Counter
for k in out:                                                                       # does it move in when pressed? one plain question per part and photo, majority
    if out[k].get('joint') == 'revolute': continue
    v_ = []
    for im in (a.images or [None]):
        r = ask(f"This shows a real {a.category}. If a finger presses ONE {k} on it, does that {k} move in a little and then spring back "
                f"when released? Answer only 'yes' or 'no'.", images=[im] if im else [], max_new_tokens=5).strip().lower()
        v_.append('yes' if r.startswith('yes') else 'no')
    yes = Counter(v_)['yes'] > len(v_) / 2; out[k]['pressable_votes'] = v_
    if yes and out[k].get('joint') != 'prismatic':                                  # its numbers were given for a part that does not move: asked again for this part alone
        r = ask(f"A {k} on a real {a.category} moves in when a finger presses it and springs back when released. Give typical values for ONE {k}. "
                f"Return ONLY JSON: {{\"travel_mm\": number, \"stiffness_N_per_m\": number, \"preload_N\": number, \"mass_g\": number, \"height_mm\": number}}", images=a.images, max_new_tokens=120)
        try: vals = {kk: float(vv) for kk, vv in json.loads(re.search(r'\{.*\}', r, re.S).group(0)).items()}
        except Exception: vals = {}
        out[k].update(joint='prismatic', axis='face_normal', note=(out[k].get('note', '') + ' | joint and travel/spring from the press question').strip(' |'))
        out[k].update({kk: vv for kk, vv in vals.items() if vv > 0})
    if not yes and out[k].get('joint') == 'prismatic': out[k].update(joint='fixed', note=(out[k].get('note', '') + ' | fixed from the press question').strip(' |'))
json.dump(dict(category=a.category, parts=out), open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))
