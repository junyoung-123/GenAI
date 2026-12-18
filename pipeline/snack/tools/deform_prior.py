"""Is the captured object a thin sheet that bends (paper, card, cloth, a towel, a rubber mat), and of what kind? The pipeline's VLM
looks at photos of THIS capture and names the kind, then estimates what photos show: weight, grams per m2, how limp (1-5); those set
areal density / thickness / bending length (sheet) or mass / Young's modulus (volume) inside the kind's range (marked VLM estimate);
the rest comes from a general table per kind (general knowledge, not measured). The measured
values (size, thickness from the fitted shape) are added by sheet_mesh.py.
Writes <out.json>: {"deformable": bool, "kind": ..., "material": {...}, "source": ...}
Usage (env simfoundry, server): deform_prior.py <object name> <out.json> <photo> [<photo> ...] [--kind K (given: the VLM only estimates the numbers)]
       deform_prior.py --kind K <out.json>     kind given, no photos: the kind's general numbers
       deform_prior.py --update <prior.json> <cantilever.json>     one calibration step (exit 0: matched within 10%)
       deform_prior.py --measured <prior.json> <kg> [source]     a measured weight replaces the VLM's estimate (marked measured)
       deform_prior.py --area <prior.json> <sheet.npz | shape.npz>     shell, or measured weight: weight / surface area -> g per m2"""
import os, sys, re, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# per kind (general knowledge, not measured on this object): areal density kg/m2, thickness m, Peirce bending length m (the overhang
# at which a strip droops to 41.5 deg, halved: how stiff a sheet looks; copy paper 80 g/m2 ~7 cm, 300 g/m2 card ~13 cm, cotton
# shirting 150 g/m2 ~2 cm, denim / towel ~4 cm, 2 mm rubber ~5 cm), in-plane stretch and shear modulus Pa, friction.
# The simulator's bend stiffness is not set from a formula: cloth_demo.py --calib measures the bending length of a strip of the same
# mesh spacing in the simulator and deform_prior.py --update scales it until the strip matches (the discrete sheet bends more
# easily than plate theory says, and how much depends on the solver: copy paper at 5e10 Pa gave 36 / 68 / 73 / 161 mm at
# 120 Hz x 16, 120 x 64, 480 x 16, 480 x 64 iterations; so it is calibrated with the demo's own solver settings, which go up when
# the stiffness is capped). Steps by the measured slope of log bending length vs log bend stiffness.
KINDS = {                                                                              # stretch / shear: in-plane modulus x thickness ~2000 N/m (a sheet hardly
    'paper':        dict(density_kgm2=0.08, thickness_m=0.0001, bending_length_m=0.07, stretch=2e7, shear=7e6, friction=0.4),   # stretches under its own weight: 1e-4);
    'book':         dict(density_kgm2=0.06, thickness_m=0.00007, bending_length_m=0.035, stretch=2e7, shear=7e6, friction=0.4),  # its leaves: thin notebook paper (~60 g/m2, limp), bound at the spine (book_demo.py)
    'card':         dict(density_kgm2=0.30, thickness_m=0.0004, bending_length_m=0.13, stretch=5e6, shear=2e6, friction=0.4),    # the real GPa locks the triangle mesh
    'thin cloth':   dict(density_kgm2=0.15, thickness_m=0.0005, bending_length_m=0.02, stretch=4e6, shear=1e5, friction=0.6),    # (paper at 4e9 Pa stayed at 10 cm bending
    'thick cloth':  dict(density_kgm2=0.45, thickness_m=0.002, bending_length_m=0.04, stretch=1e6, shear=3e4, friction=0.7),     # length whatever the bend stiffness);
    'rubber sheet': dict(density_kgm2=1.5, thickness_m=0.002, bending_length_m=0.05, stretch=2e6, shear=7e5, friction=0.9),      # woven cloth shears easily
    'duvet':        dict(demo='cover', flat='rect', density_kgm2=0.35, thickness_m=0.04, bending_length_m=0.06, stretch=5e5, shear=2e4, friction=0.7),     # quilt / comforter: a cotton shell (~2 x 120 g/m2)
}                                                                                      # around down or fibre fill, a few cm thick, simulated as one thick sheet
VOLUME = {                                                                             # soft objects WITH volume (soft_demo.py: FEM volume deformable): density of the
    'padded garment': dict(shell=True, density_kgm2=0.4, thickness_m=0.004, bending_length_m=0.035, stretch=3e4, shear=1e3, friction=0.6),   # HOLLOW: a garment is
                      # quilted fabric around air, so its closed outer surface is simulated as a thick-cloth shell (surface deformable), not a filled volume:
                      # lifted it collapses and folds (a filled volume stayed a stiff lump); weight / surface area -> g per m2 (deform_prior.py --area)
                      # the shell stands for the padding's outer face, which shortens on the inside of a fold (the fill squashes): low in-plane stiffness
                      # (at cloth values, 1e6, the closed shell kept its shape like a ball)
    'cushion':        dict(demo='load', density_kgm3=40.0, youngs=2e4, poisson=0.3, friction=0.6),    # shell (soft foam 1e4-5e4 Pa), general knowledge
    'plush toy':      dict(density_kgm3=60.0, youngs=1.5e4, poisson=0.3, friction=0.6),
    'pillow':         dict(demo='load', density_kgm3=20.0, youngs=3e3, poisson=0.3, friction=0.6),     # fibre / down fill: ~1 kg over ~50 L, very soft;
                      # a head (~5 kg over ~0.03 m2, ~1.6 kPa) sinks to about half the loft: secant modulus ~3 kPa (general knowledge)
    'mattress':       dict(density_kgm3=45.0, youngs=6e4, poisson=0.3, friction=0.8),     # springs + foam: ~40 kg over ~1 m3; a firm top gives ~5-10 cm under a hand
    'sealed bag':     dict(demo='press', density_kgm3=150.0, poisson=0.45, friction=0.5, contents=True),   # a sealed film bag (chips, candy, a pouch): film around air and loose food;
                      # sealed, the air inside is kept, so pressed it bulges out sideways (Poisson near 0.5); a fingertip presses it (general knowledge).
                      # contents: what is in it is not part of the soft volume: only the air above them gives (the VLM: how full, hard or soft);
                      # packed tight with hard contents (a wrapped cookie) it does not give: rigid (sf_object.sh)
}
# what the VLM can judge from photos, turned into numbers inside each kind's range (so a wrong answer cannot leave the kind):
# sheet: grams per m2 (areal density; thickness scales with it) and limpness 1-5 (bending length, log between the range's ends);
# volume: whole weight in grams (density = weight / the shape's volume, in soft_demo.py) and limpness 1-5 (Young's modulus).
AIR = {1: 0.05, 2: 0.15, 3: 0.3, 4: 0.45, 5: 0.6}                                       # a bag with contents: VLM 1-5 -> the air's share of its thickness (general)
RANGE = {'paper': dict(gsm=(40, 120), c=(0.03, 0.09)), 'book': dict(gsm=(40, 100), c=(0.025, 0.06)), 'card': dict(gsm=(150, 400), c=(0.08, 0.16)),
         'thin cloth': dict(gsm=(60, 250), c=(0.01, 0.035)), 'thick cloth': dict(gsm=(200, 700), c=(0.025, 0.07)), 'rubber sheet': dict(gsm=(800, 3000), c=(0.03, 0.08)),
         'padded garment': dict(g=(200, 2000), c=(0.02, 0.08)), 'cushion': dict(g=(100, 3000), E=(3e3, 5e4)), 'plush toy': dict(g=(50, 3000), E=(2e3, 3e4)),
         'duvet': dict(gsm=(150, 800), c=(0.03, 0.10), t=(0.01, 0.12)), 'pillow': dict(g=(200, 2500), E=(1e3, 1.2e4)), 'mattress': dict(g=(5000, 80000), E=(2e4, 2e5)), 'sealed bag': dict(g=(5, 500), E=(3e3, 1e5))}
def vlm_material(name, kind, imgs):                                                    # the VLM's estimates for THIS object -> material numbers (marked)
    from sf_vlm import ask
    sheet_ = kind not in VOLUME; filled = kind in VOLUME and not VOLUME[kind].get('shell')   # a filled volume: softness, not limpness
    q = (f"These photos show a '{name}' ({kind}; the photo may show other things too: only the '{name}'). Estimate, numbers only, in exactly this format:\n"
         "weight_g: <weight of the whole object in grams>\n"
         + ("gsm: <its material's weight in grams per square metre>\n" if sheet_ else "")
         + (f"loft: <1 to 5, how thick and puffy it is lying flat compared with a TYPICAL {kind}: 1 = much thinner, 3 = typical, 5 = much thicker>\n" if 't' in RANGE[kind] else "")
         + ("quilting: <box, channel or none: how its filling is stitched: box = square cells, channel = long parallel tubes, none = not stitched through>\n" if 't' in RANGE[kind] else "")
         + ("edge: <piped or gusset: its border: piped = the two sides stitched together flat at the edge (thin border), gusset = a side wall keeps it full thickness to the edge>\n" if 't' in RANGE[kind] else "")
         + ("fill: <what it squeezes like when pressed, one of: " + ', '.join(f"{k} ({v[1]})" for k, v in FILLS.items()) + ">" if filled
            else f"limp: <1 to 5, compared with a TYPICAL {kind}: 1 = much limper / floppier than typical, 3 = typical, 5 = much stiffer than typical>")
         + ("\ninside: <the food inside it, a few words (read the package text if you can)>"
            "\nhard: <yes or no: is that food hard and does it keep its shape when pressed through the package (a cookie, a cracker, a candy, chips: yes; marshmallow, bread, cake: no)>"
            "\nfull: <1 to 5: how much of the package the food fills: 1 = mostly air, 5 = the food fills it tight>" if VOLUME.get(kind, {}).get('contents') else ""))
    txt = ask(q, images=imgs, max_new_tokens=120).strip(); num = lambda k: (lambda m_: float(m_.group(1)) if m_ else None)(re.search(k + r'\s*[:=]\s*([0-9.]+)', txt.lower()))
    R = RANGE[kind]; limp = float(np.clip(num('firm' if filled else 'limp') or 3, 1, 5)); out = dict(vlm_estimate=txt)
    def scale(lo, typ, hi):                                                        # 3 = the kind's typical value; 1 / 5 = the range's ends (log)
        return float(typ * (lo / typ) ** ((3 - limp) / 2) if limp < 3 else typ * (hi / typ) ** ((limp - 3) / 2))
    if kind in VOLUME:
        g = num('weight_g')
        if VOLUME[kind].get('shell'): c0, c1 = R['c']; out['bending_length_m'] = scale(c0, float(np.clip(VOLUME[kind]['bending_length_m'], c0, c1)), c1)
        else:                                                                              # its own answer -> Young's modulus through the fill's squeeze curve (no kind's value)
            fm_ = re.search(r'fill\s*[:=]\s*([a-z ]+)', txt.lower()); f_ = next((k for k in sorted(FILLS, key=len, reverse=True) if fm_ and k in fm_.group(1)), None)
            out['youngs'] = float(FILLS[f_ or 'fibre fill'][0]); out['fill'] = f_ or 'fibre fill (no answer)'
            out['youngs_source'] = f'VLM: squeezes like {out["fill"]} -> E {out["youngs"]:.0f} Pa at half the height (soft_fill.py; general values of fills)'
        if g: out['mass_kg'] = float(g) / 1000
        if VOLUME[kind].get('contents'):                                                   # the air above the contents gives; the contents do not (hard) or slowly (soft)
            fu_ = int(np.clip(round(num('full') or 3), 1, 5)); ai_ = 6 - fu_; hm_ = re.search(r'hard\s*[:=]\s*(yes|no)', txt.lower()); im_ = re.search(r'inside\s*[:=]\s*([^\n]+)', txt, re.I)
            out['air_share'] = AIR[ai_]; out['contents'] = 'soft' if hm_ and hm_.group(1) == 'no' else 'hard'; out['inside'] = im_.group(1).strip() if im_ else '?'
            out['air_source'] = f'VLM: {out["inside"]} ({out["contents"]}), fills it {fu_}/5 -> {AIR[ai_]:.0%} of its thickness is air that gives under a finger'
    else:
        gsm = num('gsm'); c0, c1 = R['c']; out['bending_length_m'] = scale(c0, float(np.clip(KINDS[kind]['bending_length_m'], c0, c1)), c1)
        if gsm: gsm = float(np.clip(gsm, *R['gsm'])); out['thickness_m'] = KINDS[kind]['thickness_m'] * gsm / (KINDS[kind]['density_kgm2'] * 1000); out['density_kgm2'] = gsm / 1000
        if 't' in R:                                                                       # filled kinds: the loft is not the shell's weight (1-5 like limp: an mm guess came out 15 mm)
            lf = float(np.clip(num('loft') or 3, 1, 5)); t0, t1 = R['t']; tt = KINDS[kind]['thickness_m']
            out['thickness_m'] = float(tt * (t0 / tt) ** ((3 - lf) / 2) if lf < 3 else tt * (t1 / tt) ** ((lf - 3) / 2))
            qm_ = re.search(r'quilting\s*[:=]\s*(box|channel|none)', txt.lower()); out['quilting'] = qm_.group(1) if qm_ else 'none'   # the cell size: measured (quilt_cells.py)
            em_ = re.search(r'edge\s*[:=]\s*(piped|gusset)', txt.lower()); out['edge'] = em_.group(1) if em_ else 'gusset'   # piped: the border pinched (sheet_loft.py)
    out['source'] = 'VLM estimate from the photos (weight / g per m2 / limpness 1-5 against a typical one of the kind: 3 = the kind\'s typical value), kept inside the kind\'s range; the rest general knowledge per kind'
    print(f'[deform-prior] VLM material: {txt!r} -> ' + ', '.join(f'{k} {v:.4g}' for k, v in out.items() if isinstance(v, float)), flush=True)
    return out
FILLS = {                                                                              # what a filled volume squeezes like (the VLM picks one: a comparison, not a number;
    'loose down':      (1.5e3, 'feathers, sinks almost flat under a hand'),               # asked for a number, it said 15% for a pillow and a mattress alike):
    'fibre fill':      (3e3, 'polyester stuffing, a head sinks about half'),            # Young's modulus at half the height (soft_fill.py), general values:
    'soft foam':       (1.5e4, 'sofa or memory foam, sinks slowly a few cm'),           # fibre: a head (~1.6 kPa) sinks half; soft PU foam IFD ~15 lb, firm ~40 lb
    'firm foam':       (4e4, 'seat or packing foam, hard to press in'),                  # (25% on 323 cm2); springs under foam: a hand ~5-10 cm, a person
    'springs':         (1e5, 'coil springs under padding, gives a few cm and pushes back'),   # standing ~5-10 cm; dense rubber foam: a few mm under a hand
    'dense rubber':    (3e5, 'solid rubber or dense foam mat, barely gives'),
    'trapped air':     (8e3, 'a sealed bag puffed with air, gives under a finger and springs back'),   # its overpressure a few kPa (general)
    'loose pieces':    (3e4, 'small hard pieces (candies, crackers) packed in a bag, gives a little and shifts'),
}
FILL = dict(poisson=0.3, friction=0.6)                                                 # a filled volume, any kind: fabric over fill (general); stiffness and weight: its own (VLM / measured)
def material(kind, imgs=None, name=None):                                              # kind table, then the VLM's estimates for this object (photos given)
    m = dict(VOLUME[kind]) if kind in VOLUME else dict(KINDS[kind])
    if imgs and kind in VOLUME and not m.get('shell'):                                  # a filled volume: nothing from a table of kinds but its demo (what is done with it)
        m = dict(FILL, demo=m['demo']) if 'demo' in m else dict(FILL); m['density_kgm3'] = VOLUME[kind]['density_kgm3']
        if 'poisson' in VOLUME[kind]: m['poisson'] = VOLUME[kind]['poisson']               # sealed: keeps its volume   # (density: only if no weight comes)
    if imgs: m.update(vlm_material(name, kind, imgs))
    if kind not in VOLUME or m.get('shell'): m['bend'] = plate_bend(m); m['bend_source'] = 'plate theory x 0.14 (first guess, calibrated next)'
    return m
def plate_bend(m):                                                                     # first guess: plate theory B = E t^3 / 12 (1 - nu^2) = w c^3, x 0.14 (calibrated: paper 3.6e8
    w = m['density_kgm2'] * 9.81; return 0.14 * 12 * (1 - 0.45 ** 2) * w * m['bending_length_m'] ** 3 / m['thickness_m'] ** 3   # vs 2.6e9 plate; thin cloth ~1.2e5 vs 9e5; 5 mm spacing, 480 Hz x 32)
def update(prior, cant):                                                               # one calibration step: bend *= (target / measured)^3 (c ~ B^(1/3))
    d = json.load(open(prior)); m = d['material']; cj = json.load(open(cant)); c = cj['bending_length_m']; t = m['bending_length_m']
    K = cj.get('key', 'bend'); PK = 'calib_prev' + K[4:]                                # each engine's stiffness calibrated on its own (surface: bend, PBD: bend_pbd)
    ok = abs(c / t - 1) < 0.1; old = m.get(K, 1.0); pv = m.get(PK)
    sl = 1 / 3                                                                          # log c vs log bend: 1/3 in theory (c ~ B^(1/3)); near the solver's limit much
    if pv is not None and abs(np.log(old / pv['bend'])) > 0.1:                         # flatter, so the slope is measured from the last two runs (secant)
        sl = float(np.clip(np.log(c / pv['c']) / np.log(old / pv['bend']), 0.02, 1 / 3))
    if not ok and c < t and sl <= 0.02 and old > pv['bend']:                           # stiffer does not bend less: the solver's iterations cap it
        IK = 'solver_iters' + K[4:]; m[IK] = min(256, 2 * int(m.get(IK, 32))); print(f'[deform-prior] stiffness capped by the solver: {m[IK]} position iterations ({K})', flush=True)
    elif not ok: m[K] = old * float(np.clip(np.exp(np.log(t / c) / sl), 1e-3, 1e3))
    m[PK] = dict(bend=old, c=c)
    m[K + '_source'] = f'calibrated in the simulator: strip bending length {c * 1000:.1f} mm vs {t * 1000:.0f} mm (kind prior) at bend {old:.3g} Pa'
    json.dump(d, open(prior, 'w'), indent=1); print(f'[deform-prior] calibration: bending length {c * 1000:.1f} mm, target {t * 1000:.0f} mm, {K} {old:.3g} -> {m[K]:.3g}' + (' (matched)' if ok else ''), flush=True)
    sys.exit(0 if ok else 1)
def area(prior, shape):                                                                # a hollow shell (padded garment), or a sheet whose weight was measured: weight over the
    import trimesh; d = json.load(open(prior)); m = d['material']; S = np.load(shape); A = float(trimesh.Trimesh(S['V'], S['F'], process=False).area)   # surface area -> g per m2
    if 'mass_kg' in m and (m.get('shell') or m.get('mass_source', '').startswith('measured')):
        w_ = 'measured weight' if m.get('mass_source', '').startswith('measured') else 'VLM weight'
        m['density_kgm2'] = m['mass_kg'] / A; m['bend'] = plate_bend(m); m['density_source'] = f"{w_} {m['mass_kg'] * 1000:.0f} g / shape surface {A:.2f} m2"
        json.dump(d, open(prior, 'w'), indent=1); print(f"[deform-prior] shell: {m['mass_kg'] * 1000:.0f} g over {A:.2f} m2 -> {m['density_kgm2'] * 1000:.0f} g/m2", flush=True)
    sys.exit(0)
def measured(prior, mass_kg, src):                                                     # a measured weight (scale, product sheet) replaces the VLM's estimate
    d = json.load(open(prior)); m = d['material']; old = m.get('mass_kg'); m['mass_kg'] = float(mass_kg); m['mass_source'] = f'measured: {src}'
    json.dump(d, open(prior, 'w'), indent=1); print(f"[deform-prior] weight measured {float(mass_kg) * 1000:.0f} g ({src}); VLM said {old * 1000 if old else float('nan'):.0f} g", flush=True); sys.exit(0)
def main():
    if sys.argv[1] == '--update': update(sys.argv[2], sys.argv[3])
    if sys.argv[1] == '--measured': measured(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 'given')
    if sys.argv[1] == '--area': area(sys.argv[2], sys.argv[3])
    args = sys.argv[1:]; given = None
    if '--kind' in args: i = args.index('--kind'); given = args[i + 1]; del args[i:i + 2]
    if given and len(args) == 1:                                                   # the kind given by the user, no photos: deform_prior.py --kind paper <out.json>
        assert given in KINDS or given in VOLUME, f'kind {given!r} not one of {list(KINDS) + list(VOLUME)}'
        json.dump(dict(deformable=True, kind=given, volume=given in VOLUME, material=dict(material(given), source='kind prior (general knowledge), given at run time')), open(args[0], 'w'), indent=1)
        print(f'[deform-prior] kind {given} (given, no photos) -> {args[0]}', flush=True); sys.exit(0)
    name, out, imgs = args[0], args[1], args[2:]
    if given:                                                                      # kind given by the user, numbers from the VLM on the photos
        assert given in KINDS or given in VOLUME, f'kind {given!r} not one of {list(KINDS) + list(VOLUME)}'
        res = dict(deformable=True, kind=given, volume=given in VOLUME, material=material(given, imgs, name), source='kind: given by the user; material: VLM estimates within the kind\'s range')
        json.dump(res, open(out, 'w'), indent=1); print(f'[deform-prior] {name}: {given} (given) -> {out}', flush=True); sys.exit(0)
    from sf_vlm import ask
    q = (f"These photos show a '{name}' (the photo may show other things too: judge only the '{name}'). Is it a thin flexible sheet that would bend, drape or fold under its own weight or "
         f"when picked up by a corner (paper, card, cloth, towel, garment, rubber mat, duvet), or a soft object with volume (padded garment, cushion, plush toy, pillow, mattress, a sealed bag of chips or candy that gives when pressed), or rigid (keeps its shape)? Answer with exactly one of: "
         + ', '.join(repr(k) for k in list(KINDS) + list(VOLUME)) + ", 'rigid'. Then on a second line, one short reason.")
    txt = ask(q, images=imgs, max_new_tokens=60); first = txt.strip().lower().splitlines()[0] if txt.strip() else 'rigid'
    kind = next((k for k in sorted(list(KINDS) + list(VOLUME), key=len, reverse=True) if k in first), None)
    res = dict(deformable=kind is not None, kind=kind or 'rigid', volume=kind in VOLUME, vlm_answer=txt.strip(), material=material(kind, imgs, name) if kind else {},
               source='kind: VLM (photos of this capture); material: VLM estimates within the kind\'s range, the rest general knowledge per kind')
    m_ = res['material']
    if m_.get('air_share') is not None and m_['air_share'] <= AIR[1] and m_.get('contents') == 'hard':   # packed tight, hard inside: it does not give
        res.update(deformable=False, rigid_reason=f'{kind}: packed tight with hard contents ({m_["air_source"]}): rigid'); print(f'[deform-prior] {res["rigid_reason"]}', flush=True)
    json.dump(res, open(out, 'w'), indent=1); print(f'[deform-prior] {name}: {res["kind"]} ({txt.strip().splitlines()[-1][:80] if txt.strip() else ""}) -> {out}', flush=True)
if __name__ == '__main__': main()
