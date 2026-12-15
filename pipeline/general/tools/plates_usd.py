"""Plates (flat_plates.py) in an Isaac asset; a dark glossy one (screen, glass) as one colour, roughness 0.15, the scene reflected by the renderer.
Photo-textured plates: one textured mesh per plate under the body it belongs to, the same
for every object (build_articulated.py, build_parts_articulated.py). Roughness from the appearance, the rule of the PBR bake
(gs_bake_pbr.py): dark glossy texels (screens, glass, luma < 0.18) 0.3, the rest 0.75; no specular colour: the texture
already holds what the camera saw, reflections included, as the Gaussians do.
add_plates(stage, plates.json, body_path: name -> prim path, out_dir, wells=None) -> list of (plate, mesh prim path)
wells: optional {plate index: (nv, nu) depth map in metres}: the plate surface goes down there (wells under pressable parts)."""
import os, json, shutil, numpy as np, cv2
from pxr import UsdGeom, UsdShade, Sdf, Vt, Gf
def plate_grid(p, g_mm=1.0, wells=None):
    c0, e1, e2, n = (np.array(p[k]) for k in ('origin', 'e1', 'e2', 'n')); s = p['mm'] / 1000; nu, nv = p['size']
    g = max(1, int(round(g_mm / p['mm']))); mk = cv2.dilate((cv2.imread(p['mask'], 0) > 127).astype(np.uint8), np.ones((2 * g + 1, 2 * g + 1), np.uint8)) > 0   # cells past the outline: the mask cuts it (opacity)
    gu, gv = np.meshgrid(np.arange(0, nu + 1, g), np.arange(0, nv + 1, g)); H_, W_ = gu.shape
    cell = mk[np.clip(gv[:-1, :-1] + g // 2, 0, nv - 1), np.clip(gu[:-1, :-1] + g // 2, 0, nu - 1)]
    dep = wells[np.clip(gv, 0, nv - 1), np.clip(gu, 0, nu - 1)] if wells is not None else np.zeros(gu.shape)
    P3 = c0 + np.outer(gu.ravel() * s, e1) + np.outer(gv.ravel() * s, e2) - np.outer(dep.ravel(), n)
    idx = np.arange(H_ * W_).reshape(H_, W_); a_, b_, c_, d_ = idx[:-1, :-1][cell], idx[:-1, 1:][cell], idx[1:, 1:][cell], idx[1:, :-1][cell]
    fd = np.r_[np.c_[a_, c_, b_], np.c_[a_, d_, c_]]; used = np.unique(fd); rm = -np.ones(H_ * W_, int); rm[used] = np.arange(len(used))
    uv = np.c_[gu.ravel()[used] / nu, 1 - gv.ravel()[used] / nv]; return P3[used], rm[fd], uv
def material(st, path, tex, out, mask=None):
    t_ = f'{out}/{os.path.basename(tex)}'
    if os.path.abspath(tex) != os.path.abspath(t_): shutil.copy(tex, t_)
    im = cv2.imread(t_).astype(np.float32) / 255; luma = cv2.GaussianBlur(im @ [0.114, 0.587, 0.299], (0, 0), 3); rp = t_.rsplit('.', 1)[0] + '_rough.png'
    cv2.imwrite(rp, (np.where(luma < 0.18, 0.3, 0.75) * 255).astype(np.uint8))
    mt = UsdShade.Material.Define(st, path); sh = UsdShade.Shader.Define(st, f'{path}/pbr'); sh.CreateIdAttr('UsdPreviewSurface')
    rd = UsdShade.Shader.Define(st, f'{path}/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st'); rd.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    tx = UsdShade.Shader.Define(st, f'{path}/tex'); tx.CreateIdAttr('UsdUVTexture'); tx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(t_))
    tx.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB'); tx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), 'rgb')
    tr = UsdShade.Shader.Define(st, f'{path}/rough'); tr.CreateIdAttr('UsdUVTexture'); tr.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(rp))
    tr.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw'); tr.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); tr.CreateOutput('r', Sdf.ValueTypeNames.Float)
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(tr.ConnectableAPI(), 'r'); sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1); sh.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))   # the photo texture already holds the
    # reflections the camera saw (like the Gaussians next to it); a specular lobe on top would add the studio dome again (grey sheen on black faces)
    if mask:                                                                       # the outline at texel resolution (0.25 mm), not at the 1 mm mesh cells
        m_ = f'{out}/{os.path.basename(mask)}'
        if os.path.abspath(mask) != os.path.abspath(m_): shutil.copy(mask, m_)
        to = UsdShade.Shader.Define(st, f'{path}/alpha'); to.CreateIdAttr('UsdUVTexture'); to.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(m_))
        to.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw'); to.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); to.CreateOutput('r', Sdf.ValueTypeNames.Float)
        sh.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(to.ConnectableAPI(), 'r'); sh.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.5)
    mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface'); return mt
def mesh(st, path, P, F, uv, mt, src):
    me = UsdGeom.Mesh.Define(st, path); me.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in P])); me.CreateFaceVertexCountsAttr([3] * len(F))
    me.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(F).reshape(-1)]); me.CreateSubdivisionSchemeAttr('none'); me.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(me).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uv]))
    UsdShade.MaterialBindingAPI.Apply(me.GetPrim()).Bind(mt); me.GetPrim().CreateAttribute('sf:source:measured', Sdf.ValueTypeNames.String).Set(src); return me
def drawn(plates_json, i=None):                                                   # flat_plates.py --draw 0: the plates are a reference only, except dark glossy ones
    if not (plates_json and os.path.exists(plates_json)): return False
    d = json.load(open(plates_json)); ps = [p for p in d['plates'] if i is None or p['i'] == i]
    return bool(d.get('draw', True) and (i is None or ps)) or any(p.get('drawn') for p in ps)
def glossy(st, path, colour, mask, out, rough=0.15):                                         # dark glossy face (screen, glass): one measured colour, smooth dielectric;
    mt = UsdShade.Material.Define(st, path); sh = UsdShade.Shader.Define(st, f'{path}/pbr'); sh.CreateIdAttr('UsdPreviewSurface')   # the scene's own reflections
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) ** 2.2 for c in colour]))   # sRGB -> linear
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(rough)); sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0); sh.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.5)
    m_ = f'{out}/{os.path.basename(mask)}'
    if os.path.abspath(mask) != os.path.abspath(m_): shutil.copy(mask, m_)
    rd = UsdShade.Shader.Define(st, f'{path}/st'); rd.CreateIdAttr('UsdPrimvarReader_float2'); rd.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st'); rd.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    to = UsdShade.Shader.Define(st, f'{path}/alpha'); to.CreateIdAttr('UsdUVTexture'); to.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(os.path.abspath(m_))
    to.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw'); to.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), 'result'); to.CreateOutput('r', Sdf.ValueTypeNames.Float)
    sh.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(to.ConnectableAPI(), 'r'); sh.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.5)
    mt.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface'); return mt
def add_plates(st, plates_json, body_path, out, looks, wells=None):
    if not drawn(plates_json): return []
    res = []
    for p in json.load(open(plates_json))['plates']:
        bp = body_path(p['body'])
        if bp is None or not drawn(plates_json, p['i']): continue
        mt = glossy(st, f"{looks}/plate_{p['i']}", p['uniform'], p.get('mask_plain', p['mask']), out, p.get('rough', 0.15)) if 'uniform' in p else material(st, f"{looks}/plate_{p['i']}", p['texture'], out, p['mask'])
        P, F, uv = plate_grid(p, wells=(wells or {}).get(p['i']))
        path = f"{bp}/plate_{p['i']}"; mesh(st, path, P, F, uv, mt, f"flat face of the fitted mesh ({p['area_cm2']} cm2), texture from frames {p['frames']}"); res.append((p, path))
        print(f"[plates] plate {p['i']} on {bp}: {len(F)} triangles", flush=True)
    return res
