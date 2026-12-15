"""Scene for the 360-degree render of an object WITHOUT an interactive asset (a rigid object, no moving parts): the Isaac asset
object.usdz (y up) referenced into a z-up stage, centred and standing on z = 0 (its collision mesh's bounds), with a dome light.
Usage: wrap_asset.py <object.usdz> <collision.ply> <out.usda>"""
import sys, os, trimesh
usdz, col, out = sys.argv[1:4]; b = trimesh.load(col).bounds; c = b.mean(0); t = (-c[0], c[2], -b[0][1])   # y up -> z up: (x, y, z) -> (x, -z, y)
open(out, 'w').write(f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{{
    def DomeLight "dome"
    {{
        float inputs:intensity = 1000
    }}
    def Xform "obj" (
        prepend references = @{os.path.abspath(usdz)}@
    )
    {{
        matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), ({t[0]}, {t[1]}, {t[2]}, 1) )
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
}}
''')
print(f'[wrap] {out}: {usdz} centred, standing on z = 0')
