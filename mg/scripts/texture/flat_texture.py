"""Flat-colour texture the size of a GLB's atlas: rendering a model with it separates geometry defects (still
visible under light) from paint defects (gone). The first diagnostic before any paint fix.

    python flat_texture.py <model.glb> <out.png> [--rgb 200,170,120]
"""
import sys

import trimesh
from PIL import Image

m = trimesh.load(sys.argv[1], force="mesh")
mat = m.visual.material
img = getattr(mat, "baseColorTexture", None) or mat.image
rgb = tuple(int(v) for v in (sys.argv[sys.argv.index("--rgb") + 1] if "--rgb" in sys.argv else "200,170,120").split(","))
Image.new("RGB", img.size, rgb).save(sys.argv[2])
print(sys.argv[2], img.size, rgb)
