"""Write a GLB's base-colour image to a PNG (sRGB, as stored).

    python extract_texture.py <model.glb> <out.png>
"""
import sys

import trimesh

m = trimesh.load(sys.argv[1], force="mesh")
mat = m.visual.material
img = getattr(mat, "baseColorTexture", None) or mat.image
img.convert("RGB").save(sys.argv[2])
print(sys.argv[2], img.size)
