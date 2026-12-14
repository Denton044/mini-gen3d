"""Blender: replace the base-colour image of a single-material GLB and export a new GLB (geometry untouched).

    Blender --background --python swap_texture.py -- <in.glb> <basecolor.png> <out.glb>
"""
import sys

import bpy

glb, png, out = sys.argv[sys.argv.index("--") + 1:][:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
imgs = [n.image for m in bpy.data.materials if m.use_nodes for n in m.node_tree.nodes
        if n.type == "TEX_IMAGE" and n.image]
assert len(imgs) == 1, f"expected one texture, found {len(imgs)}"
img = imgs[0]
new = bpy.data.images.load(png)
new.colorspace_settings.name = "sRGB"
for m in bpy.data.materials:
    if m.use_nodes:
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image == img:
                n.image = new
new.pack()
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_image_format="AUTO", export_yup=True,
                          export_apply=False)
print("wrote", out)
