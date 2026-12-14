"""Quick textured preview of any GLB at any scale: front, three-quarter, side, back, other side, framed to its bounds.

    blender --background --python preview.py -- <model.glb> <out.png> [--solid]

Workbench, so it takes seconds; --solid shows the shape in grey without the texture.
"""
import sys, math, os
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
solid = "--solid" in argv

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.abspath(src))
obs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
centre, size = (lo + hi) / 2, max(hi - lo)
print("bounds", tuple(round(v, 4) for v in lo), tuple(round(v, 4) for v in hi))

sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading
sh.light = 'STUDIO'
sh.color_type = 'SINGLE' if solid else 'TEXTURE'
sh.show_cavity = True
sc.render.resolution_x, sc.render.resolution_y = 600, 800
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0.35, 0.35, 0.35)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = 'ORTHO'; cam.data.ortho_scale = size * 1.15

tiles = []
for i, az in enumerate((0, 45, 90, 180, 270)):
    a = math.radians(az)
    d = Vector((math.sin(a), -math.cos(a), 0.25)).normalized()
    cam.location = centre + d * size * 3
    cam.rotation_euler = (centre - cam.location).to_track_quat('-Z', 'Y').to_euler()
    p = dst.replace(".png", f"_{i}.png")
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    tiles.append(p)

# montage the four views side by side
imgs = [bpy.data.images.load(p) for p in tiles]
w, h = imgs[0].size
out = bpy.data.images.new("sheet", w * len(imgs), h)
import numpy as np
buf = np.zeros((h, w * len(imgs), 4), dtype=np.float32)
for i, im in enumerate(imgs):
    px = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)
    buf[:, i * w:(i + 1) * w] = px
out.pixels = buf.ravel()
out.filepath_raw = dst; out.file_format = 'PNG'; out.save()
for p in tiles:
    os.remove(p)
print("wrote", dst)
