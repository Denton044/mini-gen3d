"""Turn sheet of a sculpt (clay) or a textured GLB (flat colour): one tile per azimuth.

    Blender -b --python sheet.py -- <ply or glb> <out.png> [az,az,...] [tex|clay] [tile px] [x0,y0,z0,x1,y1,z1]

Figure frame: y up, facing +z. Azimuth 0 is the front, 90 the figure's left side. The box (figure coordinates)
frames a close-up instead of the whole model."""
import sys, math, bpy
from mathutils import Vector, Matrix
a = sys.argv[sys.argv.index("--") + 1:]
src, out = a[0], a[1]
azs = [float(v) for v in a[2].split(",")] if len(a) > 2 else [0, 45, 90, 180, 270, 315]
tex = len(a) > 3 and a[3] == "tex"
RES = int(a[4]) if len(a) > 4 else 700
bpy.ops.wm.read_factory_settings(use_empty=True)
if src.endswith(".ply"):
    bpy.ops.wm.ply_import(filepath=src, forward_axis="NEGATIVE_Z", up_axis="Y")
else:
    bpy.ops.import_scene.gltf(filepath=src)
obs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
mat = bpy.data.materials.new("clay"); mat.diffuse_color = (.62, .6, .58, 1)
for o in obs:
    if not tex:
        o.data.materials.clear(); o.data.materials.append(mat)
    for p in o.data.polygons: p.use_smooth = True
pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)])
if len(a) > 5:                                                   # close-up: figure (x, y, z) is Blender (x, -z, y)
    b = [float(v) for v in a[5].split(",")]
    lo, hi = Vector((b[0], -b[5], b[1])), Vector((b[3], -b[2], b[4]))
c, r = (lo + hi) / 2, max(hi - lo) / 2 * 1.08
s = bpy.context.scene
s.render.engine = "BLENDER_WORKBENCH"
s.display.shading.light = "STUDIO"; s.display.shading.show_cavity = True; s.display.shading.cavity_type = "BOTH"
s.display.shading.show_shadows = False; s.display.shading.color_type = "TEXTURE" if tex else "MATERIAL"
if tex:
    s.display.shading.light = "FLAT"; s.display.shading.show_cavity = False
s.render.resolution_x = s.render.resolution_y = RES
s.render.film_transparent = False
w = bpy.data.worlds.new("w"); s.world = w; w.color = (.2, .2, .22)
cam = bpy.data.cameras.new("c"); cam.type = "ORTHO"; cam.ortho_scale = 2 * r * 1.02
co = bpy.data.objects.new("c", cam); s.collection.objects.link(co); s.camera = co
import os
tiles = []
for i, az in enumerate(azs):
    t = math.radians(az)
    d = Vector((math.sin(t), -math.cos(t), 0.25)).normalized()        # blender: z up, figure front is -y after import
    co.location = c + d * r * 4
    co.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    s.render.filepath = f"{out}.{i}.png"; bpy.ops.render.render(write_still=True); tiles.append(s.render.filepath)
import numpy as np
ims = []
for p in tiles:
    im = bpy.data.images.load(p); n = np.array(im.pixels[:]).reshape(RES, RES, 4)[::-1]; ims.append(n); os.remove(p)
sheet = np.hstack(ims)[::-1]
o = bpy.data.images.new("o", sheet.shape[1], sheet.shape[0]); o.pixels = sheet.ravel().tolist()
o.filepath_raw = out; o.file_format = "PNG"; o.save()
