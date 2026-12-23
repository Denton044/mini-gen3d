"""Spin video of any GLB (Blender, background): the model turns once under fixed lights. `mg spin` runs this.

    Blender -b --python spin.py -- <model.glb> <out.mp4> [--frames 144] [--fps 24] [--res 1080] [--elev 12] [--still N] [--clay]

Framed on the model's bounds, perspective 85 mm, EEVEE, view transform Standard, mid-grey background. Frame 1 shows the
front (glTF +Z); the model turns counter-clockwise seen from above. --still N renders only frame N to <out>.png.
Not to be confused with scripts/turntable/, which rebuilds a model FROM a recording.
"""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
opt = lambda n, d: type(d)(argv[argv.index(n) + 1]) if n in argv else d
frames, fps, res, elev, still = opt("--frames", 144), opt("--fps", 24), opt("--res", 1080), opt("--elev", 12.0), opt("--still", 0)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
if "--clay" in argv:  # unpainted: one plain grey material on everything
    clay = bpy.data.materials.new("clay")
    clay.diffuse_color = (0.62, 0.6, 0.58, 1)
    clay.roughness = 0.85
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(clay)
sc = bpy.context.scene
meshes = [o for o in sc.objects if o.type == "MESH"]
pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo = Vector([min(p[i] for p in pts) for i in range(3)])
hi = Vector([max(p[i] for p in pts) for i in range(3)])
ctr, size = (lo + hi) / 2, (hi - lo).length
print("bounds", tuple(lo), tuple(hi))

pivot = bpy.data.objects.new("pivot", None)  # the model turns, camera and lights stay
sc.collection.objects.link(pivot)
pivot.location = (ctr.x, ctr.y, 0)
for o in [o for o in sc.objects if o.parent is None and o is not pivot]:
    mw = o.matrix_world.copy()
    o.parent = pivot
    o.matrix_world = mw
pivot.rotation_euler = (0, 0, 0)
pivot.keyframe_insert("rotation_euler", frame=1)
pivot.rotation_euler = (0, 0, 2 * math.pi)
pivot.keyframe_insert("rotation_euler", frame=frames + 1)
act = pivot.animation_data.action
try:
    curves = act.fcurves
except AttributeError:  # layered actions
    curves = [fc for layer in act.layers for strip in layer.strips for cb in strip.channelbags for fc in cb.fcurves]
for fc in curves:
    for k in fc.keyframe_points:
        k.interpolation = "LINEAR"

cd = bpy.data.cameras.new("cam")
cd.lens, cd.sensor_width = 85, 36
cam = bpy.data.objects.new("cam", cd)
sc.collection.objects.link(cam)
sc.camera = cam
half = 0.5 * max(hi.z - lo.z, math.hypot(hi.x - lo.x, hi.y - lo.y)) * 1.25
dist = half / math.tan(math.atan(18 / 85))
e = math.radians(elev)
cam.location = Vector((ctr.x, ctr.y - dist * math.cos(e), ctr.z + dist * math.sin(e)))
cam.rotation_euler = (Vector((ctr.x, ctr.y, ctr.z)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cd.clip_start, cd.clip_end = dist / 100, dist * 10

for name, d, energy in (("key", (-0.6, -1.0, 1.1), 3.2), ("fill", (0.9, -0.8, 0.5), 1.2), ("rim", (0.3, 1.0, 0.9), 1.5)):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy, ld.angle = energy, math.radians(25)
    lo_ = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(lo_)
    lo_.rotation_euler = (-Vector(d)).to_track_quat("-Z", "Y").to_euler()
sc.world = bpy.data.worlds.new("w")
sc.world.use_nodes = True
bg = sc.world.node_tree.nodes["Background"]
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.21, 0.21, 0.21, 1), 1.0

sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x = sc.render.resolution_y = res
sc.render.fps = fps
sc.view_settings.view_transform, sc.view_settings.look = "Standard", "None"
sc.frame_start, sc.frame_end = 1, frames
if still:
    sc.frame_set(still)
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = dst + ".png"
    bpy.ops.render.render(write_still=True)
else:
    im = sc.render.image_settings
    if hasattr(im, "media_type"):
        im.media_type = "VIDEO"
    im.file_format = "FFMPEG"
    ff = sc.render.ffmpeg
    ff.format, ff.codec, ff.constant_rate_factor, ff.gopsize = "MPEG4", "H264", "HIGH", fps
    ff.audio_codec = "NONE"
    sc.render.filepath = dst
    bpy.ops.render.render(animation=True)
print("done", dst)
