"""Blender: lit turn sheet of a Tabletop GLB, five full views and five of the head.

    Blender -b --python shots.py -- <glb> <out dir> <head x in metres>"""
import math
import sys

import bpy
from mathutils import Vector

glb, out, hx = sys.argv[sys.argv.index("--") + 1:][:3]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
s = bpy.context.scene
s.render.engine, s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CYCLES", "CPU", 24, False
s.view_settings.view_transform = "Standard"
s.render.resolution_x = s.render.resolution_y = 800
w = bpy.data.worlds.new("w")
s.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .57, .6, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = .75
lights = []
for name, energy, rot in (("key", 2.6, (50, 0, 35)), ("fill", .9, (65, 0, -60))):
    l = bpy.data.lights.new(name, "SUN")
    l.energy, l.angle = energy, .15
    o = bpy.data.objects.new(name, l)
    o.rotation_euler = [math.radians(x) for x in rot]
    s.collection.objects.link(o)
    lights.append((o, math.radians(rot[2])))
cam = bpy.data.cameras.new("cam")
cam.lens, cam.clip_start = 85, .001
c = bpy.data.objects.new("cam", cam)
s.collection.objects.link(c)
s.camera = c
m = [o for o in s.objects if o.type == "MESH"][0]
top = max((m.matrix_world @ Vector(b)).z for b in m.bound_box)
full = [(f"full{a}", a, (0, 0, top / 2), top * 3) for a in (0, 45, 90, 180, 270)]
head = [(f"head{a}", a, (float(hx), 0, top - .0065), .036) for a in (0, 35, -35, 180, 90)]
for name, az, centre, dist in full + head:
    t = math.radians(az)
    v = Vector((-math.sin(t), -math.cos(t), .12)).normalized()
    c.location = Vector(centre) + v * dist
    c.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
    for o, base in lights:
        o.rotation_euler[2] = base - t
    s.render.filepath = f"{out}/{name}.png"
    bpy.ops.render.render(write_still=True)
