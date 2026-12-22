"""Reproducible head inspection renders for the paladin face study (Blender, background).

    Blender --background --python head_sheet.py -- <model.glb> <out_dir> [--modes clay,base,lit] [--head cx,cy,cz,size]
                                                   [--views ref,face,l34,r34,lprof,rprof,rear] [--gameplay]
                                                   [--transparent] [--res 1024]

Conventions (shared by every variant so crops are comparable):
- Model imported as-is (glTF Y-up -> Blender Z-up; the figure faces -Y). No transforms applied.
- Orthographic cameras aimed at the head centre; 1024 x 1024; ortho_scale = head size. Elevation 0 except 'rear'
  (0) and the gameplay proxy (45 deg). Azimuth 0 = camera on -Y looking at the front. Positive azimuth turns the
  camera toward the figure's left (Blender +X side... see camera-map.json for exact matrices).
- 'game1' to 'game4' = Tabletop's opening camera (51.6 deg down), azimuth 34.4 and every 90 deg from there.
- 'face' view = azimuth/elevation/roll given by --face az,el,roll (defaults to the reference view) so the head
  tilt is kept: the camera rolls with the head, it never straightens the face.
- Colour management: view transform Standard, look None, exposure 0, gamma 1 (no AgX/Filmic tone curve).
- clay: material replaced by grey diffuse (0.5, roughness 1), no textures, no normal maps, two soft area lights.
- base: base colour image fed into an Emission shader at strength 1, no lights influence (diagnosis of unlit paint).
- lit : the untouched imported material, same two soft area lights + dim world.
Writes <out_dir>/<mode>_<view>.png and <out_dir>/camera-map.json (camera matrices, ortho scale, lights, colour).
"""
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, out_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


modes = opt("--modes", "clay,base,lit").split(",")
views = opt("--views", "ref,face,l34,r34,lprof,rprof,rear").split(",")
head = [float(v) for v in opt("--head", "nan,nan,nan,nan").split(",")]
face_az, face_el, face_roll = [float(v) for v in opt("--face", "0,0,0").split(",")]
res = int(opt("--res", "1024"))
gameplay = "--gameplay" in argv
os.makedirs(out_dir, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
pts = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
if math.isnan(head[0]):  # auto: top 11% of the figure, median x/y of those vertices
    top = [p for p in pts if p.z > hi.z - 0.11 * (hi.z - lo.z)]
    xs, ys = sorted(p.x for p in top), sorted(p.y for p in top)
    head = [xs[len(xs) // 2], ys[len(ys) // 2], hi.z - 0.06 * (hi.z - lo.z), 0.14 * (hi.z - lo.z)]
hc, hsize = Vector(head[:3]), head[3]

sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x = sc.render.resolution_y = res
sc.render.film_transparent = "--transparent" in argv  # RGBA with alpha, e.g. for paint reference images
sc.render.image_settings.color_mode = "RGBA" if sc.render.film_transparent else "RGB"
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.view_settings.exposure = 0.0
sc.view_settings.gamma = 1.0
sc.world = bpy.data.worlds.new("w")
sc.world.use_nodes = True
bg = sc.world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.35, 0.35, 0.35, 1)
bg.inputs[1].default_value = 0.6

# two soft neutral area lights, fixed relative to world (not to the camera) so all views share lighting
lights = []
for name, loc, energy in (("key", (-1.2, -2.0, 2.2), 40.0), ("fill", (1.6, -1.2, 1.4), 15.0)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy, ld.size, ld.color = energy, 1.5, (1, 1, 1)
    lo_ = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(lo_)
    lo_.location = Vector(loc)
    lo_.rotation_euler = (hc - lo_.location).to_track_quat("-Z", "Y").to_euler()
    lights.append({"name": name, "location": list(loc), "energy": energy, "size": 1.5})

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
cam.data.clip_start, cam.data.clip_end = 0.01, 20

orig_mats = {o.name: list(o.data.materials) for o in meshes}
clay = bpy.data.materials.new("clay")
clay.use_nodes = True
b = clay.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1)
b.inputs["Roughness"].default_value = 1.0


def emission_copy(m):
    e = m.copy()
    nt = e.node_tree
    img = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
    for n in list(nt.nodes):
        if n.type not in ("TEX_IMAGE", "OUTPUT_MATERIAL"):
            nt.nodes.remove(n)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    if img is not None:
        nt.links.new(img.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return e


def set_mode(mode):
    for o in meshes:
        mats = orig_mats[o.name]
        for i in range(len(o.data.materials)):
            o.data.materials[i] = clay if mode == "clay" else (emission_copy(mats[i]) if mode == "base" else mats[i])
    for l in lights:
        bpy.data.objects[l["name"]].hide_render = (mode == "base")
    bg.inputs[1].default_value = 1.0 if mode == "base" else 0.6
    if mode == "base":
        bg.inputs[0].default_value = (0.35, 0.35, 0.35, 1)


VIEWS = {"ref": (0, 0, 0), "face": (face_az, face_el, face_roll), "l34": (-45, 0, 0), "r34": (45, 0, 0),
         "lprof": (-90, 0, 0), "rprof": (90, 0, 0), "rear": (180, 0, 0)}
# What a player sees: Tabletop's camera opens at pitch 0.9 rad, yaw 0.6 rad (client/src/Table/OrbitCamera.cs). Minis
# face any way on the table, so the same height is seen from four sides.
GAME_EL, GAME_AZ = math.degrees(0.9), math.degrees(0.6)
VIEWS.update({f"game{i + 1}": (GAME_AZ + 90 * i, GAME_EL, 0) for i in range(4)})


def aim(az, el, roll, target, dist, scale):
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = target + d * dist
    q = (target - cam.location).to_track_quat("-Z", "Y")
    cam.rotation_euler = (q @ Matrix.Rotation(math.radians(roll), 4, "Z").to_quaternion()).to_euler()
    cam.data.ortho_scale = scale


record = {"model": src, "head_center": list(hc), "head_size": hsize, "bounds": [list(lo), list(hi)],
          "resolution": res, "engine": sc.render.engine, "color": {"view_transform": "Standard", "look": "None",
          "exposure": 0, "gamma": 1}, "world": {"color": 0.35, "strength_lit": 0.6, "strength_base": 1.0},
          "lights": lights, "azimuth_convention": "0 = camera on -Y facing the front; +az moves camera toward +X",
          "cameras": {}}
for mode in modes:
    set_mode(mode)
    for v in views:
        az, el, roll = VIEWS[v]
        aim(az, el, roll, hc, 4.0, hsize)
        bpy.context.view_layer.update()
        sc.render.filepath = os.path.join(out_dir, f"{mode}_{v}.png")
        bpy.ops.render.render(write_still=True)
        record["cameras"][v] = {"az": az, "el": el, "roll": roll, "ortho_scale": hsize,
                                "matrix_world": [list(r) for r in cam.matrix_world]}
if gameplay:  # 128 px figure height at 45 deg elevation, whole body, lit
    set_mode("lit")
    H = hi.z - lo.z
    sc.render.resolution_x, sc.render.resolution_y = 160, 160
    aim(0, 45, 0, (lo + hi) / 2, 6.0, H * 160 / 128)
    sc.render.filepath = os.path.join(out_dir, "gameplay.png")
    bpy.ops.render.render(write_still=True)
    record["cameras"]["gameplay"] = {"az": 0, "el": 45, "figure_px": 128, "ortho_scale": H * 160 / 128,
                                     "matrix_world": [list(r) for r in cam.matrix_world]}
    if not any(math.isnan(v) for v in head[:3]):  # where the head lands, for compare.py's head crop
        from bpy_extras.object_utils import world_to_camera_view
        bpy.context.view_layer.update()
        c = world_to_camera_view(sc, cam, Vector(head[:3]))
        record["cameras"]["gameplay"]["head_px"] = [round(c.x * 160, 1), round((1 - c.y) * 160, 1)]
json.dump(record, open(os.path.join(out_dir, "camera-map.json"), "w"), indent=1)
print("wrote", out_dir, "head", [round(x, 4) for x in head])
