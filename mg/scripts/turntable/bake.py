"""Blender: relief of solid.ply as a tangent-space normal map on color.glb's atlas -> normal.png and master.glb.

    Blender -b --python bake.py -- <data dir> <texture size>"""
import math
import sys

import bmesh
import bpy
import numpy as np

D, TS = sys.argv[sys.argv.index("--") + 1:][:2]
TS = int(TS)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=D + "/color.glb")
lo = [o for o in bpy.data.objects if o.type == "MESH"][0]
bpy.context.view_layer.objects.active = lo
lo.select_set(True)
bpy.ops.object.transform_apply()
bm = bmesh.new()
bm.from_mesh(lo.data)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
bm.to_mesh(lo.data)
bm.free()
if lo.data.has_custom_normals:
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
bpy.ops.object.shade_smooth()
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.wm.ply_import(filepath=D + "/solid.ply")
hi = bpy.context.object
hi.rotation_euler = (math.pi / 2, 0, 0)                       # glTF y up -> Blender z up
bpy.ops.object.transform_apply()
bpy.ops.object.shade_smooth()
a, b = np.array([list(c) for c in lo.bound_box]), np.array([list(c) for c in hi.bound_box])
gap = float(max(abs(a.min(0) - b.min(0)).max(), abs(a.max(0) - b.max(0)).max()))
if gap > .02:
    raise SystemExit(f"low and high sculpt do not line up (bounds differ by {gap:.3f})")

nt = lo.data.materials[0].node_tree
im = bpy.data.images.new("normal", TS, TS, alpha=False, float_buffer=False)
im.colorspace_settings.name = "Non-Color"
tn = nt.nodes.new("ShaderNodeTexImage")
tn.image = im
for n in nt.nodes:
    n.select = False
tn.select = True
nt.nodes.active = tn
s = bpy.context.scene
s.render.engine, s.cycles.device, s.cycles.samples = "CYCLES", "CPU", 4
hi.select_set(True)
lo.select_set(True)
bpy.context.view_layer.objects.active = lo
bpy.ops.object.bake(type="NORMAL", use_selected_to_active=True, cage_extrusion=.012, max_ray_distance=.03, normal_space="TANGENT", margin=8)
p = np.empty(TS * TS * 4, np.float32)
im.pixels.foreach_get(p)
p = p.reshape(TS, TS, 4)
im.filepath_raw, im.file_format = D + "/normal.png", "PNG"
im.save()
nm = nt.nodes.new("ShaderNodeNormalMap")
bsdf = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"][0]
nt.links.new(tn.outputs[0], nm.inputs["Color"])
nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
bpy.data.objects.remove(hi)
lo.select_set(True)
bpy.ops.export_scene.gltf(filepath=D + "/master.glb", export_format="GLB", use_selection=True, export_image_format="AUTO")
print(f"RESULT mean normal {p[..., :3].mean((0, 1)).round(3).tolist()}, steep texels {float((p[..., 2] < .6).mean()):.4f}")
