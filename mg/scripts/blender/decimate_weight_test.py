"""Blender: which way does the Decimate (collapse) vertex-group weight work? Icosphere, weight 1 on x > 0, ratio 0.2.
    Blender --background --python decimate_weight_test.py -- <out.json>"""
import bpy, bmesh, json, sys
out = sys.argv[sys.argv.index("--") + 1]
res = {}
for invert in (False, True):
    for factor in (1.0, 10.0):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=6, radius=0.05)  # 5 cm, near the paladin head's scale
        ob = bpy.context.object
        vg = ob.vertex_groups.new(name="protect")
        vg.add([v.index for v in ob.data.vertices if v.co.x > 0], 1.0, "REPLACE")
        m = ob.modifiers.new("dec", "DECIMATE"); m.decimate_type = "COLLAPSE"; m.ratio = 0.2
        m.vertex_group = "protect"; m.invert_vertex_group = invert; m.vertex_group_factor = factor
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        pos = sum(1 for p in ev.polygons if p.center.x > 0); neg = sum(1 for p in ev.polygons if p.center.x <= 0)
        res[f"invert={invert} factor={factor}"] = {"faces_weight1_side": pos, "faces_weight0_side": neg}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
