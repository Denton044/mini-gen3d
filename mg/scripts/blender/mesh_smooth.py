"""Blender: weld a generated GLB and smooth away voxel stair-stepping, keeping the face, UVs and texture.

    Blender -b --python mesh_smooth.py -- <in.glb> <out.glb> [--lambda 0.5] [--iter 6] [--face cx,cy,cz,rx,ry,rz]
        [--face-keep 1.0] [--texture basecolor.png]

- Welds coincident vertices (1e-6; UVs live on loops, so seams keep their UVs) so smoothing cannot tear the mesh.
- Laplacian Smooth modifier (volume preserving, normalized) weighted by a vertex group: 1 everywhere, falling to
  1 - --face-keep inside the face ellipsoid (glTF coordinates, Y up, front +Z; smooth falloff to 1.5x the radii).
- Shade smooth, no custom normals; export GLB (Y up). --texture swaps the base-colour image like swap_texture.py.
Prints vertex/triangle counts and the mean/max vertex displacement in glTF units.
"""
import sys

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


lam = float(opt("--lambda", "0.5"))
iters = int(opt("--iter", "6"))
fc = [float(v) for v in opt("--face", "-0.03,0.79,0.02,0.085,0.10,0.07").split(",")]
keep = float(opt("--face-keep", "1.0"))
tex = opt("--texture")

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
ob = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
bpy.context.view_layer.objects.active = ob
me = ob.data
bm = bmesh.new()
bm.from_mesh(me)
nv0 = len(bm.verts)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
bm.to_mesh(me)
bm.free()
print("weld", nv0, "->", len(me.vertices))

mw = ob.matrix_world
before = [mw @ v.co for v in me.vertices]
# face ellipsoid in Blender world coords: glTF (x, y, z) -> Blender (x, -z, y)
c = Vector((fc[0], -fc[2], fc[1]))
r = Vector((fc[3], fc[5], fc[4]))
vg = ob.vertex_groups.new(name="smooth")
for v, p in zip(me.vertices, before):
    d = (((p.x - c.x) / r.x) ** 2 + ((p.y - c.y) / r.y) ** 2 + ((p.z - c.z) / r.z) ** 2) ** 0.5
    t = min(max((d - 1.0) / 0.5, 0.0), 1.0)  # 0 inside, 1 beyond 1.5x radii
    s = t * t * (3 - 2 * t)
    vg.add([v.index], 1.0 - keep * (1.0 - s), "REPLACE")

mod = ob.modifiers.new("lap", "LAPLACIANSMOOTH")
mod.lambda_factor = lam
mod.iterations = iters
mod.use_volume_preserve = True
mod.use_normalized = True
mod.vertex_group = "smooth"
bpy.ops.object.modifier_apply(modifier="lap")
for p in me.polygons:
    p.use_smooth = True
if hasattr(me, "has_custom_normals") and me.has_custom_normals:
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
after = [mw @ v.co for v in me.vertices]
disp = [(a - b).length for a, b in zip(after, before)]
print(f"displacement mean {sum(disp) / len(disp):.5f} max {max(disp):.5f}")

if tex:
    img = bpy.data.images.load(tex)
    img.colorspace_settings.name = "sRGB"
    for m in bpy.data.materials:
        if m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    n.image = img
    img.pack()
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_image_format="AUTO", export_yup=True,
                          export_apply=False)
me.calc_loop_triangles()
print("wrote", dst, "verts", len(me.vertices), "tris", len(me.loop_triangles))
