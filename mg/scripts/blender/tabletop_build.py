"""Blender: build the Tabletop pilot from the selected face-study master.

    Blender --background --python tabletop_build.py -- <master.glb> <export_dir>
        [--height-mm 32] [--base-mm 25] [--target 39500] [--max 40000] [--earth-step 0.9] [--sink-mm 0.2]
        [--base-tex plain|rich] [--centre feet|torso|ground] [--base-mm 60x35 for an oval, long axis front to back] [--name paladin] [--face x,z,rx,rz] [--head x,y,z] [--head-r 0.26] [--head-zmin 0.66]

Character values (all in the master's Blender frame, Z up, figure faces -Y; mg derives them from the landmarks,
the defaults are the paladin's): --name prefixes every output and object; --face is the face ellipse (x, z centre
and radii) protected at weight 1 on the front half; --head is the head centre, --head-r the radius of the 0.5 head
protection and --head-zmin the height below which nothing is head.

1. Imports the master, welds coincident vertices (lossless: UVs stay per loop, so seams survive) and saves
   <name>-master.blend, packed, untouched otherwise.
2. On a duplicate: scales feet-to-crown to --height-mm, soles on the base top (z = 4 mm, base.py's G), the midpoint of
   the two foot clusters on the base centre (--centre torso: the torso, as far as the feet stay on the base).
   Mesh is one connected part: no debris removed.
3. Vertex group "protect" (1 = keep; Decimate with invert_vertex_group, verified by decimate_weight_test.py): the face
   (eyes, lids, lips, jaw) at 1.0, the rest of the head with ears and hairline at 0.5, falling off to 0 below the neck.
4. A 25 mm round base from basekit.py (copied from army-miniatures blender/pipeline/base.py) (rim() and earth(), levelled under the footprints),
   one small "base" material with its own 128 px texture (the figure atlas has no free space). --base-tex rich
   (blender round 01) paints three earth tones with dry ochre highlights, moss patches and grey pebbles instead of
   the plain brown noise; texture only, no extra triangles.
5. Decimate collapse on the figure so figure + base hits --target; enforces --max.
6. Joins figure and base into one object (two primitives), scales mm -> m, exports selected only:
   <name>-tabletop.glb (Y up, front +Z, base centre at origin, base bottom at y = 0), <name>-tabletop.blend,
   build.json (transform, counts, timings).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
master, outd = argv[0], Path(argv[1])
opt = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
HEIGHT, TARGET, MAX = opt("--height-mm", 32.0), opt("--target", 39500), opt("--max", 40000)
BASE = [float(v) for v in opt("--base-mm", "25").split("x")]   # one number: round; LENxWID: oval, length front to back
BASE = BASE[0] if len(BASE) == 1 else BASE
RXB, RYB = (BASE[1] / 2, BASE[0] / 2) if isinstance(BASE, list) else (BASE / 2, BASE / 2)   # half sizes along x and y
STEP = opt("--earth-step", 0.9)
BASE_TEX = opt("--base-tex", "plain")
NAME = opt("--name", "paladin")
_f = lambda k, d: [float(v) for v in opt(k, d).split(",")]
FACE_E = _f("--face", "-0.055,0.765,0.085,0.095")
HEAD_C = _f("--head", "-0.06,0.0865,0.80")
HEAD_R = opt("--head-r", 0.26)
HEAD_ZMIN = opt("--head-zmin", 0.66)
SINK = opt("--sink-mm", 0.2)  # soles this far below the earth top: the coarse earth dips up to 0.35 mm under them
CENTRE = opt("--centre", "feet")
SCENIC = _f("--scenic", "0,0,0") if "--scenic" in argv else None  # master x, y, radius: the figure carries its own base
assert CENTRE in ("feet", "torso", "ground"), CENTRE
outd.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = {"master": master, "height_mm": HEIGHT, "base_mm": BASE, "target_tris": TARGET, "max_tris": MAX,
       "pilot_label": "unit size unknown: 32 mm feet-to-crown on a 25 mm round base (task 03 default)"}

# ---------- 1. master ----------
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=master)
src = [o for o in bpy.context.scene.objects if o.type == "MESH"]
assert len(src) == 1, src
hi = src[0]
hi.name = f"{NAME}_high"
bpy.context.view_layer.objects.active = hi
bpy.ops.object.select_all(action="DESELECT")
hi.select_set(True)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
bm = bmesh.new()
bm.from_mesh(hi.data)
v_before = len(bm.verts)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
bm.to_mesh(hi.data)
bm.free()
log["master_verts_imported"], log["master_verts_welded"] = v_before, len(hi.data.vertices)
log["master_tris"] = sum(len(p.vertices) - 2 for p in hi.data.polygons)
for p in hi.data.polygons:
    p.use_smooth = True
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(outd / f"{NAME}-master.blend"), compress=True)

# ---------- 2. duplicate, scale to mm, place on base ----------
lo = hi.copy()
lo.data = hi.data.copy()
lo.name = f"{NAME}_figure"
bpy.context.scene.collection.objects.link(lo)
hi.hide_set(True)
hi.hide_render = True
co = np.array([v.co for v in lo.data.vertices])
zmin, zmax = co[:, 2].min(), co[:, 2].max()
k = HEIGHT / (zmax - zmin)
low = co[co[:, 2] < zmin + 0.02]
# two foot clusters along x (planted foot, trailing foot): split at the widest gap
xs = np.sort(low[:, 0])
cut = xs[np.argmax(np.diff(xs))] + 1e-6
feet = [low[low[:, 0] <= cut], low[low[:, 0] > cut]]
centres = [f[:, :2].mean(0) for f in feet]
mid = (centres[0] + centres[1]) / 2
if CENTRE == "torso":  # wide stances: torso (45 to 75 % of the height; the median ignores arms) over the base centre,
    body = co[(co[:, 2] > zmin + 0.45 * (zmax - zmin)) & (co[:, 2] < zmin + 0.75 * (zmax - zmin))]
    torso, soles = np.median(body[:, :2], axis=0), co[co[:, 2] < zmin + 0.5 / k][:, :2]
    for back in np.linspace(0, 1, 201):  # moved back towards the feet only until every sole is on the flat top
        mid = torso * (1 - back) + back * (centres[0] + centres[1]) / 2
        reach = float(np.linalg.norm((soles - mid) * k, axis=1).max())
        if reach <= min(RXB, RYB) - 0.75:
            break
    log["centring"] = {"torso_offset_mm": ((torso - mid) * k).round(2).tolist(), "foot_max_radius_mm": round(reach, 2)}
if CENTRE == "ground":  # many feet (a mount): every patch touching the ground is a footprint, their bounds' centre the base's
    cell = np.floor(low[:, :2] / 0.03).astype(int)
    todo, feet = {tuple(c) for c in cell}, []
    while todo:
        grp, stack = set(), [todo.pop()]
        while stack:
            c = stack.pop()
            grp.add(c)
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                n = (c[0] + d[0], c[1] + d[1])
                if n in todo:
                    todo.remove(n)
                    stack.append(n)
        feet.append(low[[tuple(c) in grp for c in cell]])
    mid = (low[:, :2].min(0) + low[:, :2].max(0)) / 2
    edge = float(np.hypot((low[:, 0] - mid[0]) * k / (RXB - 0.75), (low[:, 1] - mid[1]) * k / (RYB - 0.75)).max())
    assert edge <= 1, f"the feet reach {edge:.2f} of the way to the base's edge and beyond"
    log["centring"] = {"ground_patches": len(feet), "feet_reach_of_base_top": round(edge, 3)}
G = 4.0
if SCENIC:  # its own round base: diameter --base-mm, centred, bottom at z = 0; --height-mm is not applied
    k, mid, G, SINK = 2 * RXB / (2 * SCENIC[2]), np.array(SCENIC[:2]), 0.0, 0.0
    log["scenic_base"] = {"centre_master": SCENIC[:2], "r_master": SCENIC[2],
                          "figure_height_mm": round(float((zmax - zmin) * k), 2), "note": "scaled by the base diameter"}
off = np.array([-mid[0], -mid[1], -zmin])
mw = np.array([[k, 0, 0, off[0] * k], [0, k, 0, off[1] * k], [0, 0, k, off[2] * k + G - SINK], [0, 0, 0, 1]])
from mathutils import Matrix  # noqa: E402
lo.data.transform(Matrix(mw.tolist()))
log["transform_master_to_mm"] = {"scale": k, "offset_before_scale": off.tolist(), "z_add_mm": G - SINK, "sink_mm": SINK,
                                 "note": "mm = (blender_master_xyz + offset) * scale, then z += 4; GLB metres = mm / 1000"}
footprints = []
for f in feet:
    fm = (f + off) * k
    c = fm[:, :2].mean(0)
    r = float(np.percentile(np.linalg.norm(fm[:, :2] - c, axis=1), 90)) + 0.6
    footprints.append(("disc", float(c[0]), float(c[1]), r))
log["footprints_mm"] = footprints

# ---------- 3. protect group ----------
FACE = np.array(FACE_E[:2])                # master blender x, z of the face centre
FR = FACE_E[2:]                            # face ellipse radii (x, z)
HEAD = np.array(HEAD_C)                    # head centre
vg = lo.vertex_groups.new(name="protect")
w_all = []
for v, p in zip(lo.data.vertices, co):
    fx = ((p[0] - FACE[0]) / FR[0]) ** 2 + ((p[2] - FACE[1]) / FR[1]) ** 2
    face = 1.0 if (fx < 1 and p[1] < HEAD[1]) else 0.0      # front half only
    dh = np.linalg.norm(p - HEAD)
    head = 0.5 * float(np.clip((HEAD_R - dh) / 0.06, 0, 1)) if p[2] > HEAD_ZMIN else 0.0   # ears reach ~0.24 from centre
    w = max(face, head)
    w_all.append(w)
    if w > 0:
        vg.add([v.index], w, "REPLACE")
w_all = np.array(w_all)
log["protect_vertices"] = {"face_1.0": int((w_all >= 0.999).sum()), "head_partial": int(((w_all > 0) & (w_all < 0.999)).sum())}

# ---------- 4. base ----------
if SCENIC:
    footprints = []
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import basekit as B  # noqa: E402
B.configure(size=BASE)
new_obj = B.new_obj
B.FOOTPRINTS[:] = footprints
rim = B.rim()
earth = new_obj("earth", *B.earth(STEP))
for o in (rim, earth):
    bpy.context.view_layer.objects.active = o
    for m in o.modifiers:
        bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.object.select_all(action="DESELECT")
rim.select_set(True)
earth.select_set(True)
bpy.context.view_layer.objects.active = earth
bpy.ops.object.join()
base = earth
base.name = f"{NAME}_base"
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
# base texture: 128 px; left 16 px column = rim black, rest = earth (two-octave value noise around a brown)
rng = np.random.default_rng(3)
n = sum(np.kron(rng.random((128 // s, 128 // s)), np.ones((s, s))) * a for s, a in ((16, 0.5), (4, 0.3), (1, 0.2)))
earth_rgb = np.array([0.30, 0.22, 0.15]) * (0.75 + 0.5 * n[..., None])
if BASE_TEX == "rich":  # colours chosen in linear light, encoded to sRGB at the end; 128 px over the 25 mm top = about 5 texels per mm
    def smooth_noise(sz, seed):
        r = np.random.default_rng(seed).random((128 // sz + 2, 128 // sz + 2))
        x = np.arange(128) / sz
        i, f = x.astype(int), x - x.astype(int)
        f = f * f * (3 - 2 * f)
        row = r[:, i] * (1 - f) + r[:, i + 1] * f
        return row[i].T.T * (1 - f[:, None]) + row[i + 1] * f[:, None]
    big = smooth_noise(32, 11) * 0.6 + smooth_noise(12, 12) * 0.4
    fine = smooth_noise(3, 13) * 0.6 + rng.random((128, 128)) * 0.4
    loam, mid, ochre = np.array([0.10, 0.065, 0.040]), np.array([0.20, 0.135, 0.075]), np.array([0.42, 0.32, 0.19])
    t = np.clip(big * 0.8 + fine * 0.35 - 0.15, 0, 1)[..., None]
    earth_rgb = np.where(t < 0.5, loam + (mid - loam) * (t / 0.5), mid + (ochre - mid) * ((t - 0.5) / 0.5))
    moss = np.clip((smooth_noise(16, 14) - 0.68) * 6, 0, 1)[..., None] * np.clip(fine * 1.6 - 0.3, 0, 1)[..., None]
    earth_rgb = earth_rgb * (1 - 0.8 * moss) + np.array([0.09, 0.12, 0.035]) * 0.8 * moss
    for _ in range(26):  # pebbles: 1-2 px grey dots with a lighter top-left texel
        y, x = rng.integers(20, 120), rng.integers(22, 122)
        g = rng.uniform(0.18, 0.32)
        earth_rgb[y:y + 2, x:x + 2] = g
        earth_rgb[y, x] = g * 1.5
    earth_rgb = np.clip(earth_rgb, 0, 1) ** (1 / 2.2)  # chosen in linear light; the 8-bit image stores sRGB
img_px = np.concatenate([earth_rgb, np.ones((128, 128, 1))], 2)
img_px[:, :16, :3] = 0.025
im = bpy.data.images.new(f"{NAME}_base_basecolor", 128, 128, alpha=False)
im.pixels.foreach_set(img_px[::-1].astype(np.float32).ravel())  # Blender rows start at the bottom
im.file_format = "PNG"
im.pack()
mat = bpy.data.materials.new("base")
mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 0.9
tn = mat.node_tree.nodes.new("ShaderNodeTexImage")
tn.image = im
mat.node_tree.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
base.data.materials.clear()
base.data.materials.append(mat)
uvl = base.data.uv_layers.new(name="UVMap") if not base.data.uv_layers else base.data.uv_layers[0]
R = max(RXB, RYB)                          # one scale both ways, so the earth pattern is not stretched on an oval
for poly in base.data.polygons:
    top = poly.center.z > 3.0 and poly.normal.z > 0.5 and math.hypot(poly.center.x / (RXB - 0.8), poly.center.y / (RYB - 0.8)) < 1
    for li in poly.loop_indices:
        p = base.data.vertices[base.data.loops[li].vertex_index].co
        uvl.data[li].uv = ((0.15 + 0.8 * (p.x + R) / (2 * R)), (0.05 + 0.9 * (p.y + R) / (2 * R))) if top else (0.06, 0.5)
base_tris = sum(len(p.vertices) - 2 for p in base.data.polygons)
if SCENIC:  # the figure mesh holds the base: drop the kit base
    bpy.data.objects.remove(base, do_unlink=True)
    base, base_tris = None, 0
log["base_tris"] = base_tris
log["base_tex"] = BASE_TEX
log["base_source"] = ("the footage's own base, part of the figure mesh" if SCENIC else
                      "army-miniatures blender/pipeline/base.py rim() + earth(step) with footprint levelling; slab, rocks, tufts off")

# ---------- 5. decimate ----------
fig_target = TARGET - base_tris
m = lo.modifiers.new("decimate", "DECIMATE")
m.decimate_type = "COLLAPSE"
m.use_collapse_triangulate = True
m.vertex_group = "protect"
m.invert_vertex_group = True
m.vertex_group_factor = 1.0
dg = bpy.context.evaluated_depsgraph_get()


def tris_at(r):
    m.ratio = r
    dg.update()
    ev = lo.evaluated_get(dg)
    me = ev.to_mesh()
    t = sum(len(p.vertices) - 2 for p in me.polygons)
    ev.to_mesh_clear()
    return t


r = fig_target / log["master_tris"]
hist = []
for _ in range(6):
    t = tris_at(r)
    hist.append((r, t))
    if fig_target - 150 <= t <= fig_target:
        break
    r *= fig_target / t * (0.998 if t > fig_target else 1.0)
log["decimate_search"] = hist
bpy.context.view_layer.objects.active = lo
bpy.ops.object.select_all(action="DESELECT")
lo.select_set(True)
bpy.ops.object.modifier_apply(modifier="decimate")
fig_tris = sum(len(p.vertices) - 2 for p in lo.data.polygons)
log["figure_tris"] = fig_tris
# face density check: triangles whose centre is in the protect face region, before and after
lo.data.calc_loop_triangles()


def face_tris(me, inv):
    c = 0
    for p in me.polygons:
        q = inv @ p.center
        if ((q.x - FACE[0]) / FR[0]) ** 2 + ((q.z - FACE[1]) / FR[1]) ** 2 < 1 and q.y < HEAD[1]:
            c += len(p.vertices) - 2
    return c


inv = Matrix(np.linalg.inv(mw).tolist())
log["face_region_tris"] = {"master": face_tris(hi.data, Matrix.Identity(4)), "export": face_tris(lo.data, inv)}

# ---------- 6. join, metres, export ----------
bpy.ops.object.select_all(action="DESELECT")
lo.select_set(True)
bpy.context.view_layer.objects.active = lo
if base is not None:
    base.select_set(True)
    bpy.ops.object.join()
fig = lo
fig.name = f"{NAME}_tabletop"
fig.vertex_groups.clear()
fig.scale = (0.001, 0.001, 0.001)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
bpy.ops.object.shade_smooth()
if fig.data.has_custom_normals:
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
total = sum(len(p.vertices) - 2 for p in fig.data.polygons)
log["total_tris_blender"] = total
assert total <= MAX, f"{total} triangles over {MAX}"
co = np.array([v.co for v in fig.data.vertices])
log["bounds_blender_m"] = [co.min(0).tolist(), co.max(0).tolist()]
glb = outd / f"{NAME}-tabletop.glb"
bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", use_selection=True, export_yup=True,
                          export_apply=True, export_image_format="AUTO", export_cameras=False, export_lights=False,
                          export_extras=False, export_tangents=False, export_normals=True, export_texcoords=True,
                          export_materials="EXPORT", export_draco_mesh_compression_enable=False)
bpy.ops.wm.save_as_mainfile(filepath=str(outd / f"{NAME}-tabletop.blend"), compress=True)
log["glb_bytes"] = os.path.getsize(glb)
log["seconds"] = round(time.time() - t0, 1)
json.dump(log, open(outd / "build.json", "w"), indent=1, default=float)
print("BUILD", json.dumps({k: log[k] for k in ("figure_tris", "base_tris", "total_tris_blender", "glb_bytes",
                                                "face_region_tris", "seconds")}, default=float))
