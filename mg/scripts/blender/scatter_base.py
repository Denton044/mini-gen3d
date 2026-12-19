"""Scenic scatter on a Tabletop export's round base: soil, grit, chips, tufts (flock), strands (moss), rocks,
crystals and skulls, from a recipe (characters/<name>/base.json, schemas/base.schema.json).

    blender -b <name>-tabletop.blend --python-exit-code 1 --python scatter_base.py -- base.json outdir name [--preview]

The figure is untouched. The base's hidden flat top is replaced by a soil skin that follows it. Units: the export's
metres; the recipe's sizes are millimetres. One code path for preview and build: the preview renders exactly what
the build would export, it only skips the GLB and the .blend.

detail "capped": grit, chips, tufts and strands are rendered top-down into the ground texture; only skulls, rocks
and crystals are geometry, so the model stays under Tabletop's 40,000 triangle pilot cap (the script fails if not).
detail "full": every piece is geometry in lean shapes (8-triangle granules, 3-sided strands). A layer's own "as"
("geometry" or "paint") overrides the detail default.

Lessons kept from the sorceress (2026-12-18): bake on the CPU (Metal ran out of memory and left pieces black);
lean shapes from the start (20-triangle granules and bevelled curve strands cost 220k triangles for the same look);
smooth-shade granules (flat shading triples the vertex count); one swatch colour per piece instead of unwrapping.
"""
import json
import math
import os
import random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, kdtree, noise
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
CFG = json.load(open(argv[0]))
OUT, NAME, PREVIEW = argv[1], argv[2], "--preview" in argv
MM = 0.001
R = random.Random(CFG.get("seed", 11))
FULL = CFG.get("detail", "capped") == "full"
EXP = CFG.get("export", {})
MAX_TRIS = EXP.get("max_tris", None if FULL else 40000)
SMALL = ("grit", "chips", "tufts", "strands")
sc = bpy.context.scene
D = bpy.data.objects


def lin(h):
    """'#rrggbb' (sRGB) to linear floats."""
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def srgb(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)


# ---------------------------------------------------------------- the export: figure, base, feet
obj = D.get(f"{NAME}_tabletop")
if obj is None:
    raise SystemExit(f"no object {NAME}_tabletop in this file")
me = obj.data
names = [m.name for m in me.materials]
if "base" not in names:
    raise SystemExit("this export has no synthetic base (material 'base'): a recording's own scenic base cannot be re-covered")
bi = names.index("base")
co = np.array([v.co for v in me.vertices])
isb = np.zeros(len(co), bool)
for p in me.polygons:
    if p.material_index == bi:
        isb[list(p.vertices)] = True
bco = co[isb]
if abs(np.abs(bco[:, 0]).max() - np.abs(bco[:, 1]).max()) > 0.02 * np.abs(bco[:, :2]).max():
    raise SystemExit("oval base: only round bases are supported")
ztop = bco[:, 2].max()
top = [p for p in me.polygons if p.material_index == bi and p.normal.z > 0.9 and min(co[i][2] for i in p.vertices) > ztop - 0.5 * MM]
RE = max(np.hypot(co[i][0], co[i][1]) for p in top for i in p.vertices)   # radius of the earth top
bvh = BVHTree.FromPolygons([Vector(c) for c in co], [tuple(p.vertices) for p in top])
ROUT, RG = RE, RE - 0.5 * MM          # soil skin radius, scatter radius
H = co[:, 2].max()
S = 2 * RE / 0.030                                # size factor against the 32 mm base the defaults were tuned on
fz = co[~isb]
fz = fz[fz[:, 2] < ztop + 1.2 * MM]
kd = kdtree.KDTree(max(len(fz), 1))
for i, c in enumerate(fz):
    kd.insert((c[0], c[1], 0), i)
kd.balance()
print(f"BASE ztop {ztop / MM:.2f} mm, earth radius {RE / MM:.2f} mm, foot vertices {len(fz)}")


def foot_d(x, y):
    return kd.find((x, y, 0))[2] if len(fz) else 1.0


def base_z(x, y):
    h = bvh.ray_cast(Vector((x, y, ztop + MM)), Vector((0, 0, -1)))
    return h[0].z if h[0] is not None else ztop - 0.15 * MM


RELIEF = CFG.get("soil", {}).get("relief_mm", 0.55)


def ground_z(x, y):
    r = math.hypot(x, y)
    edge = max(0.0, min(1.0, (RG - r) / MM))
    ft = min(1.0, foot_d(x, y) / (1.2 * MM))
    n = noise.fractal(Vector((x, y, 0)) * 900, 1.0, 2.0, 4) * 0.5 + 0.5
    lift = 0.1 * MM * max(0.0, min(1.0, (ROUT - r) / (0.3 * MM)))   # the skin's edge sits on the old surface: no lip, no gap
    return base_z(x, y) + lift + (0.08 + RELIEF * n) * MM * edge * (0.25 + 0.75 * ft)


def spot(margin, rmax=None, tries=200):
    rmax = RG - margin if rmax is None else rmax
    for _ in range(tries):
        a = R.uniform(0, 2 * math.pi)
        r = rmax * math.sqrt(R.random())
        x, y = r * math.cos(a), r * math.sin(a)
        if foot_d(x, y) > margin:
            return x, y
    return None


placed = []


def big_spot(size, margin):
    for _ in range(300):
        s = spot(margin, RG - size * 0.9)
        if s and all(math.hypot(s[0] - p[0], s[1] - p[1]) > size + ps + 0.3 * MM for p, ps in placed):
            placed.append((s, size))
            return s
    return None


# ---------------------------------------------------------------- materials
def mat(name, col, rough=0.9, **kw):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    for k, v in kw.items():
        b.inputs[k].default_value = v
    return m


def ramp_mat(name, cols):
    """A colour per piece from a ramp: only for layers painted into the ground texture."""
    m = mat(name, cols[0], 1.0)
    if len(cols) > 1:
        nt = m.node_tree
        gi, rp = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeValToRGB")
        e = rp.color_ramp.elements
        e[0].color, e[1].color = (*cols[0], 1), (*cols[-1], 1)
        for i, c in enumerate(cols[1:-1]):
            e.new((i + 1) / (len(cols) - 1)).color = (*c, 1)
        nt.links.new(gi.outputs["Random Per Island"], rp.inputs["Fac"])
        nt.links.new(rp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


gm = mat("ground", (0.1, 0.1, 0.1), 0.85)
tx = gm.node_tree.nodes.new("ShaderNodeTexImage")
gm.node_tree.links.new(tx.outputs["Color"], gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
UVN = me.uv_layers[0].name
BANDS = {}                                         # layer name -> (band index, colours) for swatch-coloured geometry


def band_u(k):
    return ((k * 24 + 12) if k < 5 else (896 + (k - 5) * 24 + 12)) / 1024


def link(o):
    sc.collection.objects.link(o)
    return o


def finish(nb, name, cols, smooth, geometry):
    """bmesh with a per-face swatch position 't' -> object. Geometry layers read their colour from the atlas band;
    painted layers get a ramp material and are only rendered into the ground capture."""
    tl = nb.faces.layers.float["t"]
    m2 = bpy.data.meshes.new(name)
    if geometry:
        if len(BANDS) >= 10:
            raise SystemExit("more than 10 swatch-coloured geometry layers: merge some or paint them")
        BANDS[name] = (len(BANDS), cols)
        uv, u = nb.loops.layers.uv.new(UVN), band_u(BANDS[name][0])
        for f in nb.faces:
            for l in f.loops:
                l[uv].uv = (u, 0.27 + 0.7 * f[tl])
    nb.normal_update()
    nb.to_mesh(m2)
    nb.free()
    m2.materials.append(gm if geometry else ramp_mat(name, cols))
    for p in m2.polygons:
        p.use_smooth = smooth
    o = link(bpy.data.objects.new(name, m2))
    o["geometry"] = geometry
    return o


def new_bm():
    nb = bmesh.new()
    nb.faces.layers.float.new("t")
    return nb


OCT = [Vector(v) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
OCF = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]


def rot():
    return Euler((R.uniform(0, 6.3), R.uniform(0, 6.3), R.uniform(0, 6.3))).to_matrix()


def granule(nb, c, r, t):
    """8 triangles."""
    M = rot()
    vs = [nb.verts.new(c + M @ (d * r * R.uniform(0.85, 1.3))) for d in OCT]
    tl = nb.faces.layers.float["t"]
    for f in OCF:
        nb.faces.new([vs[i] for i in f])[tl] = t


def lump(nb, c, size, squash, t, jitter=0.3):
    """20 triangles: a jittered icosahedron."""
    g = bmesh.ops.create_icosphere(nb, subdivisions=1, radius=1.0)
    M = Matrix.Translation(c) @ rot().to_4x4() @ Matrix.Diagonal((size * squash[0], size * squash[1], size * squash[2], 1))
    for v in g["verts"]:
        v.co = M @ (v.co * (1 + R.uniform(-jitter, jitter)))
    tl = nb.faces.layers.float["t"]
    for f in {f for v in g["verts"] for f in v.link_faces}:
        f[tl] = t


def tube(nb, pts, radius, t):
    """A tapered 3-sided strand, 6 triangles a segment."""
    tl, rings = nb.faces.layers.float["t"], []
    for i, p in enumerate(pts):
        tg = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        n1 = tg.cross(Vector((0, 0, 1)))
        n1 = n1.normalized() if n1.length > 1e-6 else Vector((1, 0, 0))
        n2 = tg.cross(n1)
        rr = radius * (0.45 + 0.55 * math.sin(math.pi * min(1.0, 0.15 + 0.85 * i / (len(pts) - 1))))
        rings.append([nb.verts.new(p + rr * (math.cos(a) * n1 + math.sin(a) * n2)) for a in (0, 2.094, 4.189)])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(3):
            nb.faces.new([r0[k], r0[(k + 1) % 3], r1[(k + 1) % 3]])[tl] = t
            nb.faces.new([r0[k], r1[(k + 1) % 3], r1[k]])[tl] = t


def chaikin(pts):
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        out += [a.lerp(b, 0.25), a.lerp(b, 0.75)]
    return out + [pts[-1]]


def U(layer, key, default):
    lo, hi = layer.get(key, default)
    return R.uniform(lo, hi)


# ---------------------------------------------------------------- skulls
def sph(r, loc, scl, seg=24):
    b = bmesh.new()
    bmesh.ops.create_uvsphere(b, u_segments=seg, v_segments=seg // 2, radius=r)
    for v in b.verts:
        v.co = Vector((v.co.x * scl[0], v.co.y * scl[1], v.co.z * scl[2])) + Vector(loc)
    d = bpy.data.meshes.new("s")
    b.to_mesh(d)
    b.free()
    return link(bpy.data.objects.new("s", d))


def make_skull(bone):
    """Unit skull: cranium radius about 1, face towards -Y. Boolean of spheres; fine at 2 to 3 mm."""
    c = sph(1.0, (0, 0.1, 0.1), (0.82, 1.0, 0.85))
    add = [sph(1.0, (0, -0.52, -0.5), (0.6, 0.55, 0.62)), sph(1.0, (0, -0.62, -0.38), (0.7, 0.25, 0.17))]   # jaw, cheekbones
    cut = [sph(0.29, (0.31, -0.9, -0.2), (1, 1.3, 0.95)), sph(0.29, (-0.31, -0.9, -0.2), (1, 1.3, 0.95)),   # eye sockets
           sph(0.15, (0, -1.07, -0.6), (0.9, 1.2, 1.4)),                                                    # nose
           sph(0.3, (0.82, -0.25, -0.35), (0.5, 1.3, 1)), sph(0.3, (-0.82, -0.25, -0.35), (0.5, 1.3, 1))]   # temples
    cut += [sph(0.035, (i * 0.14, -1.0, -0.98), (1, 3, 5), 8) for i in range(-2, 3)]                        # tooth gaps
    for o, op in [(a, "UNION") for a in add] + [(a, "DIFFERENCE") for a in cut]:
        md = c.modifiers.new("b", "BOOLEAN")
        md.object, md.operation, md.solver = o, op, "EXACT"
    d = bpy.data.meshes.new_from_object(c.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    for o in add + cut + [c]:
        bpy.data.objects.remove(o)
    d.materials.clear()
    d.materials.append(bone)
    for p in d.polygons:
        p.use_smooth = True
    return d


# ---------------------------------------------------------------- layers: big pieces first, they claim their spots
layers = CFG["scatter"]
for i, L in enumerate(layers):
    L.setdefault("name", f"{L['kind']}{i}")
order = [L for L in layers if L["kind"] not in SMALL] + [L for L in layers if L["kind"] in SMALL]
objs, skull_hi, crystals, stats = [], [], [], {}
for L in order:
    kind, name = L["kind"], L["name"]
    cols = [lin(c) for c in L.get("colors", ["#808080"])]
    geometry = kind not in SMALL or L.get("as", "geometry" if FULL else "paint") == "geometry"
    if kind == "skulls":
        bone = mat(name + "_bone", cols[0], 0.8)
        nt = bone.node_tree
        gp, rp = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeValToRGB")
        rp.color_ramp.elements[0].position, rp.color_ramp.elements[1].position = 0.40, 0.5
        rp.color_ramp.elements[0].color = (*(np.array(cols[0]) * 0.12), 1)
        rp.color_ramp.elements[1].color = (*cols[0], 1)
        nt.links.new(gp.outputs["Pointiness"], rp.inputs["Fac"])
        nt.links.new(rp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        sm = make_skull(bone)
        sm.calc_loop_triangles()
        sm["tris"] = L.get("tris", 500 if FULL else 200)
        sm["full"] = len(sm.loop_triangles)
        for k in range(L.get("count", 5)):
            rad = U(L, "size_mm", [2.0, 2.5]) / 2 * MM * S
            sink = U(L, "sink", [0.1, 0.3])
            s = big_spot(rad, 1.6 * MM)
            if not s:
                continue
            o = link(bpy.data.objects.new(f"{name}_{k}", sm))
            o.scale = (rad,) * 3
            o.rotation_euler = (R.uniform(-1.2, -0.2), R.uniform(-0.6, 0.6), R.uniform(-1.4, 1.4))   # face up and to the front
            o.location = (s[0], s[1], ground_z(*s) + rad * (0.8 - 1.4 * sink))
            skull_hi.append(o)
        continue
    nb = new_bm()
    if kind in ("rocks", "crystals"):
        dflt = {"rocks": ([0.7, 1.3], (1, 0.8, 0.65), 0.25), "crystals": ([0.8, 1.6], (1.2, 0.7, 0.6), 0.2)}[kind]
        for _ in range(L.get("count", 10)):
            sz = U(L, "size_mm", dflt[0]) * MM * S
            s = big_spot(sz, 1.3 * MM)
            if s:
                lump(nb, Vector((s[0], s[1], ground_z(*s) + sz * dflt[2])), sz, L.get("squash", dflt[1]), R.random(),
                     0.3 if kind == "rocks" else 0.35)
    elif kind == "grit":
        for _ in range(L.get("count", 1000)):
            s = spot(0.35 * MM)
            if s:
                granule(nb, Vector((s[0], s[1], ground_z(*s) + R.uniform(-0.05, 0.15) * MM)), U(L, "size_mm", [0.14, 0.34]) * MM, R.random())
    elif kind == "chips":
        for _ in range(L.get("count", 40)):
            s = spot(0.8 * MM)
            if s:
                lump(nb, Vector((s[0], s[1], ground_z(*s) + 0.15 * MM)), U(L, "size_mm", [0.45, 0.85]) * MM,
                     L.get("squash", (1.3, 0.8, 0.5)), R.random())
    elif kind == "tufts":
        for _ in range(L.get("count", 200)):
            s = spot(0.55 * MM)
            if not s or any(math.hypot(s[0] - p[0], s[1] - p[1]) < ps * 0.95 for p, ps in placed):
                continue
            cr, gz = U(L, "radius_mm", [0.35, 0.8]) * MM, ground_z(*s)
            for _ in range(int(U(L, "granules", [14, 30]))):
                a, r = R.uniform(0, 6.3), cr * math.sqrt(R.random())
                granule(nb, Vector((s[0] + r * math.cos(a), s[1] + r * math.sin(a), gz + R.uniform(0.1, 0.6) * MM)),
                        U(L, "granule_mm", [0.07, 0.15]) * MM, R.random())
    elif kind == "strands":
        for _ in range(L.get("count", 45)):
            s = spot(0.5 * MM, RG - 1.5 * MM)
            if not s:
                continue
            gz = ground_z(*s)
            for _ in range(int(U(L, "per_clump", [4, 9]))):
                a, ln = R.uniform(0, 6.3), U(L, "length_mm", [0.7, 1.9]) * MM
                p = Vector((s[0] + R.uniform(-.3, .3) * MM, s[1] + R.uniform(-.3, .3) * MM, 0))
                arch, pts = R.uniform(0.3, 1), []
                for k in range(5):
                    pts.append(Vector((p.x, p.y, gz + (0.2 + 0.7 * math.sin(k / 4 * math.pi) * arch) * MM)))
                    a += R.uniform(-0.7, 0.7)
                    p += Vector((math.cos(a), math.sin(a), 0)) * ln / 4
                tube(nb, chaikin(pts), L.get("thickness_mm", 0.1) / 2 * MM, R.random())
    else:
        raise SystemExit(f"unknown scatter kind {kind}")
    if kind == "crystals":
        nb.normal_update()
        m2 = bpy.data.meshes.new(name)
        nb.to_mesh(m2)
        nb.free()
        m2.materials.append(mat(name if name.startswith("crystal") else "crystal_" + name, cols[0], 0.12, IOR=1.5,
                                **{"Transmission Weight": L.get("transmission", 0.75)}))
        for p in m2.polygons:
            p.use_smooth = False
        o = link(bpy.data.objects.new(name, m2))
        o["geometry"] = True
        crystals.append(o)
    else:
        o = finish(nb, name, cols, kind in ("grit", "tufts", "strands"), geometry)
    objs.append(o)
    stats[name] = {"kind": kind, "as": "geometry" if o["geometry"] else "paint", "tris": len(o.data.polygons)}

# ---------------------------------------------------------------- soil: high-res for the capture
soilc = CFG.get("soil", {})
sd, sl = lin(soilc.get("dark", "#16120f")), lin(soilc.get("light", "#382b25"))
bm = bmesh.new()
bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=True, segments=96, radius=ROUT)
bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=5, use_grid_fill=True)
bmesh.ops.triangulate(bm, faces=bm.faces[:])
bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1)
for v in bm.verts:
    v.co.z = ground_z(v.co.x, v.co.y)
soil = mat("soil", sd, 0.95)
nt = soil.node_tree
nz = nt.nodes.new("ShaderNodeTexNoise")
nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 2500, 6
rp = nt.nodes.new("ShaderNodeValToRGB")
rp.color_ramp.elements[0].color, rp.color_ramp.elements[1].color = (*sd, 1), (*sl, 1)
tc = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
nt.links.new(nz.outputs["Fac"], rp.inputs["Fac"])
nt.links.new(rp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
bp = nt.nodes.new("ShaderNodeBump")
bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.6, 0.0002
nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
nt.links.new(bp.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
gd = bpy.data.meshes.new("soil_hi")
bm.to_mesh(gd)
bm.free()
gd.materials.append(soil)
for p in gd.polygons:
    p.use_smooth = True
soil_hi = link(bpy.data.objects.new("soil_hi", gd))

# ---------------------------------------------------------------- top-down capture of soil and painted layers
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"                           # Metal ran out of memory on the bakes and left pieces black
sc.cycles.samples, sc.cycles.use_denoising = 64, True
sc.view_settings.view_transform = "Standard"
painted = [o for o in objs if not o["geometry"]]
w = bpy.data.worlds.new("cap")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.7 if painted else 1.0
sun = link(bpy.data.objects.new("capsun", bpy.data.lights.new("capsun", "SUN")))
sun.data.energy, sun.data.angle, sun.rotation_euler = (1.0 if painted else 0.0), 0.3, (0.6, 0, 0.5)
obj.hide_render = True
for o in objs + skull_hi:
    o.hide_render = o not in painted
CS = 2 * ROUT * 1.02
cam = link(bpy.data.objects.new("capcam", bpy.data.cameras.new("capcam")))
cam.data.type, cam.data.ortho_scale, cam.location = "ORTHO", CS, (0, 0, H + 0.02)
cam.data.clip_start, cam.data.clip_end = 0.001, 1
sc.camera = cam
sc.render.resolution_x = sc.render.resolution_y = 768
sc.render.resolution_percentage = 100
sc.render.film_transparent = True
sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
sc.render.filepath = os.path.join(OUT, "ground-capture.png")
bpy.ops.render.render(write_still=True)
sc.render.film_transparent = False
sc.render.image_settings.color_mode = "RGB"
for o in objs + skull_hi:
    o.hide_render = False

# ---------------------------------------------------------------- skulls: low-poly copies, texture baked from the full ones
P = None
props = None
if skull_hi:
    pb = bmesh.new()
    for o in skull_hi:
        tmp = link(bpy.data.objects.new("tmp", o.data))
        md = tmp.modifiers.new("d", "DECIMATE")
        md.ratio = min(1.0, o.data["tris"] / o.data["full"])
        low = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        bpy.data.objects.remove(tmp)
        t = bmesh.new()
        t.from_mesh(low)
        bmesh.ops.triangulate(t, faces=t.faces[:])
        t.transform(o.matrix_world)
        t.to_mesh(low)
        t.free()
        for p in low.polygons:
            p.use_smooth = True
        pb.from_mesh(low)
        bpy.data.meshes.remove(low)
    pm = bpy.data.meshes.new("skulls_low")
    pb.to_mesh(pm)
    pb.free()
    pm.materials.append(gm)
    props = link(bpy.data.objects.new("skulls_low", pm))
    bpy.ops.object.select_all(action="DESELECT")
    props.select_set(True)
    bpy.context.view_layer.objects.active = props
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.01)
    bpy.ops.object.mode_set(mode="OBJECT")
    pm.uv_layers[0].name = UVN
    bimg = bpy.data.images.new("skull_bake", 1024, 256, alpha=False)
    tx.image = bimg
    gm.node_tree.nodes.active = tx
    sun.data.energy = 0.0
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    bpy.ops.object.select_all(action="DESELECT")
    for o in skull_hi:
        o.select_set(True)
    props.select_set(True)
    bpy.context.view_layer.objects.active = props
    bk = sc.render.bake
    bk.use_selected_to_active, bk.cage_extrusion, bk.max_ray_distance, bk.margin = True, 0.00008, 0.0003, 6
    bk.use_pass_direct = bk.use_pass_indirect = bk.use_pass_diffuse = True
    bk.use_pass_glossy = bk.use_pass_transmission = bk.use_pass_emit = False
    sc.cycles.samples = 48
    bpy.ops.object.bake(type="COMBINED")
    P = np.array(bimg.pixels[:]).reshape(256, 1024, 4)
    for l in pm.uv_layers[0].data:
        l.uv = (l.uv[0], l.uv[1] * 0.25 * (250 / 256))
    stats["skulls"] = {"kind": "skulls", "as": "geometry", "tris": len(pm.polygons), "count": len(skull_hi)}

# ---------------------------------------------------------------- atlas: skull strip below, ground square above, swatch bands beside it
gi = bpy.data.images.load(os.path.join(OUT, "ground-capture.png"))
G = np.array(gi.pixels[:]).reshape(768, 768, 4)
edge = srgb(sd)
A = np.zeros((1024, 1024, 4))
A[:, :, :3], A[:, :, 3] = edge, 1
A[256:1024, 128:896, :3] = (G[:, :, :3] * G[:, :, 3:4] + edge * (1 - G[:, :, 3:4])) ** 1.2
if P is not None:
    A[0:256, :, :3] = P[:, :, :3]
for name, (k, cols) in BANDS.items():
    c = np.array(cols if len(cols) > 1 else cols * 2)
    t = np.linspace(0, len(c) - 1, 768)
    i0 = np.minimum(t.astype(int), len(c) - 2)
    f = (t - i0)[:, None]
    x0 = k * 24 if k < 5 else 896 + (k - 5) * 24
    A[256:1024, x0:x0 + 24, :3] = srgb(c[i0] * (1 - f) + c[i0 + 1] * f)[:, None, :]
at = bpy.data.images.new("atlas", 1024, 1024, alpha=False)
at.pixels = A.ravel().tolist()
at.filepath_raw, at.file_format = os.path.join(OUT, "ground-atlas.jpg"), "JPEG"
sc.render.image_settings.quality = 92
at.save()
atl = bpy.data.images.load(at.filepath_raw)
atl.name = f"{NAME}_ground_basecolor"
atl.pack()
tx.image = atl

# ---------------------------------------------------------------- low-poly soil skin
gbm = bmesh.new()
bmesh.ops.create_circle(gbm, cap_ends=True, cap_tris=True, segments=48, radius=ROUT)
bmesh.ops.subdivide_edges(gbm, edges=gbm.edges[:], cuts=5 if FULL else 3, use_grid_fill=True)
bmesh.ops.triangulate(gbm, faces=gbm.faces[:])
for v in gbm.verts:
    v.co.z = ground_z(v.co.x, v.co.y)
gmesh = bpy.data.meshes.new("soil_low")
gbm.to_mesh(gmesh)
gbm.free()
gmesh.materials.append(gm)
for p in gmesh.polygons:
    p.use_smooth = True
gl = link(bpy.data.objects.new("soil_low", gmesh))
uvl = gmesh.uv_layers.new(name=UVN)
for lp in gmesh.loops:
    c = gmesh.vertices[lp.vertex_index].co
    uvl.data[lp.index].uv = (0.125 + 0.75 * (c.x / CS + 0.5), 0.25 + 0.75 * (c.y / CS + 0.5))
stats["soil"] = {"kind": "soil", "as": "geometry", "tris": len(gmesh.polygons)}

# ---------------------------------------------------------------- drop the base's hidden faces, join
before = sum(len(p.vertices) - 2 for p in me.polygons)
ob = bmesh.new()
ob.from_mesh(me)
dead = [f for f in ob.faces if f.material_index == bi and (
    (f.normal.z > 0.9 and all(v.co.z > ztop - 0.5 * MM for v in f.verts))                                     # earth top: the skin replaces it
    or (f.normal.z < -0.9 and all(v.co.z > MM and v.co.xy.length < RE + 0.01 * MM for v in f.verts)))]        # earth underside inside the rim
removed = sum(len(f.verts) - 2 for f in dead)
bmesh.ops.delete(ob, geom=dead, context="FACES")
ob.to_mesh(me)
ob.free()
keep = [o for o in objs if o["geometry"]] + [gl] + ([props] if props else [])
for o in [o for o in objs if not o["geometry"]] + skull_hi + [soil_hi, sun, cam]:
    bpy.data.objects.remove(o)
obj.hide_render = False
bpy.ops.object.select_all(action="DESELECT")
for o in keep:
    o.select_set(True)
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.ops.object.join()
tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
log = {"detail": "full" if FULL else "capped", "tris_before": before, "base_tris_removed": removed, "tris": tris,
       "max_tris": MAX_TRIS, "earth_radius_mm": RE / MM, "layers": stats, "materials": [m.name for m in obj.data.materials]}
json.dump(log, open(os.path.join(OUT, "base-build.json"), "w"), indent=1, default=float)
print("SCATTER", json.dumps({k: log[k] for k in ("detail", "tris_before", "base_tris_removed", "tris", "max_tris")}))
if MAX_TRIS and tris > MAX_TRIS:
    raise SystemExit(f"{tris} triangles, over max_tris {MAX_TRIS}: fewer or lighter skulls, fewer rocks, or detail 'full' with the user's say")

if not PREVIEW:
    glb = os.path.join(OUT, f"{NAME}-tabletop.glb")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_yup=True,
                              export_apply=True, export_image_format="AUTO", export_cameras=False, export_lights=False,
                              export_extras=False, export_tangents=False, export_normals=True, export_texcoords=True,
                              export_materials="EXPORT", export_draco_mesh_compression_enable=False)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, f"{NAME}-tabletop.blend"), compress=True, copy=True)

# ---------------------------------------------------------------- renders: what the user approves
sc.cycles.samples = 96
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.19, 0.19, 0.2, 1)
tgt = link(bpy.data.objects.new("tgt", None))
rig = link(bpy.data.objects.new("rig", None))
Z = max(H, 2 * RE) / 0.032                         # framing factor


def light(loc, energy, size, col=(1, 1, 1)):
    l = bpy.data.lights.new("l", "AREA")
    l.energy, l.size, l.color = energy * Z * Z, size * Z, col
    o = link(bpy.data.objects.new("l", l))
    o.location = Vector(loc) * Z
    o.constraints.new("TRACK_TO").target = tgt
    o.parent = rig


light((-0.12, -0.16, 0.2), 0.5, 0.12)
light((0.18, -0.05, 0.1), 0.18, 0.15, (0.9, 0.92, 1))
light((0.05, 0.2, 0.16), 0.3, 0.1, (1, 0.9, 0.95))
cam = link(bpy.data.objects.new("cam", bpy.data.cameras.new("cam")))
sc.camera = cam
cam.data.lens, cam.data.clip_start, cam.data.clip_end = 85, 0.001, 5
cam.constraints.new("TRACK_TO").target = tgt
cam.parent = rig
B = 2 * RE / 0.030
VIEWS = [("front", 0, 0.115 * Z, 20, H * 0.47, 1000, 1200), ("threeq", 35, 0.115 * Z, 24, H * 0.47, 1000, 1200),
         ("back", 180, 0.115 * Z, 20, H * 0.47, 1000, 1200), ("base-close", 20, 0.085 * B, 48, ztop - 0.001, 1400, 1000),
         ("base-top", 0, 0.1 * B, 86, ztop - 0.003, 1100, 1100)]
for name, az, dist, el, tz, rx, ry in VIEWS:
    e = math.radians(el)
    cam.location, tgt.location = (0, -dist * math.cos(e), tz + dist * math.sin(e)), (0, 0, tz)
    rig.rotation_euler = (0, 0, math.radians(az))
    sc.render.resolution_x, sc.render.resolution_y = rx, ry
    sc.render.filepath = os.path.join(OUT, f"view-{name}.png")
    bpy.ops.render.render(write_still=True)
