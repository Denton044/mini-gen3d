"""Round or oval miniature base for Blender: bevelled black rim and an earth top levelled softly under the footprints.

Copied, unchanged in behaviour, from army-miniatures `blender/pipeline/base.py` (rim, foot_mask, height, earth, inset)
with the helpers it needs from `lib.py` (_hash3, vnoise, fbm, worley, smoothstep, V, new_obj, apply_mods) and
`hard.py` (_obj_from_bm, bevel), so this repo does not depend on that one. Planks, rocks, tufts and slabs are left
out: the Tabletop export only uses rim() and earth(). Units are millimetres, Z up, earth top at z = G (4 mm).

    import basekit as B
    B.configure(size=25)                    # or size=[length, width] for an oval
    B.FOOTPRINTS[:] = [("disc", x, y, r), ...]
    rim = B.rim(); V, F = B.earth(0.9); earth = B.new_obj("earth", V, F)
"""
import math

import bmesh
import bpy
import numpy as np

G = 4.0
RIM_H = 3.3
EDGE_DROP = 0.0
EDGE_W = 3.5
FOOTPRINTS = []
LEN = WID = SIZE = 25.0
OVAL = False
R_BOT = R_TOP = RX_BOT = RY_BOT = RX_TOP = RY_TOP = 0.0


def configure(size=25, rim_height=3.3, rim_dome=3.5):
    global LEN, WID, OVAL, SIZE, R_BOT, R_TOP, RX_BOT, RY_BOT, RX_TOP, RY_TOP, RIM_H, EDGE_DROP, EDGE_W
    LEN, WID = (float(size[0]), float(size[1])) if isinstance(size, (list, tuple)) else (float(size), float(size))
    OVAL = abs(LEN - WID) > 1e-6
    SIZE = max(LEN, WID)
    R_BOT = SIZE / 2.0
    R_TOP = R_BOT - 0.75
    RX_BOT, RY_BOT = WID / 2.0, LEN / 2.0
    RX_TOP, RY_TOP = RX_BOT - 0.75, RY_BOT - 0.75
    RIM_H = float(rim_height)
    EDGE_DROP = 3.3 - RIM_H
    EDGE_W = float(rim_dome)


configure()


# ---------------------------------------------------------------- helpers (army-miniatures lib.py / hard.py)
def _hash3(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def vnoise(P, freq=1.0, seed=0):
    Q = np.asarray(P, float) * freq
    I = np.floor(Q).astype(np.int64)
    F = Q - I
    F = F * F * (3 - 2 * F)
    out = np.zeros(len(Q))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (F[:, 0] if dx else 1 - F[:, 0]) * (F[:, 1] if dy else 1 - F[:, 1]) * (F[:, 2] if dz else 1 - F[:, 2])
                out += w * _hash3(I[:, 0] + dx, I[:, 1] + dy, I[:, 2] + dz, seed)
    return out


def fbm(P, freq=1.0, oct=4, seed=0):
    s = 0; a = 1; tot = 0
    for o in range(oct):
        s = s + a * vnoise(P, freq * 2 ** o, seed + o * 17)
        tot += a; a *= 0.5
    return s / tot


def worley(P, freq=1.0, seed=0):
    Q = np.asarray(P, float) * freq
    I0 = np.floor(Q).astype(np.int64)
    F1 = np.full(len(Q), 9.0); F2 = np.full(len(Q), 9.0); ID = np.zeros(len(Q))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = I0 + np.array([dx, dy, dz])
                jx = _hash3(c[:, 0], c[:, 1], c[:, 2], seed)
                jy = _hash3(c[:, 0], c[:, 1], c[:, 2], seed + 101)
                jz = _hash3(c[:, 0], c[:, 1], c[:, 2], seed + 202)
                fp = c + np.stack([jx, jy, jz], 1) * 0.85 + 0.075
                d = np.linalg.norm(Q - fp, axis=1)
                closer = d < F1
                F2 = np.where(closer, F1, np.minimum(F2, d))
                ID = np.where(closer, jx, ID)
                F1 = np.where(closer, d, F1)
    return F1, F2, ID


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def V(*a):
    return np.array(a, float)


def new_obj(name, Vv, F, coll=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in Vv], [], [tuple(int(i) for i in f) for f in F])
    me.validate()
    me.update()
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return ob


def apply_mods(ob):
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.view_layer.objects:
        o.select_set(o == ob)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)
    fix_nan(ob)


def fix_nan(ob):
    """Blender's bevel can leave a few NaN vertices on near-degenerate spots: move each to the mean of its finite
    neighbours (or the mesh centre if it has none)."""
    me = ob.data
    Vv = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", Vv)
    Vv = Vv.reshape(-1, 3)
    bad = ~np.isfinite(Vv).all(1)
    if not bad.any():
        return 0
    E = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    for _ in range(4):
        ok = ~bad
        S = np.zeros_like(Vv); C = np.zeros(len(Vv))
        Z = np.where(ok[:, None], Vv, 0)
        for a, b in ((0, 1), (1, 0)):
            m = ok[E[:, b]]
            np.add.at(S, E[m, a], Z[E[m, b]]); np.add.at(C, E[m, a], 1)
        fixable = bad & (C > 0)
        Vv[fixable] = S[fixable] / C[fixable, None]
        bad = bad & ~fixable
        if not bad.any():
            break
    if bad.any():
        Vv[bad] = np.nanmean(np.where(np.isfinite(Vv), Vv, np.nan), 0)
    me.vertices.foreach_set("co", Vv.ravel())
    me.update()
    return int(bad.sum())


def _obj_from_bm(bm, name):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def bevel(ob, w=0.06, seg=2, angle=35):
    m = ob.modifiers.new("bv", "BEVEL")
    m.width = w; m.segments = seg; m.limit_method = 'ANGLE'
    m.angle_limit = math.radians(angle)
    m.profile = 0.6
    apply_mods(ob)
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    ob.data.set_sharp_from_angle(angle=math.radians(40))
    return ob


# ---------------------------------------------------------------- base (army-miniatures base.py)
def inset(X, Y, ax=None, ay=None):
    """Distance inward from the ellipse (ax, ay) (default: the rim's top edge)."""
    ax = RX_TOP if ax is None else ax; ay = RY_TOP if ay is None else ay
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    f = np.sqrt((X / ax) ** 2 + (Y / ay) ** 2)
    g = np.sqrt((X / ax ** 2) ** 2 + (Y / ay ** 2) ** 2) / np.maximum(f, 1e-9)
    g = np.maximum(g, 1.0 / max(ax, ay))
    return (1 - f) / g


def rim():
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=128 if SIZE <= 32 else 192, radius1=R_BOT,
                          radius2=R_TOP, depth=RIM_H)
    for v in bm.verts:
        if OVAL:
            a = math.atan2(v.co.y, v.co.x)
            rx, ry = (RX_BOT, RY_BOT) if v.co.z < 0 else (RX_TOP, RY_TOP)
            v.co.x, v.co.y = rx * math.cos(a), ry * math.sin(a)
        v.co.z += RIM_H / 2
    ob = _obj_from_bm(bm, "rim")
    return bevel(ob, 0.22, 3, 30)


def foot_mask(X, Y, soft=0.25):
    m = np.zeros_like(X)
    for fp in FOOTPRINTS:
        if fp[0] == "foot":
            _, x0, y0, yaw, u0, hl, hw = fp
            a = math.radians(yaw)
            f = V(math.sin(a), -math.cos(a)); s = V(f[1], -f[0])
            dx, dy = X - x0, Y - y0
            u = dx * f[0] + dy * f[1]; v = dx * s[0] + dy * s[1]
            inside = np.clip(1 - np.maximum(np.abs(u - u0) / hl, np.abs(v) / hw), 0, 1)
        else:
            _, x0, y0, r = fp
            inside = np.clip(1 - np.hypot(X - x0, Y - y0) / r, 0, 1)
        m = np.maximum(m, smoothstep(0.0, soft, inside))
    return m


def height(X, Y):
    P = np.stack([X, Y, np.zeros_like(X)], 1)
    h = (G - 0.05) + 0.22 * (fbm(P, 0.25, 3, seed=2) - 0.5) + 0.08 * (fbm(P, 1.6, 2, seed=4) - 0.5)
    F1, F2, ID = worley(P, 3.2, seed=5)
    h = h + 0.07 * np.clip(1 - F1 / 0.45, 0, 1) ** 1.5 * (ID > 0.35)
    F1, F2, ID = worley(P, 1.1, seed=6)
    h = h + 0.12 * np.clip(1 - F1 / 0.5, 0, 1) ** 2 * (ID > 0.75)
    if EDGE_DROP:
        h = h - EDGE_DROP * smoothstep(EDGE_W, 0.0, inset(X, Y)) ** 1.5
    fm = foot_mask(X, Y, 0.7)
    return h + fm * ((G - 0.03) - h)


def earth(step=0.045):
    r = R_TOP - 0.25
    ex, ey = (RX_TOP - 0.25) / r, (RY_TOP - 0.25) / r
    if OVAL:
        r = math.sqrt((RX_TOP - 0.25) * (RY_TOP - 0.25)); ex, ey = (RX_TOP - 0.25) / r, (RY_TOP - 0.25) / r
    n = int(r / step)
    Vv = [V(0, 0, 0)]
    rings = []
    F = []
    for i in range(1, n + 1):
        rr = r * i / n
        m = max(8, int(2 * math.pi * rr * (ex + ey) / 2 / step))
        rings.append((len(Vv), m))
        for k in range(m):
            a = 2 * math.pi * k / m
            Vv.append(V(rr * ex * math.cos(a), rr * ey * math.sin(a), 0))
    Vv = np.array(Vv)
    prev = (0, 1)
    for (o, m) in rings:
        po, pm = prev
        if pm == 1:
            for k in range(m):
                F.append((0, o + k, o + (k + 1) % m))
        else:
            i = j = 0
            while i < pm or j < m:
                a_p = (i + 0.5) / pm; a_c = (j + 0.5) / m
                if j < m and (i >= pm or a_c <= a_p):
                    F.append((po + i % pm, o + j % m, o + (j + 1) % m)); j += 1
                else:
                    F.append((po + i % pm, o + (j % m), po + (i + 1) % pm)); i += 1
        prev = (o, m)
    Vv[:, 2] = height(Vv[:, 0], Vv[:, 1])
    Vv[:, 2] -= smoothstep(0.5, 0.0, inset(Vv[:, 0], Vv[:, 1], RX_TOP - 0.25, RY_TOP - 0.25)) * 0.12
    nv = len(Vv)
    B = Vv.copy(); B[:, 2] = RIM_H - 0.3
    Fb = [tuple(reversed(f)) for f in F]
    o, m = rings[-1]
    side = []
    for k in range(m):
        a, b = o + k, o + (k + 1) % m
        side.append((b, a, a + nv, b + nv))
    Vall = np.vstack([Vv, B])
    Fall = F + [tuple(i + nv for i in f) for f in Fb] + side
    return Vall, Fall
