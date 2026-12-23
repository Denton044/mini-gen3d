"""Kitbash: parts of a donor figure joined onto a base figure -> solid.ply, low.npz, tex.png, parts.png, color.glb.

    python join.py <kitbash.json> <out dir> [solid|low|colour ...]

Both figures are turntable builds (solid.ply and a textured GLB in figure coordinates: y up, facing +z).
The base loses what lies in its `remove` regions. The donor is scaled, turned and moved (`place`) and gives its
`parts`: each is what lies in the part's `take` regions and not in its `except` regions (donor coordinates). A part
can be posed on its own: turned about a `pivot` (`rot`), or laid along a `bone` (the donor segment `from` is put at
`at`, pointing along `dir`, in base coordinates; `at` may be "end of <part>" to chain a shin to a thigh), and
mirrored first (`mirror_x`: the exposed left leg used as a right leg). All are joined as distance fields, so the
result is one closed sculpt. Colour comes from whichever source surface is nearer; `recolour` shifts hues of the
base's colours (its blue cloth to the donor's red); `fill` gives donor surfaces its footage never saw one colour.
Every source keeps the light it was captured with: after the colour step run judge/light_check.py with parts.png (1 the
base, 2 the donor, 3 and up the extra donors).

More than one donor (optional): `donors` names extra donors ({"<name>": {"solid": ..., "textured": ...}}); a part with
"donor": "<name>" is cut from that one (its take regions and bone in that donor's coordinates, under the same `place`
scale and turn), and a fill with "donor": "<name>" paints that donor's samples. Parts and fills without it use `donor`.
The base's texture is sampled once, so a rider assembled from two donors in one join does not resample the horse.

A part's size (optional): "scale" multiplies the place scale for that part alone (a donor of another size); "fit"
{"scale": s, "R": 3x3 rotation, "t": [x, y, z]} places the part by base = s * R (M p) + t outright (a similarity fitted
to landmarks), instead of pivot, rot or bone. Without either, parts are placed as before.

A `recolour` entry with "mode": "paint" repaints a material of the base to a new colour instead of shifting its hue,
keeping its light and dark variation (a chestnut coat to white, see coat.py for its fields); when any is present the
colour step also writes recolour-mask.png / recolour-mask.glb (the base dimmed, each paint entry's weight in its own
colour: magenta, yellow, cyan, green) for checking what was repainted.

A fill with "paint": "texture" is painted per texel instead, from a pool of donor samples that show the material
(`like`, inside `from`, default the fill's own region): the pool's median colour, shaded by a fit of the pool's
brightness against its surface normal (donor frame, so it matches the light baked into the neighbouring texture), with
the pool's own grain copied in patches (`grain`, 0 to 1, default 1; `patch`, donor units, default 0.03). Without
"paint" a fill is the old flat colour. "pool_donor" (optional, texture fills only) takes the pool from another donor's
samples ("" the main donor; `from` then in that donor's coordinates) while the fill still paints its own donor's parts:
a part from one donor painted in another donor's material.

`reins` (optional, base coordinates) re-routes the base's reins when `tie_to_horn` is true: the old reins inside
`remove` are taken off by a morphological opening of radius `open_radius` (thin straps go, the body stays), and a tube
of `radius` follows each of `paths` (waypoints, laid on the surface at `clearance` between `drape` fractions of its
length) to a `knot` at the saddle horn. Its colour is carried along from the removed reins. Off, nothing changes.

`contact` (optional) measures how the rider sits on the base, writes contact.json beside solid.ply and stops the build
when a limit is broken: `seat` (rider bottom minus base top over the columns of `seat.region`: the 25th percentile
against `gap_max`, the deepest overlap against `overlap_max`), `stirrups` (gap from
each foot part to the base surface inside its stirrup region) and `inside` (deepest rider point inside the base, less
the part's blend). Limits are in model units; the report also gives millimetres at `export.height_mm`.

A region is a list of planes [nx, ny, nz, c, width] (inside where n.p + c > 0, soft over width) or a capsule
{"capsule": [p0, p1, r0, r1], "width": w}; the regions of one set are joined."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "turntable"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdflib import FAR, Grid                                   # noqa: E402
from ttlib import soft_region, ss                              # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


class Grid(Grid):
    """Inside/outside by majority over columns along all three axes: columns along one axis alone leave pits where
    they pass a flaw of the mesh (a horse is long along z)."""

    def inside(self, V, F):
        votes, bad = None, 0
        for p in ([0, 1, 2], [2, 1, 0], [0, 2, 1]):                # each of these orders is its own inverse
            g = super().__new__(type(self).__mro__[1])
            g.lo, g.h, g.n = self.lo[p], self.h, self.n[p]
            o, b = type(self).__mro__[1].inside(g, V[:, p], F)
            votes, bad = o.transpose(p).astype(np.int8) + (0 if votes is None else votes), max(bad, b)
        return votes >= 2, bad
cfg, OUT = json.load(open(sys.argv[1])), Path(sys.argv[2])
steps = sys.argv[3:] or ["solid", "low", "colour"]
OUT.mkdir(parents=True, exist_ok=True)
pl = cfg["place"]


def rot(r):
    a, b, c = (np.radians(r.get(k, 0)) for k in ("yaw_deg", "lean_deg", "roll_deg"))
    return (np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
            @ np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]))


def about(axis, deg):
    """Rotation about a unit axis (Rodrigues)."""
    k, t = np.asarray(axis, float), np.radians(deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def align(u, v):
    """The smallest rotation that turns direction u to direction v."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    ax = np.cross(u, v)
    n = np.linalg.norm(ax)
    return np.eye(3) if n < 1e-9 else about(ax / n, np.degrees(np.arctan2(n, u @ v)))


RG, SC, PD, PB = rot(pl), pl["scale"], np.array(pl["pivot_donor"]), np.array(pl["pivot_base"])


def region(regs, x, y, z):
    w = 0.
    for r in regs.values():
        if isinstance(r, dict):
            p0, p1, r0, r1 = (np.array(v, float) for v in r["capsule"])
            d = p1 - p0
            t = np.clip(((x - p0[0]) * d[0] + (y - p0[1]) * d[1] + (z - p0[2]) * d[2]) / (d @ d), 0, 1)
            dist = np.sqrt((x - p0[0] - t * d[0]) ** 2 + (y - p0[1] - t * d[1]) ** 2 + (z - p0[2] - t * d[2]) ** 2)
            w = np.maximum(w, ss((r0 + t * (r1 - r0) - dist) / r.get("width", .02)))
        else:
            w = np.maximum(w, soft_region(r, x, y, z))
    return w


class Part:
    """base = SC * R (M p - a) + b: M the mirror, a a donor point, b where it lands."""

    def __init__(self, c, done):
        self.c, self.mx, self.dn = c, c.get("mirror_x"), c.get("donor")
        self.sc = SC * c.get("scale", 1.)                      # a part's own size factor (default 1: the place scale)
        if "fit" in c:                                         # a fitted similarity: base = scale * R p + t
            f = c["fit"]
            self.sc, self.R = float(f["scale"]), np.array(f["R"], float)
            self.a, self.b = np.zeros(3), np.array(f["t"], float)
            return
        if "bone" in c:
            bn = c["bone"]
            a0, a1 = (self.mirror(np.array(v, float)) for v in bn["from"])
            at = bn["at"]
            self.b = done[at[len("end of "):]].end if isinstance(at, str) else np.array(at, float)
            d = np.array(bn["dir"], float) / np.linalg.norm(bn["dir"])
            self.R = about(d, bn.get("twist_deg", 0)) @ align(RG @ (a1 - a0), d) @ RG
            self.a = a0
            self.end = self.to_base(np.array(bn["from"][1], float)[None])[0]
        else:
            piv = np.array(c.get("pivot", PD), float)
            self.R = RG @ rot(c.get("rot", {}))
            self.a, self.b = piv, (piv - PD) @ RG.T * self.sc + PB

    def mirror(self, p):
        if self.mx is None:
            return p
        q = np.array(p, float)
        q[..., 0] = 2 * self.mx - q[..., 0]
        return q

    def to_base(self, p):                                      # donor coordinates -> base coordinates
        return (self.mirror(p) - self.a) @ self.R.T * self.sc + self.b

    def from_base(self, g):
        return self.mirror((g - self.b) @ self.R / self.sc + self.a)

    def weight(self, o):                                       # o: donor coordinates
        w = region(self.c["take"], o[:, 0], o[:, 1], o[:, 2])
        if "except" in self.c:
            w = w * (1 - region(self.c["except"], o[:, 0], o[:, 1], o[:, 2]))
        return w


PARTS, _done = [], {}
for c_ in cfg["parts"]:
    PARTS.append(Part(c_, _done))
    _done[c_["name"]] = PARTS[-1]
    if "bone" in c_:
        print(c_["name"], "ends at", PARTS[-1].end.round(3).tolist(), flush=True)
RC = cfg.get("reins") or {}
REINS = bool(RC.get("tie_to_horn"))
RID = len(PARTS) + 1                                           # owner id of the new reins (0 base, 1.. parts)


def trilinear(F, lo, h, p):
    """Field F (grid at lo, spacing h) at points p, clamped to the grid."""
    t = np.clip((p - lo) / h, 0, np.array(F.shape) - 1.001)
    i = np.floor(t).astype(int)
    f = t - i
    out = 0.
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * F[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
    return out


def rein_path(way, F, lo, h):
    """A smooth curve through the waypoints (Catmull-Rom), laid on the surface of F at radius + clearance between the
    drape fractions of its length (both ends stay where they are written: the bit and the horn)."""
    W = np.array(way, float)
    P = np.vstack([2 * W[0] - W[1], W, 2 * W[-1] - W[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]
        n = max(int(np.linalg.norm(p2 - p1) / (h / 2)), 2)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    C = np.vstack(out + [W[-1:]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    f = s / s[-1]
    d0, d1 = RC.get("drape", [.08, .85])
    wd = ss((f - d0 * .5) / (d0 * .5 + 1e-9)) * ss((1 - f - (1 - d1) * .5) / ((1 - d1) * .5 + 1e-9))
    goal, e = RC["radius"] + RC.get("clearance", .002), 1e-3
    for _ in range(25):
        d = trilinear(F, lo, h, C)
        g = np.stack([(trilinear(F, lo, h, C + e * np.eye(3)[k]) - trilinear(F, lo, h, C - e * np.eye(3)[k])) / (2 * e) for k in range(3)], 1)
        gn = np.linalg.norm(g, axis=1)
        ok = (np.abs(d) < FAR * .9) & (gn > .1)
        mv = np.where(ok, (goal - d) / np.maximum(gn, .1), 0)[:, None] * g / np.maximum(gn, .1)[:, None]
        C = C + .7 * wd[:, None] * mv
        k_ = 6                                                 # keep the curve smooth while it settles
        Cs = np.array([C[max(i - k_, 0):i + k_ + 1].mean(0) for i in range(len(C))])
        C = C * (1 - wd[:, None]) + Cs * wd[:, None]
    for _ in range(3):                                         # a last smoothing over ~0.04 (ends kept): no ripples
        Cs = np.array([C[max(i - 10, 0):i + 11].mean(0) for i in range(len(C))])
        e_ = np.minimum(np.arange(len(C)), np.arange(len(C))[::-1])[:, None] / 10
        C = C + np.clip(e_, 0, 1) * (Cs - C)
    return C, trilinear(F, lo, h, C)


if "solid" in steps:
    import hashlib
    gc_ = cfg["grid"]
    grid = Grid(gc_["box"], gc_["h"])
    x, y, z = grid.axes()
    src = ROOT / cfg["base"]["solid"]
    cache = OUT / ("base-sdf-" + hashlib.sha1(f"{src}{src.stat().st_mtime}{gc_['box']}{gc_['h']}".encode()).hexdigest()[:10] + ".npy")
    if cache.exists():
        S = np.load(cache)
    else:
        mb = trimesh.load(src, process=False)
        S, bad = grid.sdf(np.array(mb.vertices), np.array(mb.faces))
        print("base open columns", bad, flush=True)
        np.save(cache, S)
    if cfg.get("remove"):
        wr = region(cfg["remove"], x, y, z).astype(np.float32)
        S = S * (1 - wr) + FAR * wr
        del wr
    own = np.zeros(S.shape, np.uint8)                          # whose surface each cell is nearest to: 0 the base, i + 1 part i
    if REINS:                                                  # the base's own reins off, new ones to the saddle horn
        rr = {}
        Wd = [np.array(w, float) for w in RC["paths"]]
        caps = np.vstack([np.array(c["capsule"][:2], float).reshape(-1, 3) for c in RC["remove"].values()] + Wd)
        i0 = np.clip(np.floor((caps.min(0) - .08 - grid.lo) / grid.h).astype(int), 0, grid.n - 1)
        i1 = np.clip(np.ceil((caps.max(0) + .08 - grid.lo) / grid.h).astype(int) + 1, 1, grid.n)
        sl = tuple(slice(p, q) for p, q in zip(i0, i1))
        lo_ = grid.lo + i0 * grid.h
        sx, sy, sz = x[sl[0]], y[:, sl[1]], z[:, :, sl[2]]
        Ss = S[sl].copy()
        wr = region(RC["remove"], sx, sy, sz).astype(np.float32)
        R_ = RC.get("open_radius", .012) / grid.h              # opening: what a ball of this radius cannot fill goes
        core = ndi.distance_transform_edt(Ss < 0) > R_
        So = np.clip((ndi.distance_transform_edt(~core) - R_) * grid.h, -FAR, FAR).astype(np.float32)
        So = np.maximum(Ss, So)
        Sn = Ss * (1 - wr) + So * wr
        gone = (Ss < 0) & (Sn >= 0)
        rr["removed"] = (np.argwhere(gone) * grid.h + lo_).astype(np.float32)
        print(f"reins: removed {gone.sum()} voxels of the old reins", flush=True)
        del So, core, wr, gone
        paths, Tb = [], np.full(Sn.shape, FAR, np.float32)
        for wi, way in enumerate(RC["paths"]):
            C, dC = rein_path(way, Sn, lo_, grid.h)
            paths.append(C)
            print(f"rein {wi}: {len(C)} points, length {np.linalg.norm(np.diff(C, axis=0), axis=1).sum():.3f}, distance to the surface "
                  f"min {dC.min():.4f} median {np.median(dC):.4f}", flush=True)
        Pts = np.vstack(paths)
        tree = cKDTree(Pts)
        for a in range(0, Sn.shape[0], 30):
            g = np.stack(np.broadcast_arrays(sx[a:a + 30], sy, sz), -1).reshape(-1, 3)
            d, _ = tree.query(g, distance_upper_bound=FAR + RC["radius"], workers=-1)
            Tb[a:a + 30] = np.minimum(d - RC["radius"], FAR).reshape(Tb[a:a + 30].shape)
        kn = RC.get("knot")
        if kn:
            dk = np.sqrt((sx - kn["centre"][0]) ** 2 + (sy - kn["centre"][1]) ** 2 + (sz - kn["centre"][2]) ** 2) - kn["r"]
            Tb = np.minimum(Tb, dk)
        own[sl][Tb < Sn] = RID
        kr = RC.get("blend", .002)
        hh = np.clip(.5 + .5 * (Tb - Sn) / kr, 0, 1)
        S[sl] = Tb * (1 - hh) + Sn * hh - kr * hh * (1 - hh)
        rr["paths"] = [c.tolist() for c in paths]
        np.savez_compressed(OUT / "reins.npz", removed=rr["removed"], **{f"path{i}": c for i, c in enumerate(paths)})
        del Ss, Sn, Tb, hh
    md = trimesh.load(ROOT / cfg["donor"]["solid"], process=False)
    MV, MF = np.array(md.vertices), np.array(md.faces)
    DM = {None: (MV, MF)}                                      # donor meshes: None the main donor, then `donors`
    for dn_, dc_ in (cfg.get("donors") or {}).items():
        if any(p_.dn == dn_ for p_ in PARTS):
            m_ = trimesh.load(ROOT / dc_["solid"], process=False)
            DM[dn_] = (np.array(m_.vertices), np.array(m_.faces))
    k = gc_.get("blend", .006)                                 # smooth union: a small fillet where the parts meet
    CT = cfg.get("contact")
    spans = []
    for part in PARTS:
        MV_ = DM[part.dn][0]
        used = part.to_base(MV_[part.weight(MV_) > 0])
        spans.append((np.clip(np.floor((used.min(0) - .03 - grid.lo) / grid.h).astype(int), 0, grid.n - 1),
                      np.clip(np.ceil((used.max(0) + .03 - grid.lo) / grid.h).astype(int) + 1, 1, grid.n)))
    if CT:                                                     # the base alone, around the rider, for the contact report
        c0 = np.clip(np.min([s[0] for s in spans], 0) - 15, 0, grid.n - 1)
        c1 = np.clip(np.max([s[1] for s in spans], 0) + 15, 1, grid.n)
        csl = tuple(slice(p, q) for p, q in zip(c0, c1))
        Hin = S[csl] < 0
        Hdepth = (ndi.distance_transform_edt(Hin) * grid.h).astype(np.float32)   # depth inside the base, unclipped
        seat_parts = set(CT.get("seat", {}).get("parts", []))
        Rseat = np.zeros(Hin.shape, bool)
        inside = {}
    for pi, (part, (i0, i1)) in enumerate(zip(PARTS, spans)):
        sub = Grid([[0, 0, 0], [1, 1, 1]], grid.h)               # the part's own corner of the grid
        sub.lo, sub.n = grid.lo + i0 * grid.h, i1 - i0
        MV_, MF_ = DM[part.dn]
        F_ = MF_[:, ::-1] if part.mx is not None else MF_
        Dn, bad = sub.sdf(part.to_base(MV_), F_)
        sx, sy, sz = sub.axes()
        for a in range(0, sub.n[0], 40):                       # the take regions are in donor coordinates
            g = np.stack(np.broadcast_arrays(sx[a:a + 40], sy, sz), -1).reshape(-1, 3)
            wk = part.weight(part.from_base(g)).reshape(Dn[a:a + 40].shape).astype(np.float32)
            Dn[a:a + 40] = Dn[a:a + 40] * wk + FAR * (1 - wk)
        sl = tuple(slice(p, q) for p, q in zip(i0, i1))
        kp = part.c.get("blend", k)                            # a part's own fillet: small keeps a leg distinct from the horse
        if CT:
            cs_ = tuple(slice(p - q, r - q) for p, r, q in zip(i0, i1, c0))
            both = (Dn < 0) & Hin[cs_]
            if both.any():
                dd = np.where(both, Hdepth[cs_], 0)
                j = np.unravel_index(np.argmax(dd), dd.shape)
                inside[part.c["name"]] = {"depth": round(float(dd[j]), 4), "blend": kp, "beyond_blend": round(float(dd[j]) - kp, 4),
                                          "at": (np.array(j) * grid.h + sub.lo).round(3).tolist(),
                                          "overlap_volume": round(float(both.sum()) * grid.h ** 3, 7)}
            else:
                inside[part.c["name"]] = {"depth": 0., "blend": kp, "beyond_blend": -kp, "at": None, "overlap_volume": 0.}
            if part.c["name"] in seat_parts:
                Rseat[cs_] |= Dn < 0
            del both
        own[sl][Dn < S[sl]] = pi + 1
        hh = np.clip(.5 + .5 * (Dn - S[sl]) / kp, 0, 1)
        S[sl] = Dn * (1 - hh) + S[sl] * hh - kp * hh * (1 - hh)
        print(part.c["name"], "grid", sub.n.tolist(), "open columns", bad, flush=True)
        del Dn, hh
    S = np.maximum(S, gc_["floor_y"] - y)
    np.savez_compressed(OUT / "owner.npz", own=own, lo=grid.lo, h=grid.h)
    del own
    if CT:
        rep, broken = {"units": "model units (base figure coordinates); mm at export.height_mm"}, []
        st = CT.get("seat")
        if st:                                                 # per column: rider's lowest cell against the base's top under it
            clo = grid.lo + c0 * grid.h
            cx, cy, cz = (np.arange(n_) * grid.h + l_ for n_, l_ in zip(Hin.shape, clo))
            foot = region(st["region"], cx[:, None, None], np.array([[[np.mean(st["y"])]]]), cz[None, None, :])[:, 0, :] > .5
            yl, yh = (int(np.clip(round((v - clo[1]) / grid.h), 0, Hin.shape[1] - 1)) for v in st["y"])
            gaps, where = [], []
            for ix, iz in np.argwhere(foot):
                r = np.nonzero(Rseat[ix, yl:yh, iz])[0]
                if not len(r):
                    continue
                rb = r[0]
                hcol = Hin[ix, yl:yh, iz]
                if hcol[rb]:
                    top = rb
                    while top + 1 < len(hcol) and hcol[top + 1]:
                        top += 1
                else:
                    below = np.nonzero(hcol[:rb])[0]
                    if not len(below):
                        continue
                    top = below[-1]
                gaps.append((rb - top - 1) * grid.h)
                where.append([cx[ix], cz[iz]])
            gaps = np.array(gaps)
            if not len(gaps):
                raise SystemExit("contact: no column of the seat region has both the rider and the base under it")
            tol = st.get("contact_tol", 2 * grid.h)
            p25 = float(np.percentile(gaps, 25))                 # the lowest quarter of her seat: a sitter touches over an area
            rep["seat"] = {"columns": len(gaps), "gap_p25": round(p25, 4), "gap_median": round(float(np.median(gaps)), 4), "gap_min": round(float(gaps.min()), 4),
                           "gap_max": round(float(gaps.max()), 4), "share_in_contact": round(float((np.abs(gaps) <= tol).mean()), 3),
                           "share_floating": round(float((gaps > tol).mean()), 3),
                           "limit_gap_p25_max": st["gap_max"], "limit_overlap_max": st["overlap_max"],
                           "note": "gap = rider bottom minus base top in each column; negative = the rider sits into the base. "
                                   "The limit is on the 25th percentile: at least a quarter of the seat columns within gap_max"}
            if p25 > st["gap_max"]:
                broken.append(f"seat: a quarter of the seat is {p25:.4f} or more above the base > {st['gap_max']}")
            if -gaps.min() > st["overlap_max"]:
                broken.append(f"seat: overlap {-gaps.min():.4f} > {st['overlap_max']}")
            del Rseat
        if CT.get("stirrups"):                                 # surface samples: foot part against the base's stirrup
            DSS = {}                                           # surface samples per donor, made when a foot needs them
            hb_ = trimesh.load(src, process=False)
            hs_, _ = trimesh.sample.sample_surface(hb_, 3000000, seed=1)
            rep["stirrups"] = []
            for sr in CT["stirrups"]["each"]:
                part = _done[sr["foot"]]
                if part.dn not in DSS:
                    DSS[part.dn] = trimesh.sample.sample_surface(trimesh.Trimesh(*DM[part.dn], process=False), 3000000, seed=1)[0]
                ds = DSS[part.dn]
                fp = part.to_base(ds[part.weight(ds) > .5])
                sp = hs_[region(sr["region"], hs_[:, 0], hs_[:, 1], hs_[:, 2]) > .5]
                if not len(sp):
                    raise SystemExit(f"contact: no base surface inside the stirrup region for {sr['foot']}")
                d, i = cKDTree(sp).query(fp, workers=-1)
                j = int(np.argmin(d))
                rep["stirrups"].append({"foot": sr["foot"], "gap": round(float(d[j]), 4), "foot_point": fp[j].round(3).tolist(),
                                        "stirrup_point": sp[i[j]].round(3).tolist(), "foot_lowest_y": round(float(fp[:, 1].min()), 3),
                                        "stirrup_lowest_y": round(float(sp[:, 1].min()), 3), "limit_gap_max": CT["stirrups"]["gap_max"]})
                if d[j] > CT["stirrups"]["gap_max"]:
                    broken.append(f"stirrup: {sr['foot']} is {d[j]:.4f} from its stirrup > {CT['stirrups']['gap_max']}")
        if CT.get("inside"):
            lim = CT["inside"]["max_beyond_blend"]
            rep["inside"] = {"parts": inside, "limit_max_beyond_blend": lim,
                             "note": "deepest rider cell inside the base (before the union), measured from the base surface"}
            for nm, v in inside.items():
                if v["beyond_blend"] > CT["inside"].get("per_part", {}).get(nm, lim):
                    broken.append(f"inside: {nm} goes {v['depth']:.4f} into the base ({v['beyond_blend']:.4f} beyond its blend)")
        del Hin, Hdepth
    lab, n = ndi.label(S < 0, np.ones((3, 3, 3)))
    size = ndi.sum(S < 0, lab, range(1, n + 1))
    for j in np.argsort(size)[::-1][1:6]:
        print("dropped loose part", int(size[j]), "voxels near", (np.array(ndi.center_of_mass(lab == j + 1)) * grid.h + grid.lo).round(3).tolist())
    S[np.isin(lab, 1 + np.nonzero(size < size.max() * .5)[0])] = .004
    v, F, _, _ = measure.marching_cubes(ndi.gaussian_filter(S, .6), 0.)
    m = max(trimesh.Trimesh(v * grid.h + grid.lo, F).split(only_watertight=False), key=lambda c: len(c.faces))
    if m.volume < 0:
        m.invert()
    trimesh.smoothing.filter_taubin(m, iterations=4)
    m.export(OUT / "solid.ply")
    print(f"RESULT solid {len(m.faces)} triangles, watertight {m.is_watertight}, bounds {m.bounds.round(3).tolist()}", flush=True)
    if CT:
        mmu = cfg["export"]["height_mm"] / float(m.bounds[1][1] - m.bounds[0][1]) if "export" in cfg else None

        def mm(d):                                             # every length in the report also in millimetres
            for kk, vv in list(d.items()):
                if isinstance(vv, dict):
                    mm(vv)
                elif isinstance(vv, list) and vv and isinstance(vv[0], dict):
                    for e_ in vv:
                        mm(e_)
                elif mmu and isinstance(vv, float) and kk.split("_")[0] in ("gap", "depth", "beyond", "limit", "blend") and "share" not in kk:
                    d[kk + "_mm"] = round(vv * mmu, 3)
        mm(rep)
        rep["mm_per_unit"] = round(mmu, 3) if mmu else None
        rep["reins_tied_to_horn"] = REINS
        rep["broken"], rep["pass"] = broken, not broken
        json.dump(rep, open(OUT / "contact.json", "w"), indent=1)
        print("contact:", json.dumps({k_: rep[k_] for k_ in ("seat", "stirrups") if k_ in rep}), flush=True)
        if broken:
            raise SystemExit("CONTACT FAILED (solid.ply and contact.json written, later steps not run):\n  " + "\n  ".join(broken))
        print("contact: all limits met", flush=True)

if "low" in steps:
    import pymeshlab as ml
    import xatlas
    lc = cfg["lowpoly"]
    m = trimesh.load(OUT / "solid.ply")
    m.merge_vertices()
    V = np.array(m.vertices)
    q = np.full(len(V), lc.get("rest_weight", .25))
    for w in lc.get("spheres", []):                            # detail budget: weight inside a sphere (base coordinates)
        q = np.maximum(q, w["weight"] * ss((w["r"] - np.linalg.norm(V - w["centre"], axis=1)) / .05))
    s = ml.MeshSet()
    s.add_mesh(ml.Mesh(V, np.array(m.faces), v_scalar_array=q))
    s.meshing_decimation_quadric_edge_collapse(targetfacenum=lc["tris"], qualityweight=bool(np.ptp(q) > 0),      # equal weights everywhere wreck the collapse
                                               preservenormal=True, preservetopology=True,
                                               optimalplacement=True, planarquadric=True, planarweight=.0005, qualitythr=.4)
    xm = s.current_mesh()
    L = trimesh.Trimesh(xm.vertex_matrix(), xm.face_matrix(), process=False)
    L.remove_unreferenced_vertices()
    at, co, po = xatlas.Atlas(), xatlas.ChartOptions(), xatlas.PackOptions()
    at.add_mesh(np.array(L.vertices), np.array(L.faces).astype(np.uint32), np.array(L.vertex_normals))
    co.max_cost = 4
    po.resolution, po.padding, po.bilinear = lc.get("texture", 2048), 4, True
    at.generate(co, po)
    vm, f, uv = at[0]
    np.savez(OUT / "low.npz", v=np.array(L.vertices), f=np.array(L.faces), uv=uv, fuv=f, vm=vm, n=np.array(L.vertex_normals))
    print(f"RESULT low {len(L.faces)} triangles, {at.chart_count} charts, atlas use {at.utilization:.2f}", flush=True)

if "colour" in steps:
    from PIL import Image
    import trimesh.visual as tv

    def samples(path, n):
        """Coloured surface samples of a textured GLB."""
        g = trimesh.load(ROOT / path, force="mesh", process=False)
        img = np.array(g.visual.material.baseColorTexture.convert("RGB"))
        pts, fi = trimesh.sample.sample_surface(g, n, seed=0)
        b = trimesh.triangles.points_to_barycentric(g.triangles[fi], pts)
        uv = (np.array(g.visual.uv)[g.faces[fi]] * b[..., None]).sum(1)
        px = np.clip((uv[:, 0] * img.shape[1]).astype(int), 0, img.shape[1] - 1)
        py = np.clip(((1 - uv[:, 1]) * img.shape[0]).astype(int), 0, img.shape[0] - 1)
        return pts, img[py, px], np.array(g.face_normals)[fi]

    pb, cb, nb = samples(cfg["base"]["textured"], 4000000)
    if cfg.get("remove"):
        keep = region(cfg["remove"], pb[:, 0], pb[:, 1], pb[:, 2]) < .5
        pb, cb, nb = pb[keep], cb[keep], nb[keep]
    if REINS:                                                  # the old reins' samples leave the base and colour the new ones
        RZ = np.load(OUT / "reins.npz")
        d_, _ = cKDTree(RZ["removed"]).query(pb, distance_upper_bound=.01, workers=-1)
        old = d_ < .006
        rein_p, rein_c, rein_n = pb[old], cb[old], nb[old]
        pb, cb = pb[~old], cb[~old]
        print(f"reins: {old.sum()} base samples on the old reins, median colour {np.median(rein_c, 0).astype(int).tolist()}", flush=True)
    ps, cs, ns = samples(cfg["donor"]["textured"], 4000000)
    hs = cv2.cvtColor(cs[None], cv2.COLOR_RGB2HSV)[0].astype(int)
    DS = {None: (ps, cs, ns, hs)}                              # coloured samples per donor (fills write into their cs)
    for dn_, dc_ in (cfg.get("donors") or {}).items():
        if any(p_.dn == dn_ for p_ in PARTS):
            p_, c_, n_ = samples(dc_["textured"], 4000000)
            DS[dn_] = (p_, c_, n_, cv2.cvtColor(c_[None], cv2.COLOR_RGB2HSV)[0].astype(int))

    def like(lk, w):
        (h0, h1) = lk["hue"]
        hue = (hs[:, 0] >= h0) & (hs[:, 0] <= h1) if h0 <= h1 else (hs[:, 0] >= h0) | (hs[:, 0] <= h1)
        return (w & hue & (hs[:, 1] >= lk.get("sat", [0, 255])[0]) & (hs[:, 1] <= lk.get("sat", [0, 255])[1])
                & (hs[:, 2] >= lk.get("min_value", 0)) & (hs[:, 2] <= lk.get("max_value", 255)))

    TEXFILL = []                                               # fills painted per texel (below), from a pool of real samples
    for fl in cfg.get("fill", []):                             # surfaces the donor's footage never saw (skin under a robe):
        ps, cs, ns, hs = DS[fl.get("donor")]                   # (of the fill's own donor; like() reads hs)
        w = region(fl["region"], ps[:, 0], ps[:, 1], ps[:, 2]) > .5      # one colour, taken from the samples there that
        if "except" in fl:                                     # have the wanted hue, or given outright
            w &= region(fl["except"], ps[:, 0], ps[:, 1], ps[:, 2]) < .5
        if fl.get("paint") == "texture":
            if "pool_donor" in fl:                             # the pool from another donor's samples ("" the main one)
                ps, cs, ns, hs = DS[fl["pool_donor"] or None]
                w = np.ones(len(ps), bool)
            src = region(fl["from"], ps[:, 0], ps[:, 1], ps[:, 2]) > .5 if "from" in fl else w
            ok = like(fl["like"], src)
            n = int(ok.sum())
            if n < 200:
                raise SystemExit(f"fill {fl['what']}: only {n} samples have the wanted colour")
            Pc, Pn = cs[ok].astype(np.float32), ns[ok]
            lum = np.log(Pc.mean(1) + 1)
            A = np.c_[np.ones(n), Pn]
            coef = np.linalg.lstsq(A, lum, rcond=None)[0]          # brightness against the normal: the baked light
            for _ in range(2):                                     # robust: refit without the worst tenth
                res = np.abs(lum - A @ coef)
                keep_ = res <= np.quantile(res, .9)
                coef = np.linalg.lstsq(A[keep_], lum[keep_], rcond=None)[0]
            r2 = 1 - np.var(lum - A @ coef) / np.var(lum)
            shade = lambda nn, c=coef: np.exp(np.clip(nn @ c[1:], -.45, .3))
            base = np.median(Pc / shade(Pn)[:, None], axis=0)
            _, inb = cKDTree(ps[ok]).query(ps[ok], k=32, workers=-1)      # what is left at small scale: the material's grain
            grain = np.clip(Pc / (Pc[inb].mean(1) + 1), .8, 1.25)
            TEXFILL.append(dict(fl=fl, pool=ps[ok], grain=grain, base=base, shade=shade, n=n, donor=fl.get("donor")))
            print("fill (texture)", fl["what"], f"pool {n} samples, base colour {base.astype(int).tolist()}, "
                  f"light fit r2 {r2:.2f}, normal coefficients {np.round(coef[1:], 2).tolist()}", flush=True)
            continue
        if "colour" in fl:
            ref, n = np.array(fl["colour"]), 0
        else:
            ok = like(fl["like"], w)
            n = int(ok.sum())
            if n < 200:
                raise SystemExit(f"fill {fl['what']}: only {n} samples have the wanted colour")
            ref = np.median(cs[ok], axis=0)
        cs[w] = ref
        print("filled", fl["what"], f"{w.mean():.4f} of the donor samples with", np.round(ref).astype(int).tolist(), f"(from {n} samples)", flush=True)
    pd_, cd = [], []
    for part in PARTS:
        ps, cs = DS[part.dn][:2]
        keep = part.weight(ps) > .5
        pd_.append(part.to_base(ps[keep]))
        cd.append(cs[keep])
    hsv = cv2.cvtColor(cb[None], cv2.COLOR_RGB2HSV)[0].astype(np.float32)
    PAINT = [rc for rc in cfg.get("recolour", []) if rc.get("mode") == "paint"]
    hsv0 = hsv.copy() if PAINT else None                      # paint entries select on the colours before any hue shift
    for rc in cfg.get("recolour", []):                         # hue ranges of the base moved to the donor's scheme
        if rc.get("mode") == "paint":
            continue
        h0, h1 = rc["from_hue"]
        hit = (hsv[:, 0] >= h0) & (hsv[:, 0] <= h1) & (hsv[:, 1] >= rc.get("min_sat", 50))
        hsv[hit, 0] = (rc["to_hue"] + (hsv[hit, 0] - (h0 + h1) / 2) * rc.get("spread", .3)) % 180
        hsv[hit, 1] = np.clip(hsv[hit, 1] * rc.get("sat", 1.), 0, 255)
        hsv[hit, 2] = np.clip(hsv[hit, 2] * rc.get("value", 1.), 0, 255)
        print("recoloured", rc.get("what", ""), f"{hit.mean():.3f} of the base samples", flush=True)
    cb = cv2.cvtColor(hsv.astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0]
    if PAINT:                                                  # materials repainted (a chestnut coat to white): coat.py
        from coat import paint
        cb_old = cb.copy()
        cb, PW = paint(PAINT, pb, cb, hsv0, region, log=lambda m_: print(m_, flush=True))
        MK = cb_old.astype(np.float32) * .35                   # the check image: base dimmed, each entry in its colour
        for w_, kc in zip(PW, ([255, 0, 255], [255, 230, 0], [0, 230, 255], [0, 220, 0]) * 4):
            MK = MK * (1 - w_[:, None]) + np.array(kc, np.float32) * w_[:, None]

    L = np.load(OUT / "low.npz")
    TS = cfg["lowpoly"].get("texture", 2048)
    P3, N3, cov = np.zeros((TS, TS, 3), np.float32), np.zeros((TS, TS, 3), np.float32), np.zeros((TS, TS), bool)
    uvp = L["uv"] * [TS, TS] if L["uv"].max() <= 1.5 else L["uv"]
    tri3, triuv, trin = L["v"][L["vm"]][L["fuv"]], uvp[L["fuv"]], L["n"][L["vm"]][L["fuv"]]
    for t3, tu, tn in zip(tri3, triuv, trin):                            # texel centres -> surface points
        x0, y0 = np.floor(tu.min(0)).astype(int) - 1
        x1, y1 = np.ceil(tu.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, TS - 1), min(y1, TS - 1)
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        d = (tu[1, 1] - tu[2, 1]) * (tu[0, 0] - tu[2, 0]) + (tu[2, 0] - tu[1, 0]) * (tu[0, 1] - tu[2, 1])
        if abs(d) < 1e-9:
            continue
        a = ((tu[1, 1] - tu[2, 1]) * (gx - tu[2, 0]) + (tu[2, 0] - tu[1, 0]) * (gy - tu[2, 1])) / d
        b = ((tu[2, 1] - tu[0, 1]) * (gx - tu[2, 0]) + (tu[0, 0] - tu[2, 0]) * (gy - tu[2, 1])) / d
        c = 1 - a - b
        ins = (a >= -.6 / max(x1 - x0, 1)) & (b >= -.6 / max(x1 - x0, 1)) & (c >= -.6 / max(x1 - x0, 1))
        ins = (np.minimum(np.minimum(a, b), c) > -.35)         # a little past the edges: padding for bilinear lookups
        strict = np.minimum(np.minimum(a, b), c) >= 0
        yy, xx = np.nonzero(ins)
        new = strict[yy, xx] | ~cov[yy + y0, xx + x0]
        P3[yy[new] + y0, xx[new] + x0] = (a[yy, xx][new, None] * t3[0] + b[yy, xx][new, None] * t3[1] + c[yy, xx][new, None] * t3[2])
        N3[yy[new] + y0, xx[new] + x0] = (a[yy, xx][new, None] * tn[0] + b[yy, xx][new, None] * tn[1] + c[yy, xx][new, None] * tn[2])
        cov[yy + y0, xx + x0] |= strict[yy, xx] | new
    ys, xs = np.nonzero(cov)
    P, NP = P3[ys, xs], N3[ys, xs]
    NP /= np.linalg.norm(NP, axis=1, keepdims=True) + 1e-9
    del P3, N3
    O = np.load(OUT / "owner.npz")                             # each texel takes its colour from the solid it lies on, not
    ij = np.clip(np.rint((P - O["lo"]) / float(O["h"])).astype(int), 0, np.array(O["own"].shape) - 1)   # from whichever
    who = O["own"][ij[:, 0], ij[:, 1], ij[:, 2]]               # source happens to be nearer (a thigh on a saddle went brown)
    col, dist = np.zeros((len(P), 3), np.float32), np.zeros(len(P))
    for o, (pts_, cols_) in enumerate([(pb, cb)] + list(zip(pd_, cd))):
        w = who == o
        if w.any() and len(pts_):
            d_, i_ = cKDTree(pts_).query(P[w], k=4, workers=-1)
            col[w], dist[w] = cols_[i_].astype(np.float32).mean(1), d_[:, 0]
            if o == 0 and PAINT:
                colm = np.full((len(P), 3), 90, np.float32)    # rider texels plain grey in the check image
                colm[w] = MK[i_].mean(1)
    for o, part in enumerate(PARTS, 1):                        # texture fills, per texel, in the part's donor frame
        w = np.nonzero(who == o)[0]
        if not len(w) or not TEXFILL:
            continue
        q = part.from_base(P[w])
        nd = NP[w] @ part.R                                    # base normal -> donor frame (R is a rotation)
        if part.mx is not None:
            nd[:, 0] *= -1
        for tf in TEXFILL:
            if tf["donor"] != part.dn:
                continue
            fl = tf["fl"]
            wt = region(fl["region"], q[:, 0], q[:, 1], q[:, 2])
            if "except" in fl:
                wt = wt * (1 - region(fl["except"], q[:, 0], q[:, 1], q[:, 2]))
            hit = wt > .01
            if not hit.any():
                continue
            qh, ph = q[hit], tf["pool"]
            pt = fl.get("patch", .03)                          # grain: each patch cell copies a random patch of the pool
            cell = np.floor(qh / pt).astype(np.int64)
            key = ((cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)).astype(np.uint64)
            anchor = ph[(key * np.uint64(2654435761) >> np.uint64(7)) % np.uint64(len(ph))]
            look = anchor + (qh - (cell + .5) * pt)
            if "tree" not in tf:
                tf["tree"] = cKDTree(ph)
            dg, ig = tf["tree"].query(look, k=3, workers=-1)
            g = tf["grain"][ig].mean(1)
            g[dg[:, 0] > pt] = 1.
            g = 1 + fl.get("grain", 1.) * (g - 1)
            fc = tf["base"] * tf["shade"](nd[hit])[:, None] * g
            ww = wt[hit][:, None]
            col[w[hit]] = col[w[hit]] * (1 - ww) + np.clip(fc, 0, 255) * ww
            print(f"fill (texture) {fl['what']}: {hit.sum()} texels on {part.c['name']}", flush=True)
    if REINS:                                                  # new reins: the old reins' colour carried along their length
        w = np.nonzero(who == RID)[0]
        paths = [RZ[k_] for k_ in sorted(k_ for k_ in RZ.files if k_.startswith("path"))]
        pp = np.vstack(paths)
        frac = np.concatenate([np.linspace(0, 1, len(c)) for c in paths])
        side = np.concatenate([np.full(len(c), np.sign(c[len(c) // 3, 0])) for c in paths])
        _, ip = cKDTree(pp).query(P[w], workers=-1)
        lum = np.log(rein_c.astype(np.float32).mean(1) + 1)
        A = np.c_[np.ones(len(lum)), rein_n]
        cf = np.linalg.lstsq(A, lum, rcond=None)[0]
        rshade = lambda nn: np.exp(np.clip(nn @ cf[1:], -.4, .3))
        rbase = rein_c / rshade(rein_n)[:, None]
        for sg in (-1, 1):
            old = np.nonzero(np.sign(rein_p[:, 0]) == sg)[0]
            mine = side[ip] == sg
            if not len(old) or not mine.any():
                continue
            oq = np.argsort(np.argsort(-rein_p[old, 2])) / max(len(old) - 1, 1)    # old reins run from the bit (high z) down
            _, io = cKDTree(oq[:, None]).query(frac[ip[mine]][:, None], k=96, workers=-1)
            col[w[mine]] = rbase[old][io].mean(1) * rshade(NP[w[mine]])[:, None]
        dist[w] = 0
        print(f"reins: {len(w)} texels, light fit {np.round(cf[1:], 2).tolist()}", flush=True)
    don = who > 0
    T = np.zeros((TS, TS, 3), np.float32)
    T[ys, xs] = col
    _, (a, b) = ndi.distance_transform_edt(~cov, return_indices=True)
    img = (T[a, b] + .5).astype(np.uint8)
    cv2.imwrite(str(OUT / "tex.png"), img[..., ::-1])
    names = ["base", "donor"] + [n for n in (cfg.get("donors") or {}) if any(p_.dn == n for p_ in PARTS)]
    num = np.array([1] + [names.index(p_.dn or "donor") + 1 for p_ in PARTS] + [1], np.uint8)          # new reins: the base's
    Tp = np.zeros((TS, TS), np.uint8)
    Tp[ys, xs] = num[who]
    cv2.imwrite(str(OUT / "parts.png"), Tp[a, b])              # which source each spot came from, for judge/light_check.py
    print(f"parts.png: {', '.join(f'{k_} {n_}' for k_, n_ in enumerate(names, 1))}", flush=True)
    m = trimesh.Trimesh(L["v"][L["vm"]], L["fuv"], vertex_normals=L["n"][L["vm"]], process=False)
    uvn = L["uv"] / [TS, TS] if L["uv"].max() > 1.5 else L["uv"]
    m.visual = tv.TextureVisuals(uv=np.c_[uvn[:, 0], 1 - uvn[:, 1]], material=tv.material.PBRMaterial(
        name="figure", baseColorTexture=Image.fromarray(img), metallicFactor=0., roughnessFactor=.85))
    m.export(OUT / "color.glb")
    if PAINT:
        Tm = np.zeros((TS, TS, 3), np.float32)
        Tm[ys, xs] = colm
        imm = (Tm[a, b] + .5).astype(np.uint8)
        cv2.imwrite(str(OUT / "recolour-mask.png"), imm[..., ::-1])
        m.visual = tv.TextureVisuals(uv=np.c_[uvn[:, 0], 1 - uvn[:, 1]], material=tv.material.PBRMaterial(
            name="mask", baseColorTexture=Image.fromarray(imm), metallicFactor=0., roughnessFactor=.85))
        m.export(OUT / "recolour-mask.glb")
    print(f"RESULT colour: {don.mean():.3f} of the texels from the donor, far texels (> 0.02) {(dist > .02).mean():.4f}", flush=True)
