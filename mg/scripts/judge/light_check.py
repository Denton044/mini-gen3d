"""Light check for a model built from two or more parts: do all of them carry the same painted light?

    python light_check.py <model.glb> <out_dir> --parts parts.png --names rider,horse [--before old.glb]

A miniature's colour map holds painted light. Parts from different sources (a captured horse under a painted rider)
each bring their own, and a preview lamp hides whose light is wrong. This reads the colour map alone:

- each part is split into materials, each material gets its usual lightness, and what is left is the light painted on
  it. A material ends only where the part's colours have a gap: a brown that runs from near black on the back to bright
  on the belly without a gap is one brown under a light from below;
- light.png shows the colours and, beside them, that light alone in grey. All parts must look like one plaster cast
  under one lamp. Look at it every time: the numbers only catch what is plainly wrong;
- light.json holds the numbers, in steps of lightness (Lab L, 0 to 100). From what one part's materials gain under open
  sky and lose in shade follows what the same light would do to the materials of the other, and the other way round. A
  material that gains or loses much less is lit by something else, and no part's light may lean to a side of its own.
  Exit code 1 when a part does not follow (LIMITS), 2 when a part could not be measured.

Not measured: whether a part is too dark as a whole. A dark brown and a brown in poor light give the same numbers, so
compare leather with leather and black with black by eye (light.json lists every material).

--parts is a picture in the colour map's layout whose grey level is the part number (1, 2, ...; 0 is left out);
kitbash/join.py writes one. Without it every mesh of the file is a part. Glowing spots are left out (dark red in the
picture). y is up, the model faces +z.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.optimize import nnls

# Steps of lightness a material may stay behind, and two parts may lean apart. Inside one figure painted in one light
# the materials differ by up to about 2 (open sky) and 3 (shade). Too much gain is no fault: that is shine.
LIMITS = {"open_sky": 5.0, "shade": 7.0, "lean": 6.0}
NEAR_BLACK = 20.0  # darker materials are judged, but do not set the measure: how shiny a black is varies too much
SHINY = 5.0        # nor does one with so many steps more between sky and shade than its part's usual material (steel)
MEASURE = 0.10     # share of the model's surface from which a part's light is a measure for the others
LARGE = 0.05       # share of the model from which a material is judged by itself, else its part is judged as a whole
SMALL = 0.03       # a part with less of the model's surface than this is only shown
PASS = 0.65        # parts a leather grip from a steel head, keeps a coat whole that runs from dark back to bright belly
N_POINTS, N_SKY, GRID, SEED = 1_200_000, 56, 384, 7
VIEWS, SIZE = [(25, 8), (90, 8), (200, 25), (34, 52)], 460  # front, her left, behind, game camera


def step(v, a, b):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def read(glb, parts_png):
    """Points spread evenly over the surface: place, normal, colour (sRGB 0..1), part number, glowing or not."""
    meshes = [m for m in trimesh.load(glb, process=False).dump() if len(m.faces)]
    area, largest = np.array([m.area for m in meshes]), int(np.argmax([len(m.faces) for m in meshes]))
    out = []
    for i, m in enumerate(meshes):
        n = int(N_POINTS * area[i] / area.sum())
        face = np.searchsorted(np.cumsum(m.area_faces), np.random.default_rng(SEED).random(n) * m.area)
        f = m.faces[np.minimum(face, len(m.faces) - 1)]
        r = np.random.default_rng(SEED + 1).random((n, 2))
        s = np.sqrt(r[:, 0])
        corner = np.c_[1 - s, s * (1 - r[:, 1]), s * r[:, 1]]

        def mix(a):
            return np.einsum("nij,ni->nj", np.asarray(a, float)[f], corner)
        nor, uv, mat = mix(m.vertex_normals), mix(m.visual.uv), m.visual.material
        nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-12

        def look(im):
            im = np.asarray(im)
            h, w = im.shape[:2]
            return im[((1 - uv[:, 1]) % 1 * h).astype(int) % h, (uv[:, 0] % 1 * w).astype(int) % w]
        if mat.baseColorTexture is None:
            raise SystemExit(f"{glb}: mesh {i + 1} has no colour map")
        col, glow = look(mat.baseColorTexture.convert("RGB")) / 255.0, np.zeros(n, bool)
        if mat.emissiveTexture is not None:
            glow = look(mat.emissiveTexture.convert("RGB")).max(1) > 24
        part = np.full(n, 0 if parts_png else i + 1)
        if parts_png and i == largest:
            part = look(cv2.imread(str(parts_png), cv2.IMREAD_GRAYSCALE)).astype(int)
        out.append((mix(m.vertices), nor, col, part, glow))
    return [np.concatenate(a) for a in zip(*out)]


def sky(p, n):
    """Light from above that reaches each point: 1 = an open upright wall, less in hollows and below, more on tops."""
    k = np.arange(N_SKY) + 0.5
    y, turn = 1 - 1.72 * k / N_SKY, np.pi * (1 + 5 ** 0.5) * k
    dirs = np.c_[np.cos(turn) * np.sqrt(1 - y * y), y, np.sin(turn) * np.sqrt(1 - y * y)]
    weight = np.where(y > 0, 0.34 + 0.66 * y, 0.16)
    q, tot = p - (p.min(0) + p.max(0)) / 2, np.zeros(len(p))
    rad = np.linalg.norm(q, axis=1).max() * 1.03
    cell = 2 * rad / GRID
    for d, w in zip(dirs, weight):
        a = np.cross(d, [0, 1, 0.0131])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)

        def at(x):
            i, j = (np.clip((x @ v + rad) / cell, 0, GRID - 1).astype(int) for v in (a, b))
            return i * GRID + j
        front = np.full(GRID * GRID, -9e9)
        np.maximum.at(front, at(q), q @ d)
        cos = np.clip(n @ d, 0, 1)
        j = np.nonzero(cos > 0.02)[0]
        x = q[j] + n[j] * 2.2 * cell
        tot[j] += w * cos[j] * (1 - step(front[at(x)] - x @ d, 0.6 * cell, 3.0 * cell))
    walls = [(weight * np.clip(dirs @ np.array(v, float), 0, 1)).sum()
             for v in ((1, 0, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1))]
    return tot / np.mean(walls)


def materials(lab):
    """Material number of each point. Points are counted in a grid of tint (two axes) and lightness. A material is a
    hill of those counts; two hills are one unless the pass between them is clearly lower than the smaller hill."""
    tint = lab[:, 1:] / (lab[:, :1] + 16)  # the same for one colour in light and in shade
    n = np.array([60, 60, 42])
    ix = np.clip(np.c_[(tint + 1.4) / 0.05, lab[:, 0] / 2.5], 0, n - 1).astype(int)
    ix = np.ravel_multi_index(ix.T, n)
    h = ndi.gaussian_filter(np.bincount(ix, minlength=n.prod()).reshape(n).astype(float), (1, 1, 1.4)).ravel()
    order = np.argsort(-h)[:int((h > 1e-4 * h.max()).sum())]
    around27 = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3)
    near = [int(d @ [n[1] * n[2], n[2], 1]) for d in around27 if d.any()]
    hill, over = np.full(len(h), -1), []

    def top(i):
        while over[i] != i:
            i = over[i]
        return i
    peak = []
    for b in order:  # from the highest count down: a new hill, or the slope of one, or a pass between two
        around = {top(hill[b + d]) for d in near if 0 <= b + d < len(h) and hill[b + d] >= 0}
        if not around:
            hill[b] = len(over)
            over.append(len(over))
            peak.append(h[b])
            continue
        first, *others = sorted(around, key=lambda i: -peak[i])
        hill[b] = first
        for i in others:
            if h[b] > PASS * peak[i]:
                over[i] = first
    hill = np.array([top(i) if i >= 0 else -1 for i in hill]).reshape(n)
    hill = hill[tuple(ndi.distance_transform_edt(hill < 0, return_distances=False, return_indices=True))]
    group = hill.ravel()[ix]
    for g in np.unique(group):  # no painted light lifts a colour this far: white socks that run into black legs
        w = group == g
        group[w & (lab[:, 0] > np.median(lab[w, 0]) + 32)] = len(over) + g
    return group


def examine(glb, parts_png, names):
    p, n, col, part, glow = read(glb, parts_png)
    light = sky(p, n)
    lab = cv2.cvtColor(col.astype(np.float32)[None], cv2.COLOR_RGB2Lab)[0].astype(float)
    relief, report, all_of_it = np.full(len(p), np.nan), {}, int(((part > 0) & ~glow).sum())
    for i in np.unique(part[part > 0]):
        j = np.nonzero((part == i) & ~glow)[0]
        name = names[i - 1] if i <= len(names) else f"part {i}"
        group, mats = materials(lab[j]) if len(j) else [], []
        for g in np.unique(group):
            q = j[group == g]
            wall = (light[q] > 0.75) & (light[q] < 1.2)
            if len(q) < 0.012 * len(j) or wall.sum() < 200:
                continue
            usual = np.median(lab[q[wall], 0])
            relief[q] = lab[q, 0] - usual

            def median(where):
                return round(float(np.median(relief[q][where])), 1) if where.sum() > 200 else None
            rgb = (np.median(col[q[wall]], axis=0) * 255).round().astype(int)
            mats.append({"colour": "#%02x%02x%02x" % tuple(rgb), "lightness": round(float(usual), 1),
                         "of_part": round(len(q) / len(j), 3), "of_model": round(len(q) / all_of_it, 3),
                         "open_sky": median(light[q] > 1.2), "shade": median((light[q] > 0.05) & (light[q] < 0.45))})
        mats.sort(key=lambda m: -m["of_part"])
        report[name] = {"of_model": round(len(j) / all_of_it, 3), "materials": mats,
                        "lean": dict.fromkeys(("left", "front"))}  # + = brighter there than light from above explains
        q = j[np.isfinite(relief[j])]
        if len(q) > 2000:
            a = np.c_[np.ones(len(q)), np.interp(light[q], [0, 0.4, 1, 1.8], [-2, -0.85, 0.05, 0.75]), n[q]]
            c = np.linalg.lstsq(a, np.clip(relief[q], -30, 30), rcond=None)[0]
            for k, side in ((0, "left"), (2, "front")):  # only where the part has surface facing both ways
                if min((n[q, k] > 0.5).mean(), (n[q, k] < -0.5).mean()) > 0.1:
                    report[name]["lean"][side] = round(float(2 * c[2 + k]), 1)
    return p, col, relief, part, glow, report


def luminance(lightness):
    return ((np.asarray(lightness, float) + 16) / 116) ** 3


def expected(part):
    """What this part's light does to a material of a given lightness: its gain under open sky, its loss in shade.
    Where the part cannot tell, the milder of two readings is asked for."""
    use = [m for m in part["materials"] if m["of_part"] >= 0.05 and m["lightness"] >= NEAR_BLACK]
    use = sorted(((m["open_sky"] or 0) - (m["shade"] or 0), i, m) for i, m in enumerate(use))
    usual = np.searchsorted(np.cumsum([m["of_part"] for *_, m in use]), sum(m["of_part"] for *_, m in use) / 2)
    use = [m for contrast, _, m in use if contrast <= use[usual][0] + SHINY]
    up, down = ([m for m in use if m[key] is not None] for key in ("open_sky", "shade"))
    gain = loss = None
    if up:
        w = np.sqrt([m["of_part"] for m in up])
        base, lit = luminance([m["lightness"] for m in up]), luminance([m["lightness"] + m["open_sky"] for m in up])
        if base.max() > 1.8 * base.min():  # a dark and a pale material tell multiplied light from added shine
            times, shine = nnls(np.c_[w, w / base], w * lit / base)[0]
            readings = [(times, shine)]
        else:                              # either all multiplied or all shine
            readings = [(np.average(lit / base, weights=w ** 2), 0), (1, np.average(lit - base, weights=w ** 2))]

        def gain(m):
            y = min(t * luminance(m["lightness"]) + c for t, c in readings)
            return float(116 * np.cbrt(y) - 16 - m["lightness"])
    if down:
        w = [m["of_part"] for m in down]
        steps = float(np.average([m["shade"] for m in down], weights=w))
        share = float(np.average([m["shade"] / (m["lightness"] + 16) for m in down], weights=w))

        def loss(m):                       # as many steps from every colour (painted) or the same share (captured)
            return max(steps, share * (m["lightness"] + 16))
    return {"open_sky": gain, "shade": loss}


def compare(report):
    """Every part by the light of every large part. Returns the rows, the parts too small to judge, the unmeasured."""
    small = [k for k, v in report.items() if v["of_model"] < SMALL]
    rest = [k for k in report if k not in small]
    big = [k for k in rest if report[k]["of_model"] >= MEASURE] or rest[:1]
    rows = []

    def row(part, what, of, by, value, wanted, limit, both_ways=False):
        behind = abs(value - wanted) if both_ways else (wanted - value) * np.sign(limit)
        rows.append({"part": part, "what": what, "material": of, "by_the_light_of": by, "is": round(value, 1),
                     "expected": round(wanted, 1), "limit": abs(limit), "ok": bool(behind <= abs(limit))})
    for a in big:
        light = expected(report[a])
        for b in rest:
            if a == b:
                continue
            large = [m for m in report[b]["materials"] if m["of_model"] >= LARGE]
            for key, what, sign in (("open_sky", "under open sky", 1), ("shade", "in shade", -1)):
                if light[key] is None:
                    continue
                for m in large:
                    if m[key] is not None:
                        row(b, what, m["colour"], a, m[key], light[key](m), sign * LIMITS[key])
                some = [m for m in report[b]["materials"] if m["of_part"] >= 0.1 and m[key] is not None]
                if not large and some:
                    w = [m["of_part"] for m in some]
                    row(b, what, "all of it", a, float(np.average([m[key] for m in some], weights=w)),
                        float(np.average([light[key](m) for m in some], weights=w)), sign * LIMITS[key])
            if b in big[:big.index(a)]:
                continue                   # the lean of this pair is already compared
            for side, v in report[b]["lean"].items():
                other = report[a]["lean"][side]
                if v is not None and other is not None:
                    row(b, f"leans to the {side}", "all of it", a, v, other, LIMITS["lean"], both_ways=True)
    met = {r["part"] for r in rows} | {r["by_the_light_of"] for r in rows}
    return rows, small, [k for k in rest if k not in met] if len(rest) > 1 else []


def picture(p, c, az, el):
    """The points seen from one side without any lamp, in the colour c (0..1)."""
    a, e = np.radians([az, el])
    f = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    r = np.array([np.cos(a), 0, -np.sin(a)])
    s = np.c_[p @ r, -(p @ np.cross(f, r))]
    lo, hi = s.min(0), s.max(0)
    px = (hi - lo).max() * 1.06 / SIZE
    x, y = (((s - (lo + hi) / 2) / px + SIZE / 2).astype(int)).T
    k, z = y * SIZE + x, p @ f
    front = np.full(SIZE * SIZE, -9e9)
    np.maximum.at(front, k, z)
    front = cv2.dilate(front.reshape(SIZE, SIZE), np.ones((3, 3))).ravel()  # no far side showing through the gaps
    ok = (z > front[k] - 6 * px) & np.isfinite(c[:, 0])
    num = np.bincount(k[ok], minlength=SIZE * SIZE).reshape(SIZE, SIZE).astype(np.float32)
    im = np.stack([np.bincount(k[ok], c[ok, i], SIZE * SIZE) for i in range(3)], 1).reshape(SIZE, SIZE, 3)
    im = (im / np.maximum(num, 1)[..., None]).astype(np.float32)
    have = (num > 0).astype(np.float32)
    near = cv2.blur(have, (5, 5))
    hole = (have == 0) & (near > 0.45)
    im[(have == 0) & ~hole] = 0.30
    im[hole] = (cv2.blur(im * have[..., None], (5, 5)) / np.maximum(near, 1e-6)[..., None])[hole]
    return (np.clip(im, 0, 1) * 255).round().astype(np.uint8)[..., ::-1]


def as_grey(relief, glow):
    """The light alone: mid grey = the material's usual lightness, brighter and darker as painted; glowing spots red."""
    y = ((np.clip(50 + 1.3 * relief, 0, 100) + 16) / 116) ** 3
    y = np.where(y > 0.0031308, 1.055 * np.maximum(y, 1e-9) ** (1 / 2.4) - 0.055, 12.92 * y)
    return np.where(glow[:, None], [0.35, 0.05, 0.05], y[:, None])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--parts")
    ap.add_argument("--names", default="")
    ap.add_argument("--before", help="an older file with the same layout, shown above the new one")
    o = ap.parse_args()
    out, rows, res = Path(o.out), [], {}
    out.mkdir(parents=True, exist_ok=True)
    for tag, glb in ([("before", o.before)] if o.before else []) + [("now", o.model)]:
        p, col, relief, part, glow, report = examine(glb, o.parts, [s for s in o.names.split(",") if s])
        if len(report) < 2:
            raise SystemExit(f"{glb}: only one part found; name the parts with --parts")
        seen, small, silent = compare(report)
        code = 1 if not all(r["ok"] for r in seen) else 2 if silent else 0
        verdict = ("one light" if seen else "nothing large enough to compare", "DIFFERENT LIGHT",
                   f"NOT MEASURED: {', '.join(silent)}; judge light.png by eye")[code]
        res[tag] = {"file": Path(glb).name, "verdict": verdict, "too_small_to_judge": small, "parts": report,
                    "compared": seen}
        print(f"{tag}: {verdict}" + (f" (too small to judge: {', '.join(small)})" if small else ""))
        for r in seen:
            print(f"  {'ok ' if r['ok'] else 'BAD'} {r['part']} {r['material']} {r['what']}".ljust(44)
                  + f"{r['is']:+6.1f}, by the light of the {r['by_the_light_of']} {r['expected']:+6.1f}"
                  + f" (limit {r['limit']:.0f} apart)")
        w = part > 0
        grey = as_grey(relief, glow)
        rows.append(np.hstack([picture(p[w], col[w], *v) for v in VIEWS]
                              + [cv2.medianBlur(picture(p[w], grey[w], *v), 3) for v in VIEWS]))
    cv2.imwrite(str(out / "light.png"), np.vstack(rows))
    (out / "light.json").write_text(json.dumps(res, indent=1))
    print(out / "light.png")
    sys.exit(code)


if __name__ == "__main__":
    main()
