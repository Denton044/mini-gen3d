"""A colour print file from a print shape and a painted model: <out>.3mf and <out>-obj.zip, one colour per triangle.

    python colour.py <solid.stl> <painted.npz|painted.ply> <out> [--slim 800000] [--most 1350000] [--base 3.0]

The print shape often differs from the painted one (thicker heels, fuller hair, a base), so each triangle takes the
colour of the painted surface nearest to it that faces the same way. The painted model must stand in the STL's own
place: mm, z up. The .npz holds v (points), f (triangles) and col (linear RGB, 0 to 1, per point); a .ply carries
its colours per point.

- One colour per triangle makes borders jagged where triangles are large (flat blades, cloth). Edges across which the
  paint changes are halved until they are short. New points lie on the old edges: the shape does not change.
- --slim first brings the triangle count down (needs pymeshlab: uv sync --group print). Print services have limits.
- Triangles lower than --base with no paint near them get --base-colour, its top --ground-colour.
- Both files are read back and compared, triangle by triangle.

Stops when the shape is not closed, or when the paint is missing (all one colour, or black): a file with no colours
passes every check on its shape. Look at the result as well.
"""
import argparse
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import solid as S  # noqa: E402

# shortest edge (mm) still halved, and the step in colour (0 to 1, any channel) that asks for it
ROUNDS = ((.16, .10), (.11, .10), (.075, .12), (.055, .14), (.050, .16))
NEAR = 0.10   # mm: paint further away than this belongs to something else
LEVELS = 63   # colours are rounded to this many steps per channel, to keep the list of colours short
TYPES = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
         '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
         '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
RELS = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')


def srgb(c):
    return np.where(c < .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


def linear(c):
    return np.where(c < .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)


def hexcolour(h):
    return linear(np.array([int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]) / 255)


def read_paint(path):
    if str(path).endswith(".npz"):
        z = np.load(path)
        return z["v"].astype(float), z["f"].astype(np.int64), np.clip(z["col"].astype(float), 0, 1)
    import trimesh
    m = trimesh.load(path, process=False)
    if m.visual.kind != "vertex":
        raise SystemExit(f"{path}: no colours per point")
    return np.asarray(m.vertices, float), np.asarray(m.faces), linear(m.visual.vertex_colors[:, :3] / 255)


def slim(path, target):
    try:
        import pymeshlab
    except ImportError:
        raise SystemExit("--slim needs pymeshlab: uv sync --group print")
    s = pymeshlab.MeshSet()
    s.load_new_mesh(str(path))
    s.meshing_merge_close_vertices(threshold=pymeshlab.PureValue(1e-6))
    if s.current_mesh().face_number() > target:
        s.meshing_decimation_quadric_edge_collapse(targetfacenum=target, qualitythr=.4, preservetopology=True,
                                                   preservenormal=True, optimalplacement=True)
    m = s.current_mesh()
    return m.vertex_matrix().astype(float), m.face_matrix().astype(np.int64)


def refine(v, f, tree, paint, most):
    """Halve the edges across which the paint changes. paint is sRGB per point of the tree."""
    for shortest, step in ROUNDS:
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        key, inv = np.unique(e[:, 0] * len(v) + e[:, 1], return_inverse=True)
        a, b = v[key // len(v)], v[key % len(v)]
        length = np.linalg.norm(b - a, axis=1)
        k = np.nonzero(length > shortest)[0]
        hi, lo, far = np.full((len(k), 3), -9.), np.full((len(k), 3), 9.), np.zeros(len(k))
        for t in (.02, .26, .5, .74, .98):
            d, i = tree.query(a[k] + t * (b[k] - a[k]), workers=-1)
            hi, lo, far = np.maximum(hi, paint[i]), np.minimum(lo, paint[i]), np.maximum(far, d)
        on = k[((hi - lo).max(1) > step) & (far < NEAR)]
        on = on[np.argsort(-length[on])[:max((most - len(f)) // 2, 0)]]
        if not len(on):
            continue
        new = np.full(len(key), -1)
        new[on] = len(v) + np.arange(len(on))
        v = np.vstack([v, (a[on] + b[on]) / 2])
        m = new[inv].reshape(3, -1).T  # the new point on edges 01, 12, 20
        n = (m >= 0).sum(1)
        out = [f[n == 0]]
        for r in range(3):
            turn = [r, (r + 1) % 3, (r + 2) % 3]
            g, h = f[:, turn], m[:, turn]
            s = (n == 1) & (h[:, 0] >= 0)
            x, y = g[s], h[s]
            out += [np.c_[x[:, 0], y[:, 0], x[:, 2]], np.c_[y[:, 0], x[:, 1], x[:, 2]]]
            s = (n == 2) & (h[:, 2] < 0)
            x, y = g[s], h[s]
            out += [np.c_[y[:, 0], x[:, 1], y[:, 1]], np.c_[x[:, 0], y[:, 0], y[:, 1]], np.c_[x[:, 0], y[:, 1], x[:, 2]]]
        x, y = f[n == 3], m[n == 3]
        out += [np.c_[x[:, 0], y[:, 0], y[:, 2]], np.c_[y[:, 0], x[:, 1], y[:, 1]], np.c_[y[:, 2], y[:, 1], x[:, 2]], y]
        f = np.concatenate(out).astype(np.int64)
    return v, f


def colours(v, f, pv, pf, pc, tree, base, base_colour, ground_colour):
    """Linear colour per triangle, and how far its paint came from."""
    n = np.cross(pv[pf[:, 1]] - pv[pf[:, 0]], pv[pf[:, 2]] - pv[pf[:, 0]])
    pn = np.stack([np.bincount(pf.ravel(), np.repeat(n[:, i], 3), len(pv)) for i in range(3)], 1)
    pn /= np.linalg.norm(pn, axis=1, keepdims=True) + 1e-12
    t = v[f]
    c = t.mean(1)
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-15
    d, i = tree.query(c, k=min(6, len(pv)), workers=-1)
    w = np.maximum(np.einsum("ijk,ik->ij", pn[i], fn), 0) ** 2 + 1e-4  # paint that faces the same way
    w /= (d + .01) ** 2
    w /= w.sum(1, keepdims=True)
    col = (pc[i] * w[..., None]).sum(1)
    if base:
        low = (c[:, 2] < base + .02) & (d[:, 0] > NEAR)
        col[low] = base_colour
        col[low & (fn[:, 2] > .7) & (c[:, 2] > base - .1)] = ground_colour
        return col, d[~low, 0]
    return col, d[:, 0]


def pack(out, v, f, pal, idx):
    name = Path(out).name
    pts, tri = v.tolist(), f.tolist()
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
           'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
           'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02" requiredextensions="m"><resources>'
           '<m:colorgroup id="2">' + "".join('<m:color color="#%02X%02X%02XFF"/>' % tuple(p) for p in pal.tolist())
           + '</m:colorgroup><object id="1" type="model" pid="2" pindex="0"><mesh><vertices>'
           + "".join('<vertex x="%.4f" y="%.4f" z="%.4f"/>' % tuple(p) for p in pts) + '</vertices><triangles>'
           + "".join('<triangle v1="%d" v2="%d" v3="%d" pid="2" p1="%d"/>' % (*q, k) for q, k in zip(tri, idx.tolist()))
           + '</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
    with zipfile.ZipFile(f"{out}.3mf", "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.writestr("[Content_Types].xml", TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", xml)
    side = int(np.ceil(np.sqrt(len(pal))))
    im = np.zeros((side, side, 3), np.uint8)
    im.reshape(-1, 3)[:len(pal)] = pal
    png = io.BytesIO()
    Image.fromarray(im).resize((side * 8, side * 8), Image.NEAREST).save(png, "PNG")
    k = np.arange(len(pal))
    uv = np.stack([(k % side + .5) / side, 1 - (k // side + .5) / side], 1)
    obj = (f"mtllib {name}.mtl\no figure\n" + "".join("v %.4f %.4f %.4f\n" % tuple(p) for p in pts)
           + "".join("vt %.6f %.6f\n" % tuple(p) for p in uv.tolist()) + "usemtl paint\n"
           + "".join("f %d/%d %d/%d %d/%d\n" % (a, t, b, t, c, t) for (a, b, c), t in zip((f + 1).tolist(), (idx + 1).tolist())))
    with zipfile.ZipFile(f"{out}-obj.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.writestr(f"{name}.obj", obj)
        z.writestr(f"{name}.mtl", f"newmtl paint\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd {name}.png\n")
        z.writestr(f"{name}.png", png.getvalue())


def read_back(out):
    """Corners and colours per triangle, from the 3MF and from the OBJ."""
    name = Path(out).name
    x = zipfile.ZipFile(f"{out}.3mf").read("3D/3dmodel.model").decode()
    pal = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in re.findall(r'color="#(\w{6})FF"', x)])
    t = np.array(re.findall(r'v1="(\d+)" v2="(\d+)" v3="(\d+)" pid="2" p1="(\d+)"', x), int)
    z = zipfile.ZipFile(f"{out}-obj.zip")
    o = z.read(f"{name}.obj").decode()
    g = np.array(re.findall(r"^f (\d+)/(\d+) (\d+)/\d+ (\d+)/\d+", o, re.M), int)
    uv = np.array(re.findall(r"^vt (\S+) (\S+)", o, re.M), float)
    im = np.asarray(Image.open(io.BytesIO(z.read(f"{name}.png"))))
    q = uv[g[:, 1] - 1]
    c = im[((1 - q[:, 1]) * im.shape[0]).astype(int), (q[:, 0] * im.shape[1]).astype(int)]
    return (t[:, :3], pal[t[:, 3]]), (g[:, [0, 2, 3]] - 1, c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stl")
    ap.add_argument("painted")
    ap.add_argument("out", help="path without an ending")
    ap.add_argument("--slim", type=int, default=0, help="triangles to come down to first (0: keep all)")
    ap.add_argument("--most", type=int, default=1350000, help="triangles at the end, at most")
    ap.add_argument("--base", type=float, default=0.0, help="height of the base in mm")
    ap.add_argument("--base-colour", default="#191919")
    ap.add_argument("--ground-colour", default="#5B4C3D")
    a = ap.parse_args()
    v, f = slim(a.stl, a.slim) if a.slim else S.read_stl(a.stl)
    f = f[~S.no_area(f)]
    v, f, _ = S.part_edges(v, f)
    pv, pf, pc = read_paint(a.painted)
    paint = srgb(pc)
    if paint.max() < .25 or np.ptp(paint, axis=0).max() < .02:
        raise SystemExit(f"{a.painted}: the colours are missing (all one colour, or black)")
    tree = cKDTree(pv)
    before, n0 = S.volume(v, f), len(f)
    v, f = refine(v, f, tree, paint, a.most)
    left = len(S.bad_edges(v, f)[0])
    if left:
        raise SystemExit(f"{a.stl}: {left} bad edges, so it is not closed: run check.py first")
    col, far = colours(v, f, pv, pf, pc, tree, a.base, hexcolour(a.base_colour), hexcolour(a.ground_colour))
    q = np.clip(np.round(srgb(col) * LEVELS), 0, LEVELS).astype(int)
    key, idx = np.unique(q @ [(LEVELS + 1) ** 2, LEVELS + 1, 1], return_inverse=True)
    n = LEVELS + 1
    pal = np.round(np.stack([key // n ** 2, key // n % n, key % n], 1) * 255 / LEVELS).astype(np.uint8)
    pack(a.out, v, f, pal, idx)
    m, o = read_back(a.out)
    same = all(np.array_equal(x, y) for x, y in zip(m, o)) and np.array_equal(m[0], f) and np.array_equal(m[1], pal[idx])
    r = {"triangles_in": n0, "triangles": len(f), "colours": len(pal), "size_mm": np.ptp(v, axis=0).round(2).tolist(),
         "volume_change_mm3": round(S.volume(v, f) - before, 4), "files_agree": bool(same),
         "paint_from_mm": dict(zip(("median", "p99", "most"), np.percentile(far, [50, 99, 100]).round(3).tolist()))}
    Path(f"{a.out}.json").write_text(json.dumps(r, indent=1))
    print("COLOUR", json.dumps(r))
    if not same:
        raise SystemExit("the 3MF and the OBJ do not agree")


if __name__ == "__main__":
    main()
