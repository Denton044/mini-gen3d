"""Is a print file sound? Closed, one body, and standing on its own feet.

    python check.py <file.stl> [--base 3.0] [--fix] [--out check.json]

- closed: every edge has exactly two triangles, with corners joined the way a slicer joins them;
- bodies: one is wanted. More are loose bits; a body turned inside out is a hollow inside the figure;
- balance: the figure above --base (the height of its base in mm, 0 for none) must have its centre of mass over the
  outline of what touches the base. "inside" is the distance to that outline in mm, negative when it would tip over.

--fix parts edges where the solid touches itself and writes the file again. Holes are not filled.
Exit code 1 when the file is not one closed body. Balance is only reported: glued to a base, a leaning figure stands.
Thin walls: walls.py (Blender). None of this replaces a look at the slicer or a test print.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

sys.path.insert(0, str(Path(__file__).parent))
import solid as S  # noqa: E402

SOLE = 0.15  # mm above the base that count as touching it


def bodies(v, f):
    """Volume of every separate body, largest first."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), (len(v),) * 2), directed=False)
    t = v[f]
    vol = np.bincount(lab[f[:, 0]], np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6)
    used = np.bincount(lab[f[:, 0]]) > 0
    return sorted(vol[used].tolist(), key=abs, reverse=True)


def above(v, f, z0):
    """The triangles above height z0, cut where they cross it."""
    z = v[:, 2] - z0
    t, h = v[f], z[f]
    up = h > 0
    n = up.sum(1)
    out = [t[n == 3]]
    for k in range(3):  # turned so that the corner that is alone on its side comes first
        i = [k, (k + 1) % 3, (k + 2) % 3]
        for alone in (True, False):
            s = (n == (1 if alone else 2)) & (up[:, k] == alone)
            a, b, c = t[s][:, i].transpose(1, 0, 2)
            ha, hb, hc = h[s][:, i].T
            p = a + (b - a) * (ha / (ha - hb))[:, None]
            q = a + (c - a) * (ha / (ha - hc))[:, None]
            out += [np.stack([a, p, q], 1)] if alone else [np.stack([p, b, c], 1), np.stack([p, c, q], 1)]
    return np.concatenate(out)


def balance(v, f, base):
    t = above(v, f, base) - [0, 0, base]
    if not len(t):
        return None
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))  # seen from a point of the cut, the cut adds nothing
    com = (t.sum(1) / 4 * vol[:, None]).sum(0) / vol.sum()
    p = t.reshape(-1, 3)
    p = p[p[:, 2] < SOLE][:, :2]
    try:
        hull = ConvexHull(p)
    except (QhullError, ValueError):
        return None
    inside = -float((hull.equations[:, :2] @ com[:2] + hull.equations[:, 2]).max())
    return {"centre_of_mass_mm": (com + [0, 0, base]).round(2).tolist(), "inside_mm": round(inside, 2),
            "contact_mm": np.ptp(p, axis=0).round(1).tolist()}


def check(v, f, base=0.0):
    flat = S.no_area(f)
    g = f[~flat]
    at, count = S.bad_edges(v, g)
    b = bodies(v, g)
    return {"triangles": len(f), "without_area": int(flat.sum()), "bad_edges": len(at),
            "bad_edges_at": at[:6].round(2).tolist(), "bad_edges_have": count[:6].tolist(),
            "bodies": len(b), "body_volumes_mm3": [round(x, 3) for x in b[:6]],
            "size_mm": np.ptp(v[np.unique(g)], axis=0).round(2).tolist(), "volume_mm3": round(S.volume(v, g), 1),
            "balance": balance(v, g, base), "ok": not len(at) and len(b) == 1 and b[0] > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stl")
    ap.add_argument("--base", type=float, default=0.0, help="height of the base in mm")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    v, f = S.read_stl(a.stl)
    r = check(v, f, a.base)
    if a.fix and (r["bad_edges"] or r["without_area"]):
        before = r["bad_edges"]
        v, f, _ = S.part_edges(v, f[~S.no_area(f)])
        S.write_stl(a.stl, v, f)
        v, f = S.read_stl(a.stl)
        r = check(v, f, a.base) | {"bad_edges_before_fix": before}
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
    b = r["balance"]
    print(f"{Path(a.stl).name}: {r['triangles']:,} triangles, {' x '.join(map(str, r['size_mm']))} mm, {r['volume_mm3']} mm3\n"
          f"  closed: {'yes' if not r['bad_edges'] else str(r['bad_edges']) + ' bad edges, first at ' + str(r['bad_edges_at'][:3])}"
          + (f" ({r['bad_edges_before_fix']} mended)" if "bad_edges_before_fix" in r else "")
          + f"\n  bodies: {r['bodies']}" + (f", volumes {r['body_volumes_mm3']}" if r["bodies"] > 1 else "")
          + (f"\n  balance: centre of mass {abs(b['inside_mm'])} mm {'inside' if b['inside_mm'] > 0 else 'OUTSIDE'} the feet"
             if b else "\n  balance: nothing touches the base"))
    sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
