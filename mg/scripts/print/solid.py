"""Shared by the print scripts: read and write STL, and find and mend edges that a slicer would trip over.

Only numpy at the top, so Blender's own Python can import it too. Lengths in mm, z up, underside of the base at z = 0.
"""
import numpy as np

STL = np.dtype([("n", "<f4", 3), ("t", "<f4", (3, 3)), ("a", "<u2")])


def read_stl(path):
    """Binary STL as (vertices, faces), read as a slicer does: corners with equal numbers are one point."""
    with open(path, "rb") as f:
        head = f.read(84)
        if len(head) < 84:
            raise ValueError(f"{path}: not a binary STL")
        n = int(np.frombuffer(head[80:], "<u4")[0])
        body = f.read()
    if len(body) != n * STL.itemsize:
        raise ValueError(f"{path}: not a binary STL (says {n} triangles, holds {len(body) / STL.itemsize:.1f})")
    p = np.frombuffer(body, STL)["t"].reshape(-1, 3) + 0.0  # + 0.0: minus zero and zero are the same place
    key = np.ascontiguousarray(p).view(np.dtype((np.void, 12))).ravel()
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return p[first].astype(np.float64), inv.reshape(-1, 3).astype(np.int64)


def write_stl(path, v, f, name="mini-gen3d, mm, z up"):
    t = np.asarray(v, np.float32)[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    rec = np.zeros(len(f), STL)
    rec["n"], rec["t"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), t
    with open(path, "wb") as o:
        o.write(name.encode()[:80].ljust(80, b" "))
        o.write(np.uint32(len(f)).tobytes())
        o.write(rec.tobytes())


def volume(v, f):
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def no_area(f):
    """Triangles with two corners on the same point."""
    return (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])


def _edges(v, f):
    f = f.astype(np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    s = np.sort(e, 1)
    key, inv, count = np.unique(s[:, 0] * len(v) + s[:, 1], return_inverse=True, return_counts=True)
    return e, key, inv, count


def bad_edges(v, f):
    """Edges not shared by exactly two triangles: (their middles, how many triangles each has)."""
    _, key, _, count = _edges(v, f)
    k = np.nonzero(count != 2)[0]
    return (v[key[k] // len(v)] + v[key[k] % len(v)]) / 2, count[k]


def drop_flat(v, f):
    """Two triangles on the same three points, back to back, hold no volume: both go."""
    s = np.sort(f.astype(np.int64), 1)
    _, inv, count = np.unique(s[:, 0] * len(v) + s[:, 1], return_inverse=True, return_counts=True)
    seen, gone = {}, []
    for i in np.nonzero(count[inv] > 1)[0]:  # only faces that share their two lowest points can match
        a, b, c = f[i]
        way = 1 if int(a < b) + int(b < c) + int(c < a) == 2 else -1
        q = seen.setdefault(tuple(s[i]), {1: [], -1: []})
        if q[-way]:
            gone += [q[-way].pop(), i]
        else:
            q[way].append(i)
    return np.delete(f, gone, 0), len(gone)


def part_edges(v, f, nudge=0.004):
    """Where a solid touches itself along an edge (four faces on it), each side gets its own middle point, moved into
    its own side by nudge mm. Then every edge has two faces again. Returns (v, f, [(flat faces dropped, bad edges)])."""
    v, f, log = np.asarray(v, float), np.asarray(f).copy(), []
    for _ in range(12):
        f, flat = drop_flat(v, f)
        e, _, inv, count = _edges(v, f)
        bad = np.nonzero(count != 2)[0]
        log.append((flat, len(bad)))
        if not len(bad):
            break
        n, by = len(f), {}
        for h in np.nonzero(np.isin(inv, bad))[0]:
            by.setdefault(int(inv[h]), []).append(int(h))
        used, drop, add, new = set(), [], [], []
        for hs in by.values():
            if len(hs) % 2 or any(h % n in used for h in hs):
                continue
            p, q = sorted(map(int, e[hs[0]]))
            axis = (v[q] - v[p]) / (np.linalg.norm(v[q] - v[p]) + 1e-15)
            r = np.cross(axis, [.3, .5, .81])
            r /= np.linalg.norm(r)
            t = np.cross(axis, r)
            around = []
            for h in hs:
                third = int(f[h % n].sum() - p - q)
                d = v[third] - v[p]
                d = d - (d @ axis) * axis
                d /= np.linalg.norm(d) + 1e-15
                around.append((third, np.arctan2(d @ t, d @ r), e[h][0] == p, d))
            up, down = [x for x in around if x[2]], [x for x in around if not x[2]]
            if len(up) != len(down):
                continue
            for x in up:  # its partner across the solid: the first face met turning backwards
                y = min(down, key=lambda y: (x[1] - y[1]) % (2 * np.pi))
                down.remove(y)
                way = x[3] + y[3]
                way = way if (x[1] - y[1]) % (2 * np.pi) < np.pi else -way
                m = len(v) + len(new)
                new.append((v[p] + v[q]) / 2 + nudge * way / (np.linalg.norm(way) + 1e-9))
                add += [(p, m, x[0]), (m, q, x[0]), (q, m, y[0]), (m, p, y[0])]
            used |= {h % n for h in hs}
            drop += [h % n for h in hs]
        if not drop:
            break
        v = np.vstack([v, new])
        f = np.vstack([np.delete(f, drop, 0), np.array(add, f.dtype)])
    return v, f, log
