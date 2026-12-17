"""Signed distance of a closed or open mesh on the merge grid (inside negative, clipped at 0.03)."""
import numpy as np
import trimesh
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

BAND, FAR = 9, .03


class Grid:
    def __init__(self, box, h):
        self.lo, self.h = np.array(box[0], float), h
        self.n = np.ceil((np.array(box[1], float) - self.lo) / h).astype(int) + 1

    def axes(self):
        a = [(np.arange(k) * self.h + l).astype(np.float32) for k, l in zip(self.n, self.lo)]
        return a[0][:, None, None], a[1][None, :, None], a[2][None, None, :]

    def inside(self, V, F):
        """Occupancy from signed crossings along every z column."""
        T = (V[F] - self.lo) / self.h
        sg = np.sign(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum())
        mn = np.ceil(T[:, :, :2].min(1) - 1e-9).astype(int)
        w = (np.floor(T[:, :, :2].max(1)).astype(int) - mn + 1).clip(0)
        cnt = w[:, 0] * w[:, 1]
        t = np.repeat(np.arange(len(F)), cnt)
        k = np.arange(len(t)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ix = mn[t, 0] + k % np.maximum(w[t, 0], 1)
        iy = mn[t, 1] + k // np.maximum(w[t, 0], 1)
        A, B, C = T[t, 0], T[t, 1], T[t, 2]
        px, py = ix + 1.3e-4, iy + 2.7e-4                     # off the grid lines, so no column hits an edge exactly
        den = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1)
        u = ((px - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (py - A[:, 1])) / den
        v = ((B[:, 0] - A[:, 0]) * (py - A[:, 1]) - (px - A[:, 0]) * (B[:, 1] - A[:, 1])) / den
        ok &= (u >= 0) & (v >= 0) & (u + v <= 1)
        ok &= (ix >= 0) & (iy >= 0) & (ix < self.n[0]) & (iy < self.n[1])
        z = A[:, 2] + u * (B[:, 2] - A[:, 2]) + v * (C[:, 2] - A[:, 2])
        s = np.sign(den) * sg
        X = np.zeros(self.n, np.float32)
        np.add.at(X, (ix[ok], iy[ok], np.clip(np.ceil(z[ok]).astype(int), 0, self.n[2] - 1)), -s[ok])
        X = np.cumsum(X, 2)
        bad = np.abs(X[:, :, -1]) > .5                        # columns through a hole
        r = X > .5
        r[bad] = False
        return ndi.median_filter(r.astype(np.uint8), 3) > 0, int(bad.sum())

    def sdf(self, V, F, samples=5000000):
        """Sign from the crossings, distance from the plane of the nearest surface sample."""
        V, F = close_holes(V, F)
        o, bad = self.inside(V, F)
        m = trimesh.Trimesh(V, F, process=False)
        if m.volume < 0:
            m.invert()
        pts, fi = trimesh.sample.sample_surface(m, samples, seed=0)
        b = trimesh.triangles.points_to_barycentric(m.triangles[fi], pts)
        nn = (m.vertex_normals[m.faces[fi]] * b[..., None]).sum(1)
        nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
        band = ndi.binary_dilation(o, iterations=BAND) & ~ndi.binary_erosion(o, iterations=BAND)
        q = np.stack(np.nonzero(band), 1)
        w = q * self.h + self.lo
        d, i = cKDTree(pts).query(w, workers=-1)
        plane = np.abs(((w - pts[i]) * nn[i]).sum(1))
        d = np.where(d < .004, np.maximum(plane, np.sqrt(np.maximum(d * d - .0012 ** 2, 0)) * .7), d)
        r = np.where(o, -FAR, FAR).astype(np.float32)
        r[tuple(q.T)] = np.clip(np.where(o[tuple(q.T)], -d, d), -FAR, FAR)
        return r, bad


def close_holes(V, F):
    """Fan every open border loop to its centre."""
    m = trimesh.Trimesh(V, F, process=False)
    m.remove_unreferenced_vertices()
    m.merge_vertices()
    uq, c = np.unique(m.edges_sorted, axis=0, return_counts=True)
    border = set(map(tuple, uq[c == 1]))
    nxt = dict(tuple(t) for t in m.edges if tuple(sorted(t)) in border)
    seen, nf, vs = set(), [], list(np.array(m.vertices))
    for s in list(nxt):
        loop, q = [], s
        while q in nxt and q not in seen:
            seen.add(q)
            loop.append(q)
            q = nxt[q]
        if len(loop) > 2:
            vs.append(np.mean([vs[i] for i in loop], 0))
            nf += [(loop[(i + 1) % len(loop)], loop[i], len(vs) - 1) for i in range(len(loop))]
    return np.array(vs), np.vstack([m.faces, np.array(nf, int).reshape(-1, 3)])
