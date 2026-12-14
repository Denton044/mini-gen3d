"""UV coverage of the face region: texel density, texels across the eyes, islands, overlaps, sharing.

    python uv_coverage.py <mesh.npz from dump_mesh.py> <out_dir> --face cx,cz,rx,rz --eyes x1,z1,x2,z2 [--atlas N]

Face region = triangles whose centroid lies in the ellipse (cx,cz,rx,rz) in the front (X,Z) plane, whose normal
faces the front camera (n . -Y > 0.2), and that are the front-most surface along -Y at that spot (hair behind the
face and the back of the head are excluded with a coarse depth test).
--atlas N rescales measurements to an N x N atlas (default: the texture's own size).
Writes uv-face.png (atlas with face triangles highlighted, eyes in green), uv-checker-face.png and uv.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

npz, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
args = sys.argv[3:]


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default


cx, cz, rx, rz = map(float, opt("--face").split(","))
ex1, ez1, ex2, ez2 = map(float, opt("--eyes").split(","))
d = np.load(npz)
pos, uv, nrm = d["pos"], d["uv"], d["nrm"]
tex = d["tex"] if "tex" in d else None
N = int(opt("--atlas", d["tex_size"][0] if "tex_size" in d else 1024))

cen = pos.mean(1)
area3 = 0.5 * np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1)
e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
area_uv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) * N * N  # texels^2

# coarse front-most test on a 2 mm grid in X,Z: keep triangles within 1.5 cm of the front-most surface
g = 0.004
ix = np.floor((cen[:, 0] - cen[:, 0].min()) / g).astype(int)
iz = np.floor((cen[:, 2] - cen[:, 2].min()) / g).astype(int)
key = ix * 100000 + iz
front_y = {}
for k, y in zip(key, cen[:, 1]):
    if y < front_y.get(k, 9):
        front_y[k] = y
fy = np.array([front_y[k] for k in key])
in_ell = ((cen[:, 0] - cx) / rx) ** 2 + ((cen[:, 2] - cz) / rz) ** 2 <= 1
facing = -nrm[:, 1] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9) > 0.2
frontmost = cen[:, 1] < fy + 0.015
face = in_ell & facing & frontmost
fa3, fauv = area3[face].sum(), area_uv[face].sum()
density = float(np.sqrt(fauv / fa3))  # texels per scene unit (linear)


def near(x, z, r=0.012):
    return face & ((cen[:, 0] - x) ** 2 + (cen[:, 2] - z) ** 2 < r * r)


eye_span = float(np.hypot(ex2 - ex1, ez2 - ez1))
eye_tris = near(ex1, ez1) | near(ex2, ez2)
eye_density = float(np.sqrt(area_uv[eye_tris].sum() / max(area3[eye_tris].sum(), 1e-12)))
# outer-corner span ~ centre span * 1.45 (adult proportions: eye width ~ 0.45 of centre distance each side)
outer_span = eye_span * 1.45

# islands among face triangles: connect triangles sharing a UV edge
fidx = np.nonzero(face)[0]
q = np.round(uv[fidx] * 1e5).astype(np.int64)
edges = {}
rows, cols = [], []
for t, tri in enumerate(q):
    for a, b in ((0, 1), (1, 2), (2, 0)):
        k = tuple(sorted((tuple(tri[a]), tuple(tri[b]))))
        if k in edges:
            rows.append(edges[k]); cols.append(t)
        else:
            edges[k] = t
n_isl, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(fidx),) * 2),
                                  directed=False)
isl_area = np.bincount(lab, weights=area_uv[fidx])
eye_isl = sorted(set(lab[np.isin(fidx, np.nonzero(eye_tris)[0])]))

# coverage counts over the whole atlas (overlap / sharing check): a texel counts for a triangle when its centre
# lies inside it (barycentric test), so neighbours sharing an edge are not double counted
cnt = np.zeros((N, N), np.uint16)
facemask = np.zeros((N, N), np.uint8)
islmap = np.full((N, N), -1, np.int32)
P = np.stack([uv[..., 0] * N, (1 - uv[..., 1]) * N], -1)  # image coords, origin top-left
fpos = {t: i for i, t in enumerate(fidx)}
for t in range(len(P)):
    a, b, c = P[t]
    x0, y0 = np.maximum(np.floor(P[t].min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(P[t].max(0)).astype(int) + 1, N)
    if x1 <= x0 or y1 <= y0:
        continue
    X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(den) < 1e-12:
        continue
    l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
    l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
    ins = (l1 >= 0) & (l2 >= 0) & (1 - l1 - l2 >= 0)
    cnt[y0:y1, x0:x1] += ins.astype(np.uint16)
    if face[t]:
        facemask[y0:y1, x0:x1] |= ins.astype(np.uint8)
        islmap[y0:y1, x0:x1][ins] = lab[fpos[t]]
overlap_face_px = int(((cnt > 1) & (facemask > 0)).sum())
face_px = int((facemask > 0).sum())
used_px = int((cnt > 0).sum())

res = {"mesh": str(npz), "atlas": N, "face_ellipse": [cx, cz, rx, rz], "eyes_xz": [ex1, ez1, ex2, ez2],
       "face_triangles": int(face.sum()), "face_area_scene_units2": float(fa3), "face_uv_texels2": float(fauv),
       "face_density_texels_per_unit": density, "eye_region_density_texels_per_unit": eye_density,
       "eye_centre_span_units": eye_span, "eye_centre_span_texels": eye_span * eye_density,
       "eye_outer_span_texels_est": outer_span * eye_density,
       "face_share_of_atlas": face_px / (N * N), "atlas_used_fraction": used_px / (N * N),
       "face_px": face_px, "face_px_overlapping_other_triangles": overlap_face_px,
       "face_islands": int(n_isl), "face_island_areas_texels2_top5": sorted(isl_area.tolist(), reverse=True)[:5],
       "islands_touching_eyes": [int(i) for i in eye_isl],
       "figure_height_units": float(pos[..., 2].max() - pos[..., 2].min())}
json.dump(res, open(out / "uv.json", "w"), indent=1)

# images: atlas with face highlighted and eye triangles green
if tex is not None:
    base = (np.flipud(tex[..., :3]) * 255).astype(np.uint8)
    base = cv2.resize(base, (N, N), interpolation=cv2.INTER_NEAREST)
else:
    base = np.full((N, N, 3), 40, np.uint8)
rng = np.random.default_rng(1)
cols = rng.integers(70, 255, (max(n_isl, 1), 3))
vis = np.zeros((N, N, 3), np.uint8)
vis[islmap >= 0] = cols[islmap[islmap >= 0]]
for t in np.nonzero(eye_tris)[0]:
    cv2.fillConvexPoly(vis, np.round(P[t]).astype(np.int32), (60, 255, 60))
cv2.imwrite(str(out / "uv-face.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
ys, xs = np.nonzero(facemask)
if len(xs):
    pad = 16
    crop = vis[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
    s = max(1, 512 // max(crop.shape[:2]))
    cv2.imwrite(str(out / "uv-face-crop.png"),
                cv2.cvtColor(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
print(json.dumps({k: res[k] for k in ("face_triangles", "face_density_texels_per_unit", "eye_centre_span_texels",
                                      "eye_outer_span_texels_est", "face_share_of_atlas", "atlas_used_fraction",
                                      "face_islands", "face_px_overlapping_other_triangles")}, indent=1))
