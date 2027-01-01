"""How much of a print file is thinner than the printer can hold, and where.

    Blender -b --python-exit-code 1 --python walls.py -- <file.stl> <out.json> [base mm, 0] [least mm, 0.4] [samples, 40000]

From spots spread evenly over the figure (everything above the base) a ray goes straight in; the way to the far side is the wall there. Rays that
come out at a slant (sharp tips and edges, which every sword has) do not count as a wall. The same samples are used on
every run. "worst" lists the 3 mm cells with the most thin wall, so it can be found on the figure.
"""
import json
import sys
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
import solid as S  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
base = float(argv[2]) if len(argv) > 2 else 0.0
least = float(argv[3]) if len(argv) > 3 else 0.4
samples = int(argv[4]) if len(argv) > 4 else 40000
START = 0.004  # mm under the surface, so a ray does not meet the triangle it starts from
CELL = 3.0

v, f = S.read_stl(argv[0])
f = f[~S.no_area(f)]
t = v[f]
c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
area = np.linalg.norm(c, axis=1)
weight = area * (t[:, :, 2].mean(1) > (base + .02 if base else -np.inf))
i = np.random.default_rng(0).choice(len(f), samples, p=weight / weight.sum())
at, n = t[i].mean(1), c[i] / area[i][:, None]
tree = BVHTree.FromPolygons(v.tolist(), f.tolist())
wall = np.full(samples, np.inf)
for k, (p, q) in enumerate(zip(at, n)):
    hit, normal, _, dist = tree.ray_cast(Vector(p - q * START), Vector(-q))
    if hit is not None and normal.dot(Vector(q)) < -0.7:
        wall[k] = dist + START
thin = wall < least
cells = {}
for p, w in zip(at[thin], wall[thin]):
    cells.setdefault(tuple(((p // CELL + .5) * CELL).tolist()), []).append(w)
worst = sorted(cells.items(), key=lambda x: -len(x[1]))[:5]
r = {"base_mm": base, "least_mm": least, "samples": samples, "under_least_pct": round(float(thin.mean() * 100), 1),
     "under_0.3_pct": round(float((wall < .3).mean() * 100), 1),
     "worst": [{"near_mm": k, "share_of_thin_pct": round(len(w) / thin.sum() * 100, 1), "median_mm": round(float(np.median(w)), 2)}
               for k, w in worst]}
Path(argv[1]).write_text(json.dumps(r, indent=1))
print("WALLS", json.dumps(r))
