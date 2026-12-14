"""Share of thin neighbours per triangle: tells ears and spikes (thin all round) from internal-layer hits (a thin
reading surrounded by thick skull).

    python thinfrac.py <mesh.glb> <thickness.npy> <out.npy> [--thin 0.06] [--radius 0.02]

thickness.npy comes from blender/thickness.py on the same mesh (same triangle order). For each triangle: the share of
triangles whose centroid lies within --radius (glTF units) and whose thickness is below --thin. hair_fix.py
--thinfrac treats a thin triangle with a share under 0.5 as thick.
"""
import argparse

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("mesh")
ap.add_argument("thickness")
ap.add_argument("out")
ap.add_argument("--thin", type=float, default=0.06)
ap.add_argument("--radius", type=float, default=0.02)
a = ap.parse_args()
m = trimesh.load(a.mesh, force="mesh")
c = m.triangles_center
t = np.load(a.thickness)
t = np.where(np.isfinite(t), t, 9.0)
assert len(t) == len(c), f"thickness has {len(t)} values, mesh {len(c)} triangles"
thin = t < a.thin
nb = cKDTree(c).query_ball_point(c, a.radius)
frac = np.array([thin[n].mean() for n in nb], np.float32)
np.save(a.out, frac)
print(f"thin {int(thin.sum())}, isolated (<0.5) {int((thin & (frac < 0.5)).sum())}")
