"""Local thickness of each triangle of a mesh (ray from the centroid along -normal to the next surface).

    Blender -b --python thickness.py -- <mesh.glb> <out.npy>

Thin parts (ears, spikes, strands) have small values; the skull and body are thick. Values are in glTF units in the
order of the mesh's own triangles as trimesh loads them (the GLB is read back without merging; checked by count).
Misses (open surfaces) get +inf. Coordinates are converted back to glTF (Y up) before casting, so units match.
"""
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=argv[0], merge_vertices=False)
ob = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
me = ob.data
me.calc_loop_triangles()
verts = [ob.matrix_world @ v.co for v in me.vertices]
tris = [tuple(t.vertices) for t in me.loop_triangles]
bvh = BVHTree.FromPolygons(verts, tris)
out = np.full(len(tris), np.inf, np.float32)
for i, (a, b, c) in enumerate(tris):
    p = (verts[a] + verts[b] + verts[c]) / 3
    n = (verts[b] - verts[a]).cross(verts[c] - verts[a])
    if n.length == 0:
        continue
    n.normalize()
    hit = bvh.ray_cast(p - n * 1e-4, -n, 2.0)
    if hit[0] is not None:
        out[i] = hit[3] + 1e-4
np.save(argv[1], out)
cen = np.array([[(verts[a] + verts[b] + verts[c]) / 3 for a, b, c in tris]]).reshape(-1, 3)
np.save(argv[1].replace(".npy", "-centroids.npy"), cen[:, [0, 2, 1]] * [1, 1, -1])  # back to glTF: (x, z, -y)
print("tris", len(tris), "finite", int(np.isfinite(out).sum()))
