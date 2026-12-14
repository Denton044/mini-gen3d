"""Dump triangle positions, normals and UVs of a GLB (as Blender imports it) to .npz for analysis.

    Blender --background --python dump_mesh.py -- <model.glb> <out.npz>

Arrays: pos (T,3,3) world positions; uv (T,3,2); nrm (T,3) face normals; tex (H,W,4) float base colour if present;
tex_size. Coordinates are Blender world (Z up, figure faces -Y), UV origin bottom-left (Blender convention).
"""
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = os.path.abspath(argv[0]), os.path.abspath(argv[1])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
pos, uvs, nrm = [], [], []
for o in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
    me = o.data
    me.calc_loop_triangles()
    mw = np.array(o.matrix_world)
    co = np.array([v.co[:] for v in me.vertices])
    co = co @ mw[:3, :3].T + mw[:3, 3]
    uvl = me.uv_layers.active.data
    uv = np.array([d.uv[:] for d in uvl])
    tri_v = np.array([t.vertices[:] for t in me.loop_triangles])
    tri_l = np.array([t.loops[:] for t in me.loop_triangles])
    pos.append(co[tri_v])
    uvs.append(uv[tri_l])
    nrm.append(np.array([t.normal[:] for t in me.loop_triangles]) @ mw[:3, :3].T)
out = {"pos": np.concatenate(pos), "uv": np.concatenate(uvs), "nrm": np.concatenate(nrm)}
img = next((i for i in bpy.data.images if i.size[0] > 0), None)
if img is not None:
    w, h = img.size
    out["tex"] = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    out["tex_size"] = np.array([w, h])
np.savez_compressed(dst, **out)
print("dumped", dst, out["pos"].shape)
