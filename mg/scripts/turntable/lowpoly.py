"""Decimate solid.ply to the triangle budget, keeping detail where lowpoly.weights say, and unwrap it -> low.npz."""
import numpy as np
import pymeshlab as ml
import trimesh
import xatlas

from ttlib import context, in_boxes, ss

cfg, D = context()
lc = cfg["lowpoly"]
m = trimesh.load(D / "solid.ply")
m.merge_vertices()
V, fc, fr = np.array(m.vertices), np.array(lc["face"]["centre"]), lc["face"]["r"]
q = np.full(len(V), lc.get("rest_weight", .25))
q = np.maximum(q, lc["face"].get("weight", 1.) * ss((fr - np.linalg.norm((V - fc) / [1, 1.2, 1], axis=1)) / .05))
for w in lc.get("weights", []):
    q = np.maximum(q, w["weight"] * in_boxes(V, [w]))
s = ml.MeshSet()
s.add_mesh(ml.Mesh(V, np.array(m.faces), v_scalar_array=q))
s.meshing_decimation_quadric_edge_collapse(targetfacenum=lc["figure_tris"], qualityweight=True, preservenormal=True, preservetopology=True,
                                           optimalplacement=True, planarquadric=True, planarweight=.0005, qualitythr=.4)
x = s.current_mesh()
L = trimesh.Trimesh(x.vertex_matrix(), x.face_matrix(), process=False)
L.remove_unreferenced_vertices()
at, co, po = xatlas.Atlas(), xatlas.ChartOptions(), xatlas.PackOptions()
at.add_mesh(np.array(L.vertices), np.array(L.faces).astype(np.uint32), np.array(L.vertex_normals))
co.max_cost = 4
po.resolution, po.padding, po.bilinear = lc.get("texture", 2048), 4, True
at.generate(co, po)
vm, f, uv = at[0]
np.savez(D / "low.npz", v=np.array(L.vertices), f=np.array(L.faces), uv=uv, fuv=f, vm=vm, n=np.array(L.vertex_normals))
face = int((np.linalg.norm(L.triangles_center - fc, axis=1) < .12).sum())
print(f"RESULT {len(L.faces)} triangles ({face} in the face), {len(L.split(only_watertight=False))} piece(s), "
      f"{at.chart_count} charts, atlas use {at.utilization:.2f}")
