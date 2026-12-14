"""Per-texel maps of a GLB's base-colour atlas: triangle id, 3D position and normal of the surface each texel paints.

    python texel_maps.py <model.glb> <out.npz> [--size N] [--conservative]

Rasterizes every triangle in UV space (cv2.fillPoly with the triangle index, then barycentrics per texel) so later
steps can select texels by where they sit on the model (glTF frame: Y up, front +Z). Texels covered by no
triangle get tri = -1. --conservative also draws each triangle's outline, so every texel a triangle touches is
assigned (use it on a part mesh such as head.glb, where the part should win every texel it samples). Writes tri (int32 HxW), pos (HxWx3 float32), nrm (HxWx3, face normals), size.
"""
import argparse

import cv2
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--size", type=int, default=0)
ap.add_argument("--conservative", action="store_true")
a = ap.parse_args()

m = trimesh.load(a.model, force="mesh")
V, F, UV = np.array(m.vertices), np.array(m.faces), np.array(m.visual.uv)
mat = m.visual.material
img = getattr(mat, "baseColorTexture", None) or mat.image
N = a.size or img.size[0]
SUB = 4  # sub-pixel precision for fillPoly
tri = np.full((N, N), -1, np.int32)
t_uv = UV[F] * N
t_uv[..., 1] = N - t_uv[..., 1]
pts = np.round((t_uv - 0.5) * (1 << SUB)).astype(np.int32)
# larger triangles first so thin slivers drawn later keep their texels
order = np.argsort(-np.abs(np.cross(t_uv[:, 1] - t_uv[:, 0], t_uv[:, 2] - t_uv[:, 0])))
for t in order:
    cv2.fillPoly(tri, [pts[t]], int(t), lineType=cv2.LINE_8, shift=SUB)
    if a.conservative:
        cv2.polylines(tri, [pts[t]], True, int(t), thickness=1, lineType=cv2.LINE_8, shift=SUB)
ys, xs = np.nonzero(tri >= 0)
ids = tri[ys, xs]
P = np.stack([xs + 0.5, ys + 0.5], -1)
A, B, C = t_uv[ids, 0], t_uv[ids, 1], t_uv[ids, 2]
den = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
den = np.where(np.abs(den) < 1e-12, 1e-12, den)
l1 = ((B[:, 1] - C[:, 1]) * (P[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (P[:, 1] - C[:, 1])) / den
l2 = ((C[:, 1] - A[:, 1]) * (P[:, 0] - C[:, 0]) + (A[:, 0] - C[:, 0]) * (P[:, 1] - C[:, 1])) / den
L = np.clip(np.stack([l1, l2, 1 - l1 - l2], -1), 0, None)
L /= np.maximum(L.sum(1, keepdims=True), 1e-9)
pos = np.zeros((N, N, 3), np.float32)
nrm = np.zeros((N, N, 3), np.float32)
pos[ys, xs] = np.einsum("nk,nkd->nd", L, V[F[ids]])
nrm[ys, xs] = m.face_normals[ids]
np.savez_compressed(a.out, tri=tri, pos=pos, nrm=nrm, size=N)
print(f"{len(ids)} texels covered of {N * N} ({len(ids) / N / N:.1%}), {len(np.unique(ids))} of {len(F)} triangles")
