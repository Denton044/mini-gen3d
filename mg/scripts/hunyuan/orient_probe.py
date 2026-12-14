"""Render the paint pipeline's own camera-0 and camera-2 normal maps for orientation candidates.

    <hunyuan venv python> orient_probe.py <shape.glb> <reference.png> <out.png>

Candidates: as-is, rot180 (about the vertical axis), zflip (glTF z -> -z, winding reversed). The reference is
recentered the way the paint pipeline does it and shown first so silhouettes can be compared side by side.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

HY = Path(os.environ.get("MG_HUNYUAN", Path.home() / "personal/gen3d/hunyuan3d-mlx"))  # set by mg (config tools.hunyuan)
sys.path.insert(0, str(HY))
from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender  # noqa: E402

shape, ref, out = sys.argv[1:4]


def orient(mesh, how):
    m = mesh.copy()
    if how == "rot180":
        m.vertices[:, [0, 2]] *= -1
    elif how == "zflip":
        m.vertices[:, 2] *= -1
        m.faces = np.ascontiguousarray(m.faces[:, ::-1])
    return m


base = trimesh.load(shape, force="mesh")
r = MeshRender(default_resolution=512, texture_size=1024, raster_mode="mtl")
tiles = []
refim = Image.open(ref)
a = np.array(refim)[..., 3]
ys, xs = np.nonzero(a)
crop = refim.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
w, h = crop.size
sq = int(max(w * 1.4, h * 1.4))
canvas = Image.new("RGBA", (sq, sq), (255, 255, 255, 255))
canvas.paste(crop, ((sq - w) // 2, (sq - h) // 2), crop)
tiles.append(canvas.convert("RGB").resize((256, 256)))
for how in ("asis", "rot180", "zflip"):
    r.load_mesh(orient(base, how))
    for az in (0, 180):
        n = r.render_normal(0, az, use_abs_coor=True, return_type="pl")
        tiles.append(n.convert("RGB").resize((256, 256)))
sheet = Image.new("RGB", (256 * len(tiles), 256), "white")
for i, t in enumerate(tiles):
    sheet.paste(t, (i * 256, 0))
sheet.save(out)
print("tiles: reference | asis az0, az180 | rot180 az0, az180 | zflip az0, az180 ->", out)
