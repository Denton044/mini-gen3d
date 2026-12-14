"""Cut a region (head) out of a painted GLB with its UVs, plus the matching crop of the reference art.

    python head_cut.py <full.glb> <art.png> <fit_dir> <out_dir> --rect x0,y0,x1,y1

--rect is in art pixels (x0,y0 top-left, x1,y1 bottom-right). <fit_dir>/camera.json is fit_camera.py's
orthographic fit (gltf x = (px - tx)/s, gltf y = (ty - py)/s). A triangle is kept when all three vertices lie
inside the rectangle's x range and above its bottom edge (the top edge is ignored, so the crown is never cut).
Writes head.glb (submesh with UVs and texture), head_face_index.npy (triangle indices into full.glb),
head-cut.json, ref-head-src.png (the crop of the art). The outputs feed paint_variant.py and transfer_head.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("full")
ap.add_argument("art")
ap.add_argument("fit")
ap.add_argument("out")
ap.add_argument("--rect", required=True, help="x0,y0,x1,y1 in art pixels")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

x0p, y0p, x1p, y1p = [int(v) for v in a.rect.split(",")]
cam = json.load(open(Path(a.fit) / "camera.json"))["params"]
if abs(cam.get("roll_rad", 0)) > 0.01:
    raise SystemExit(f"camera roll {cam['roll_rad']:.3f} rad: rectangle mapping assumes no roll")
gx = lambda px: (px - cam["tx"]) / cam["s"]
gy = lambda py: (cam["ty"] - py) / cam["s"]
xr = [gx(x0p), gx(x1p)]
ymin = gy(y1p)

full = trimesh.load(a.full, force="mesh")
V, F = np.array(full.vertices), np.array(full.faces)
P = V[F]
keep = ((P[..., 0] >= xr[0]) & (P[..., 0] <= xr[1]) & (P[..., 1] >= ymin)).all(1)
idx = np.nonzero(keep)[0]
if not len(idx):
    raise SystemExit("no triangles inside the rectangle")
head = full.submesh([idx], append=True)
head.export(out / "head.glb")
np.save(out / "head_face_index.npy", idx)
Image.open(a.art).crop((x0p, y0p, x1p, y1p)).save(out / "ref-head-src.png")
info = {"rect_art_px": [x0p, y0p, x1p, y1p], "rect_gltf": {"x": xr, "y_min": ymin}, "faces": int(len(idx)),
        "full": a.full, "art": a.art, "fit": a.fit}
json.dump(info, open(out / "head-cut.json", "w"), indent=1)
print(json.dumps(info))
