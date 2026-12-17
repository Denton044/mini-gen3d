"""compare.html: the recording, the old model and the new one turning together, for the user's approval. One file, works offline.

    python compare.py <new export dir> <out.html> [<old export dir>]

three.js comes from MG_THREE (a three package folder), by default the one in the Tabletop repo."""
import base64
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from ttlib import context

cfg, D = context()
new, out = Path(sys.argv[1]), Path(sys.argv[2])
old = Path(sys.argv[3]) if len(sys.argv) > 3 else None
three = Path(os.environ.get("MG_THREE", Path.home() / "personal/tabletop/web/node_modules/three"))
if not three.exists():
    raise SystemExit(f"three.js not found at {three}: set MG_THREE")
b64 = lambda b: base64.b64encode(b).decode()
MODS = {"three-core": "build/three.core.js", "three": "build/three.module.js", "gltf": "examples/jsm/loaders/GLTFLoader.js",
        "bgu": "examples/jsm/utils/BufferGeometryUtils.js", "sku": "examples/jsm/utils/SkeletonUtils.js"}
imports = {}
for name, rel in MODS.items():
    js = (three / rel).read_text()
    for file, to in (("three\\.core", "three-core"), ("BufferGeometryUtils", "bgu"), ("SkeletonUtils", "sku")):
        js = re.sub(r"""(from\s*)['"][^'"]*""" + file + r"""\.js['"]""", rf"\1'{to}'", js)
    imports[name] = "data:text/javascript;base64," + b64(js.encode())

# frames shifted so that the turning axis and the camera's centre row are in the middle of a square
C, cmp_, size = np.load(D / "calib.npz"), cfg.get("compare", {}), max(cfg["crop"][2:])
side, frames = cfg["frames"], []
for t, i in zip(np.degrees(C["th"]) - cfg["camera"]["front_deg"], C["ids"]):
    if abs(t - (np.degrees(C["th"][0]) - cfg["camera"]["front_deg"])) > 362:
        break
    im = cv2.imread(str(D / f"fr/{i:04d}.png"))
    s = side.get("side", 0)
    im = im[side.get("top", 0):side.get("bottom", len(im)), s:im.shape[1] - s]
    A = np.float32([[1, 0, size / 2 - float(C["cx"]) + s], [0, 1, size / 2 - float(C["cy"]) + side.get("top", 0)]])
    im = cv2.warpAffine(im, A, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    frames.append([round(float(t) % 360, 2), "data:image/jpeg;base64," + b64(cv2.imencode(".jpg", im, [1, 86])[1].tobytes())])


def transform(p):
    d = json.load(open(p / "build.json"))["transform_master_to_mm"]
    s, o = d["scale"], d["offset_before_scale"]
    return {"s": s / 1000, "t": [o[0] * s / 1000, (o[2] * s + d["z_add_mm"]) / 1000, -o[1] * s / 1000]}


def glb(p):
    return b64(next(p.glob("*-tabletop.glb")).read_bytes())


x, y, w = cmp_.get("face_view", [size * .35, 0, size * .3])
page = {"f": float(C["f"]), "el": float(C["e"]), "size": size, "new": transform(new), "old": transform(old) if old else None,
        "has_old": bool(old), "old_yaw": cmp_.get("old_yaw", 0), "old_axis": [v / 1000 for v in cmp_.get("old_axis_mm", [0, 0])],
        "face": {"x": x, "y": y, "w": w}}
html = (Path(__file__).parent / "compare.html.tpl").read_text()
for k, v in {"__TITLE__": "Recording, old model, new model" if old else "Recording and new model",
             "__OLDLABEL__": cmp_.get("old_label", "Before this rebuild"), "__IMP__": json.dumps({"imports": imports}),
             "__FR__": json.dumps(frames), "__CFG__": json.dumps(page), "__OLD__": glb(old) if old else "", "__NEW__": glb(new)}.items():
    html = html.replace(k, v)
out.write_text(html)
print(f"RESULT {out} ({len(html) / 1e6:.0f} MB)")
