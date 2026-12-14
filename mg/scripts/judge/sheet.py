"""Fixed judging render set for one model: head (six views), full figure (four views) and the 128 px gameplay proxy.

    python sheet.py <model.glb> <out_dir> --blender <path> [--head x,y,z,size] [--full x,y,z,size] [--res 768]

--head / --full frame in Blender coordinates (Z up, figure faces -Y): centre and ortho size. mg passes the
character's derived framing so every pass and every variant is rendered identically. Writes out_dir/head/*,
out_dir/full/*, sheet-head.png (ref, l34, lprof / rear, rprof, r34) and sheet-full.png (ref, l34, rear, r34, gameplay).
"""
import argparse
import subprocess
from pathlib import Path

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--blender", required=True)
ap.add_argument("--head", default="-0.03,0.11,0.82,0.34")
ap.add_argument("--full", default="0,0,0,2.1")
ap.add_argument("--res", default="768")
a = ap.parse_args()
out = Path(a.out)
hs = Path(__file__).resolve().parent.parent / "blender" / "head_sheet.py"
HEAD = ["ref", "l34", "lprof", "rear", "rprof", "r34"]
FULL = ["ref", "l34", "rear", "r34"]
for sub, views, frame, extra in (("head", HEAD, a.head, ["--gameplay"]), ("full", FULL, a.full, [])):
    subprocess.run([a.blender, "-b", "--python", str(hs), "--", a.model, str(out / sub), "--modes", "lit",
                    "--views", ",".join(views), "--head", frame, "--res", a.res] + extra,
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def sheet(paths, name, cols, w):
    ims = [Image.open(p).convert("RGB").resize((w, w)) for p in paths]
    rows = (len(ims) + cols - 1) // cols
    s = Image.new("RGB", (cols * w, rows * w), (90, 90, 90))
    for i, im in enumerate(ims):
        s.paste(im, ((i % cols) * w, (i // cols) * w))
    s.save(out / name)


sheet([out / "head" / f"lit_{v}.png" for v in HEAD], "sheet-head.png", 3, 420)
sheet([out / "full" / f"lit_{v}.png" for v in FULL] + [out / "head" / "gameplay.png"], "sheet-full.png", 5, 320)
print(out / "sheet-head.png", out / "sheet-full.png")
