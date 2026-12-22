"""Fixed judging render set for one model: head (six views), full figure (four views), the 128 px gameplay proxy and
the figure from the game camera (four sides, 52 deg from above).

    python sheet.py <model.glb> <out_dir> --blender <path> [--head x,y,z,size] [--full x,y,z,size] [--res 768]

--head / --full frame in Blender coordinates (Z up, figure faces -Y): centre and ortho size. mg passes the
character's derived framing so every pass and every variant is rendered identically. Writes out_dir/head/*,
out_dir/full/*, out_dir/game/*, sheet-head.png (ref, l34, lprof / rear, rprof, r34), sheet-full.png (ref, l34, rear, r34,
gameplay) and sheet-game.png (game1 to game4 large, and below each the same view about 128 px tall, near table size).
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
GAME = ["game1", "game2", "game3", "game4"]
*c, size = (float(v) for v in a.full.split(","))
WIDE = 1.2  # seen from above, the base's depth adds to the height: a wider frame keeps it whole
game = ",".join(f"{v:.5f}" for v in (*c, size * WIDE))
for sub, views, frame, extra in (("head", HEAD, a.head, ["--gameplay"]), ("full", FULL, a.full, []),
                                 ("game", GAME, game, [])):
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
T, SMALL = 480, 160
s = Image.new("RGB", (4 * T, T + SMALL), (90, 90, 90))
for i, v in enumerate(GAME):
    im = Image.open(out / "game" / f"lit_{v}.png").convert("RGB")
    s.paste(im.resize((T, T), Image.LANCZOS), (i * T, 0))
    s.paste(im.resize((SMALL, SMALL), Image.LANCZOS), (i * T + (T - SMALL) // 2, T))
s.save(out / "sheet-game.png")
print(out / "sheet-head.png", out / "sheet-full.png", out / "sheet-game.png")
