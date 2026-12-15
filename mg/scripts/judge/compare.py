"""Blind comparison sheet for face-study variants.

    python compare.py <art.png> <out dir> name=render_dir [name=render_dir ...] [--crop x0,y0,x1,y1] [--seed 7]
        [--cols lit_ref,lit_l34,lit_r34,lit_lprof,lit_rear]

Each render_dir is a head_sheet.py output (e.g. a judge run's head/ folder: lit_*.png, gameplay.png). <art.png> is the
character's front reference, cropped to --crop (source px) for the reference column. Rows are shuffled with the seed and
labelled with letters only; the letter -> variant key goes to comparison-key.json, which is opened after scoring.
Row: original art crop (reference, same on every row) | the --cols views | gameplay 1:1 head crop magnified 4x
nearest. mg compare fills the arguments from the character.
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
args = [x for x in sys.argv[3:] if "=" in x and not x.startswith("--") and "," not in x.split("=", 1)[0]]
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
items = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in args]
random.Random(seed).shuffle(items)
T = 260
font = ImageFont.load_default(size=16)
src = Image.open(sys.argv[1])
crop = [int(v) for v in (sys.argv[sys.argv.index("--crop") + 1] if "--crop" in sys.argv else "163,38,297,172").split(",")]
bg = Image.new("RGBA", src.size, (0, 0, 0, 255))
bg.alpha_composite(src.convert("RGBA"))
ref = bg.convert("RGB").crop(tuple(crop)).resize((T, T), Image.LANCZOS)
cols = (sys.argv[sys.argv.index("--cols") + 1] if "--cols" in sys.argv else "lit_ref,lit_l34,lit_r34,lit_lprof,lit_rear").split(",")
W = 60 + T * (len(cols) + 2)
H = 30 + len(items) * (T + 8)
sheet = Image.new("RGB", (W, H), (240, 240, 240))
d = ImageDraw.Draw(sheet)
for c, name in enumerate(["original"] + cols + ["gameplay head 4x"]):
    d.text((60 + c * T + 4, 6), name, fill=(0, 0, 0), font=font)
key = {}
for r, (name, rd) in enumerate(items):
    letter = chr(ord("P") + r)
    key[letter] = {"variant": name, "renders": str(rd)}
    y = 30 + r * (T + 8)
    d.text((20, y + T // 2), letter, fill=(0, 0, 0), font=ImageFont.load_default(size=28))
    sheet.paste(ref, (60, y))
    for c, v in enumerate(cols):
        sheet.paste(Image.open(rd / f"{v}.png").convert("RGB").resize((T, T), Image.LANCZOS), (60 + (c + 1) * T, y))
    gp = Image.open(rd / "gameplay.png").convert("RGB")
    a = gp.convert("L").point(lambda v: 255 if v < 110 or v > 140 else 0).getbbox() or (0, 0, gp.size[0], gp.size[1])
    hp = json.load(open(rd / "camera-map.json"))["cameras"]["gameplay"].get("head_px") \
        if (rd / "camera-map.json").exists() else None
    if hp:  # projected head centre (head_sheet.py); older renders fall back to the top of the silhouette
        cx, cy = int(round(hp[0])), int(round(hp[1]))
        box = (cx - 16, cy - 16, cx + 16, cy + 16)
    else:
        cx = (a[0] + a[2]) // 2
        box = (cx - 16, a[1] - 2, cx + 16, a[1] + 30)
    head = gp.crop(box).resize((T, T), Image.NEAREST)
    sheet.paste(head, (60 + (len(cols) + 1) * T, y))
sheet.save(out / "comparison.png")
json.dump({"seed": seed, "key": key}, open(out / "comparison-key.json", "w"), indent=1)
print("rows:", "".join(key), "->", out / "comparison.png")
