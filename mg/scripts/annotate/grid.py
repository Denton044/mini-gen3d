"""Gridded, magnified crop of a reference image, for reading pixel coordinates off by eye (LLM or person).

    python grid.py <image.png> <out.png> [--rect x0,y0,x1,y1] [--zoom 8] [--step 5] [--label 10]

Nearest-neighbour magnification so pixels stay square; thin grid lines every --step source pixels, heavier lines
and coordinate labels (source pixels, origin top-left) every --label. Transparent areas show as a checkerboard.
Coordinates read off this sheet are source pixels of the full image, not of the crop.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("out")
ap.add_argument("--rect")
ap.add_argument("--zoom", type=int, default=8)
ap.add_argument("--step", type=int, default=5)
ap.add_argument("--label", type=int, default=10)
a = ap.parse_args()
im = Image.open(a.image).convert("RGBA")
x0, y0, x1, y1 = [int(v) for v in a.rect.split(",")] if a.rect else (0, 0, im.width, im.height)
crop = im.crop((x0, y0, x1, y1))
w, h = crop.size
Z = a.zoom
chk = np.indices((h, w)).sum(0) % 2
bg = Image.fromarray(np.where(chk[..., None], 200, 150).astype(np.uint8).repeat(3, 2))
bg.paste(crop, (0, 0), crop)
big = bg.resize((w * Z, h * Z), Image.NEAREST)
M = 40  # margin for labels
canvas = Image.new("RGB", (w * Z + M, h * Z + M), (255, 255, 255))
canvas.paste(big, (M, M))
d = ImageDraw.Draw(canvas)
for x in range(x0 - x0 % a.step, x1 + 1, a.step):
    if x < x0:
        continue
    X = M + (x - x0) * Z
    major = x % a.label == 0
    d.line([(X, M), (X, M + h * Z)], fill=(255, 0, 0) if major else (255, 160, 160), width=1)
    if major:
        d.text((X + 1, 2), str(x), fill=(0, 0, 0))
for y in range(y0 - y0 % a.step, y1 + 1, a.step):
    if y < y0:
        continue
    Y = M + (y - y0) * Z
    major = y % a.label == 0
    d.line([(M, Y), (M + w * Z, Y)], fill=(255, 0, 0) if major else (255, 160, 160), width=1)
    if major:
        d.text((2, Y + 1), str(y), fill=(0, 0, 0))
canvas.save(a.out)
print(f"{a.out}: source rect {x0},{y0},{x1},{y1} at {Z}x")
