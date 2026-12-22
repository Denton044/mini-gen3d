"""Colour palette preview of an image, for the user's approval before any model is generated or repainted.

    python palette.py <image.png> <out.png> [--k 7] [--title "..."] [--json out.json]

Clusters the figure's pixels (alpha > 200, or not near-white when there is no alpha) in Lab with k-means, then
draws one row per colour group, largest first: its share of the figure, three swatches (shadow, mid, light: the
group's 15th, 50th and 85th luminance percentile) with hex codes, and where it sits on the image (a small mask).
The groups are colours, not named materials: name them in the brief when you show the sheet.
"""
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

src, dst = sys.argv[1], sys.argv[2]
opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
K = int(opt("--k", 7))
im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
if im.ndim == 3 and im.shape[2] == 4:
    fig = im[..., 3] > 200
else:
    fig = (im[..., :3].max(2).astype(int) - im[..., :3].min(2) > 12) | (im[..., :3].mean(2) < 235)
rgb = im[..., 2::-1].astype(np.float32) / 255
lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
px = lab[fig]
step = max(1, len(px) // 400000)
feat = (px[::step] * [0.5, 1, 1]).astype(np.float32)  # hue and chroma count more than shading
_, _, cen = cv2.kmeans(feat, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.3), 4, cv2.KMEANS_PP_CENTERS)
lbl = np.argmin(((px[:, None, :] * [0.5, 1, 1] - cen[None]) ** 2).sum(-1), 1) if len(px) < 3_000_000 else None
if lbl is None:
    lbl = np.concatenate([np.argmin(((c[:, None, :] * [0.5, 1, 1] - cen[None]) ** 2).sum(-1), 1) for c in np.array_split(px, 40)])
order = np.argsort(-np.bincount(lbl, minlength=K))


def to_rgb(c):
    return tuple(int(v) for v in (np.clip(cv2.cvtColor(np.float32(c).reshape(1, 1, 3), cv2.COLOR_Lab2RGB).ravel(), 0, 1) * 255 + 0.5))


RH, W = 150, 1500
sheet = Image.new("RGB", (W, RH * K + 70), (245, 245, 245))
dr = ImageDraw.Draw(sheet)
f1, f2, f3 = (ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", s) for s in (30, 22, 17))
dr.text((20, 18), opt("--title", "Colour palette read from the reference"), fill=(0, 0, 0), font=f1)
full = np.full(fig.shape, -1, np.int32)
full[fig] = lbl
thumb_h = RH - 30
thumb_w = int(thumb_h * fig.shape[1] / fig.shape[0])
rec = []
for row, k in enumerate(order):
    g = px[lbl == k]
    share = len(g) / len(px)
    sw = []
    for q in (15, 50, 85):
        L = np.percentile(g[:, 0], q)
        near = g[np.abs(g[:, 0] - L) < 4]
        sw.append(to_rgb(np.median(near if len(near) else g, 0)))
    hexes = ["#%02x%02x%02x" % c for c in sw]
    rec.append({"share": round(share, 3), "shadow": hexes[0], "mid": hexes[1], "light": hexes[2]})
    y = 70 + row * RH
    dr.text((20, y + 12), f"{row + 1}.  {share * 100:.0f}% of the figure", fill=(0, 0, 0), font=f2)
    for i, (c, hx, name) in enumerate(zip(sw, hexes, ("shadow", "mid", "light"))):
        x = 20 + i * 190
        dr.rectangle([x, y + 44, x + 170, y + 120], fill=c, outline=(0, 0, 0))
        dr.text((x + 4, y + 122), f"{name} {hx}", fill=(0, 0, 0), font=f3)
    where = np.where(full[..., None] == k, (rgb * 255).astype(np.uint8), np.where(fig[..., None], 225, 245).astype(np.uint8))
    sheet.paste(Image.fromarray(where.astype(np.uint8)).resize((thumb_w, thumb_h), Image.LANCZOS), (640, y + 14))
    dr.text((660 + thumb_w, y + 60), "where this colour sits", fill=(90, 90, 90), font=f2)
sheet.save(dst)
if "--json" in sys.argv:
    json.dump(rec, open(opt("--json", ""), "w"), indent=1)
print(json.dumps(rec))
