"""Draw a character's annotations on its reference art, so whoever placed them can check them.

    python overlay.py <character.json> <out_dir> [--zoom 4]

Writes overlay-front.png (landmarks with names, held-out points hollow, face/side/exclude outlines, jaw polyline,
head rectangle) and overlay-back.png (back box and ellipse) when the back art is annotated, each magnified --zoom x
around the annotated region plus a full-image thumbnail. Colours: landmarks yellow, face green, side cyan, exclude
red, jaw magenta, head rect white, back box orange.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("character")
ap.add_argument("out")
ap.add_argument("--zoom", type=int, default=4)
a = ap.parse_args()
cp = Path(a.character)
c = json.load(open(cp))
root = cp.parent
ann = c.get("annotations", {})
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def draw(img_path, items, name):
    im = Image.open(root / img_path).convert("RGB")
    pts = [p for kind, data, _ in items for p in (data if kind in ("poly", "line") else
           [data[:2], data[2:]] if kind == "rect" else [data])]
    if not pts:
        return
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 25
    x0, y0 = max(int(min(xs)) - pad, 0), max(int(min(ys)) - pad, 0)
    x1, y1 = min(int(max(xs)) + pad, im.width), min(int(max(ys)) + pad, im.height)
    Z = a.zoom
    big = im.crop((x0, y0, x1, y1)).resize(((x1 - x0) * Z, (y1 - y0) * Z), Image.NEAREST)
    d = ImageDraw.Draw(big)
    T = lambda p: ((p[0] - x0) * Z, (p[1] - y0) * Z)
    for kind, data, (col, label) in items:
        if kind == "point":
            X, Y = T(data)
            r = 5
            d.ellipse([X - r, Y - r, X + r, Y + r], outline=col, fill=None if label.endswith("*") else col, width=2)
            d.text((X + 7, Y - 6), label, fill=col)
        elif kind == "poly":
            d.line([T(p) for p in data] + [T(data[0])], fill=col, width=2)
        elif kind == "line":
            d.line([T(p) for p in data], fill=col, width=2)
        elif kind == "rect":
            d.rectangle([T(data[:2]), T(data[2:])], outline=col, width=2)
        elif kind == "ellipse":
            cx, cy, rx, ry = data
            d.ellipse([T((cx - rx, cy - ry)), T((cx + rx, cy + ry))], outline=col, width=2)
    thumb = im.copy()
    td = ImageDraw.Draw(thumb)
    td.rectangle([x0, y0, x1, y1], outline=(255, 255, 0), width=2)
    th = 400
    thumb = thumb.resize((int(im.width * th / im.height), th))
    canvas = Image.new("RGB", (big.width + thumb.width + 10, max(big.height, th)), (40, 40, 40))
    canvas.paste(big, (0, 0))
    canvas.paste(thumb, (big.width + 10, 0))
    canvas.save(out / name)
    print(out / name)


lm = ann.get("front_landmarks", {})
held = set(lm.get("held_out", []))
items = [("point", p, ((255, 230, 0), k + ("*" if k in held else ""))) for k, p in lm.get("points", {}).items()
         if p != "hidden"]
ol = ann.get("outlines", {})
if ol.get("face"):
    items.append(("poly", ol["face"], ((0, 230, 0), "face")))
for poly in ol.get("side", []):
    items.append(("poly", poly, ((0, 220, 255), "side")))
for poly in ol.get("exclude", []):
    items.append(("poly", poly, ((255, 40, 40), "exclude")))
if ol.get("jaw"):
    items.append(("line", ol["jaw"], ((255, 0, 255), "jaw")))
if ann.get("head_rect_px"):
    items.append(("rect", ann["head_rect_px"], ((255, 255, 255), "head")))
draw(c["refs"]["front"], items, "overlay-front.png")
bk = ann.get("back", {})
items = []
if bk.get("box_px"):
    items.append(("rect", bk["box_px"], ((255, 150, 0), "box")))
if bk.get("ellipse_px"):
    items.append(("ellipse", bk["ellipse_px"], ((255, 150, 0), "ellipse")))
if items and c["refs"].get("back"):
    draw(c["refs"]["back"], items, "overlay-back.png")
