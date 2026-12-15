"""Cut the figure out of a reference image: the two files every character needs.

    <hunyuan python> cutout.py <image> <refs_dir> <prefix> <check_dir> [--model isnet-general-use] [--threshold 128]
                                [--margin 0.05] [--size 1024]

Writes, for prefix "front" (or "back"):
  refs/<prefix>-src.png   source resolution, original RGB + the cut-out alpha. Projection and the camera fit read
                          this (fit_camera.py fits the silhouette to its alpha, so it must have one).
  refs/<prefix>.png       <size> x <size> RGBA, the figure (alpha > threshold) cropped and centred with <margin>
                          each side: the shape model's input.
  <check_dir>/cutout-<prefix>.png   the cut-out over magenta, to look at before going on.
  <check_dir>/cutout-<prefix>.json  model, bounding box, coverage.

If the image already has transparency, its own alpha is used and no model runs. Models come from rembg
(installed in the hunyuan venv); isnet-general-use and u2net gave near-identical masks on painted key art.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("image"); ap.add_argument("refs"); ap.add_argument("prefix"); ap.add_argument("check")
ap.add_argument("--model", default="isnet-general-use")
ap.add_argument("--threshold", type=int, default=128)
ap.add_argument("--margin", type=float, default=0.05)
ap.add_argument("--size", type=int, default=1024)
a = ap.parse_args()
refs, check = Path(a.refs), Path(a.check)
check.mkdir(parents=True, exist_ok=True)

im = Image.open(a.image)
has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
if has_alpha and np.array(im.convert("RGBA"))[..., 3].min() < 250:
    cut, model = im.convert("RGBA"), "own alpha"
else:
    from rembg import new_session, remove
    rgb = im.convert("RGB")
    alpha = remove(rgb, session=new_session(a.model)).getchannel("A")
    cut = rgb.copy()
    cut.putalpha(alpha)  # keep the original RGB untouched
    model = a.model
cut.save(refs / f"{a.prefix}-src.png")

A = np.array(cut)[..., 3]
ys, xs = np.nonzero(A > a.threshold)
if len(xs) == 0:
    raise SystemExit(f"cutout: nothing above alpha {a.threshold} in {a.image}")
box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
fig = cut.crop(box)
side = int(round(max(fig.size) / (1 - 2 * a.margin)))
sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
sq.paste(fig, ((side - fig.width) // 2, (side - fig.height) // 2))
sq.resize((a.size, a.size), Image.LANCZOS).save(refs / f"{a.prefix}.png")

bg = Image.new("RGB", cut.size, (255, 0, 255))
bg.paste(cut, mask=cut.getchannel("A"))
bg.save(check / f"cutout-{a.prefix}.png")
info = {"image": str(a.image), "model": model, "threshold": a.threshold, "bbox_px": box, "source_size": list(cut.size),
        "soft_edge_px": int(((A > 10) & (A < 245)).sum()), "solid_px": int((A >= 245).sum()), "margin": a.margin}
json.dump(info, open(check / f"cutout-{a.prefix}.json", "w"), indent=1)
print(json.dumps(info))
