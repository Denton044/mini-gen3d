"""Paladin-specific (kept for the record of face study 01, task 01): paths and crops are the paladin's.

Compose the diagnosis head sheet and stage measurements for the paladin face study.

    python compose_sheet.py <paladin dir> <diagnosis dir>

Row 0 (pipeline stages, 2D): original front art crop | paint input as the pipeline builds it (recenter_image,
border 0.2, then resize to 512) | generated view_02 (camera sees the face) | generated view_00 (weight-1 camera,
sees the back of the head) | face UV islands.
Rows 1-4 (3D, identical cameras from camera-map.json): clay of shape.glb, clay of paint.glb, base colour unlit,
lit. Columns: ref, face, l34, r34, lprof, rprof, rear. Last row: rear-hair crops and the gameplay proxy.
Eye-centre distance is the common measure of how many pixels the likeness has at each stage.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

P, D = Path(sys.argv[1]), Path(sys.argv[2])
T = 300
font = ImageFont.load_default(size=15)

# --- stage geometry (pixel coordinates measured on the images; see measurements.json) ---
SRC_EYES = [(215.5, 98.25), (239.25, 88.25)]  # front-src.png, from a 4x nearest crop
src = Image.open(P / "inputs/front-src.png")
front = Image.open(P / "inputs/front.png")
sb, fb = src.getchannel("A").getbbox(), front.getchannel("A").getbbox()
k_front = (fb[2] - fb[0]) / (sb[2] - sb[0])  # front.png is src rescaled


def recenter(image, border_ratio=0.2):  # hy3dgen.texgen.pipelines.Hunyuan3DPaintPipeline.recenter_image
    a = np.array(image)[:, :, 3]
    nz = np.argwhere(a > 0)
    (r0, c0), (r1, c1) = nz.min(0), nz.max(0)
    crop = image.crop((c0, r0, c1 + 1, r1 + 1))
    w, h = crop.size
    bw, bh = int(w * border_ratio), int(h * border_ratio)
    nw, nh = w + 2 * bw, h + 2 * bh
    sq = max(nw, nh)
    new = Image.new("RGBA", (sq, sq), (255, 255, 255, 0))
    px, py = (sq - nw) // 2 + bw, (sq - nh) // 2 + bh
    new.paste(crop, (px, py))
    return new, (c0, r0), (px, py), sq


rc, (c0, r0), (px, py), sq = recenter(front)
paint_in = rc.resize((512, 512))
s_in = 512 / sq


def src_to_front(p):
    return ((p[0] - sb[0]) * k_front + fb[0], (p[1] - sb[1]) * k_front + fb[1])


def front_to_in(p):
    return ((p[0] - c0 + px) * s_in, (p[1] - r0 + py) * s_in)


in_eyes = [front_to_in(src_to_front(e)) for e in SRC_EYES]
dist = lambda e: float(np.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1]))


def crop_around(img, centre, half):
    x, y = centre
    return img.crop((int(x - half), int(y - half), int(x + half), int(y + half))).convert("RGB").resize((T, T), Image.LANCZOS)


mid = lambda e: ((e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2 + 6 * dist(e) / 25.8)
src_c = crop_around(src, mid(SRC_EYES), 2.6 * dist(SRC_EYES))
in_c = crop_around(paint_in, mid(in_eyes), 2.6 * dist(in_eyes))
v2 = Image.open(P / "hy-mv-03/debug/view_02.png")
v0 = Image.open(P / "hy-mv-03/debug/view_00.png")
V2_EYES = [(255.0, 93.0), (268.0, 91.0)]  # view_02.png 512 px, read off a 5x crop (approximate, +-1 px)
v2_c = crop_around(v2, mid(V2_EYES), 2.6 * dist(V2_EYES))
v0_c = crop_around(v0, (248, 98), 2.6 * dist(V2_EYES))
uvimg = Image.open(D / "uv/uv-face.png")
uvj = json.load(open(D / "uv/uv.json"))
uvc = crop_around(uvimg, (920, 700), 140)

rows = [("stages", [("original art", src_c), ("paint input 512", in_c), ("generated: face cam", v2_c),
                    ("generated: weight-1 cam", v0_c), ("face UV islands", uvc)])]
views = ["ref", "face", "l34", "r34", "lprof", "rprof", "rear"]
for label, folder, mode in (("clay shape.glb", "renders-shape", "clay"), ("clay paint.glb", "renders-A", "clay"),
                            ("base colour, unlit", "renders-A", "base"), ("lit", "renders-A", "lit")):
    rows.append((label, [(v, Image.open(D / folder / f"{mode}_{v}.png").convert("RGB").resize((T, T)))
                         for v in views]))
hair = [(f"hair {m} {v}", Image.open(D / "renders-A-hair" / f"{m}_{v}.png").convert("RGB").resize((T, T)))
        for m in ("base", "lit") for v in ("rear", "lprof")]
gp = Image.open(D / "renders-A/gameplay.png").convert("RGB")
hair.append(("gameplay 128 px (1:1)", gp.resize((T, int(T * gp.size[1] / gp.size[0])), Image.NEAREST)))
rows.append(("rear hair + gameplay", hair))

W = 160 + 7 * T
H = 40 + len(rows) * (T + 24)
sheet = Image.new("RGB", (W, H), (245, 245, 245))
dr = ImageDraw.Draw(sheet)
dr.text((10, 10), "hy-mv-03 face diagnosis  |  identical cameras per row (camera-map.json)", fill=(0, 0, 0), font=font)
for r, (label, tiles) in enumerate(rows):
    y = 40 + r * (T + 24)
    dr.text((10, y + T // 2), label, fill=(0, 0, 0), font=font)
    for c, (cap, im) in enumerate(tiles):
        x = 160 + c * T
        sheet.paste(im, (x, y + 20))
        dr.text((x + 4, y + 2), cap, fill=(60, 60, 60), font=font)
sheet.save(D / "head-sheet.png")
gp.save(D / "gameplay.png")

meas = {
    "eye_centre_distance_px": {
        "original_front_src_532x768": dist(SRC_EYES),
        "front_png_1024": dist([src_to_front(e) for e in SRC_EYES]),
        "paint_input_512_after_recenter": dist(in_eyes),
        "generated_view_02_512": dist(V2_EYES),
        "generated_view_02_after_upscale_to_render_2048": dist(V2_EYES) * 4,
        "atlas_1024_texels": uvj["eye_centre_span_texels"]},
    "sizes": {"front_src": list(src.size), "front_png": list(front.size), "recenter_square": sq,
              "conditioning": [512, 512], "generated_views": list(v2.size), "render_size_bake": 2048,
              "texture_size_glb": uvj["atlas"], "bake_raster_note": "views resized 512->2048 (no super-res) "
              "then back-projected; texture_size 1024 set by hy_run.py via set_default_texture_resolution"},
    "uv": uvj,
    "camera_order": {"index": [0, 1, 2, 3, 4, 5], "azim": [0, 90, 180, 270, 0, 180], "elev": [0, 0, 0, 0, 90, -90],
                     "weight": [1, 0.1, 0.5, 0.1, 0.05, 0.05],
                     "content_by_inspection": ["back of figure", "side", "front (face)", "side", "top", "bottom"],
                     "reference_camera_info_ref": [[0]]},
    "front_png_scale_vs_src": k_front, "paint_input_scale_vs_front_png": s_in}
json.dump(meas, open(D / "measurements.json", "w"), indent=1)
print(json.dumps(meas["eye_centre_distance_px"], indent=1))
