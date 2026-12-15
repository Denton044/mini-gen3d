"""Art-frame masks for project_face.py --mask, from hand-placed outlines (source pixels of front-src.png).

    python make_masks.py <front-src.png> <outlines.json> <out_dir>

outlines.json: {"face": [[x, y], ...], "side": [[[x, y], ...], ...], "exclude": [[[x, y], ...], ...],
                "feather_px": f}. Face mask = face polygon, eroded by f/2 and blurred (sigma f/2) so the weight reaches 1
inside the outline and 0 just outside it. Side mask = side polygons minus the face polygon (dilated by f) and minus
the excluded polygons (ears), feathered the same way. Writes face-mask.png, side-mask.png, masks-overlay.png.
If outlines.json has "jaw" (a polyline, left to right), also writes src-neckfill.png: the art with every pixel inside
the face polygon and below the jaw replaced by the mean skin colour 2-4 px above the jaw in its column (the neck
shadow is baked lighting; on the mesh, whose jaw sits lower than the art's, it lands on the chin).
With "even_strength" k (0..1) it also writes src-even.png: inside the face mask, the broad shading (luminance blurred
with a masked Gaussian, sigma "even_sigma" px) is pulled toward the face median by k; detail finer than sigma
(eyes, lips, brows) is kept. This removes the art's side lighting where it reads as dirt on the mesh.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

src = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)
O = json.load(open(sys.argv[2]))
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
H, W = src.shape[:2]
f = float(O.get("feather_px", 4))
S = 4  # draw at 4x for smooth edges


def poly(pts):
    m = np.zeros((H * S, W * S), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(pts) * S).astype(np.int32)], 255, cv2.LINE_AA)
    return m


def soften(m):
    k = max(1, int(f / 2 * S))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), f / 2 * S)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)


face = poly(O["face"])
side = np.zeros_like(face)
for p in O.get("side", []):
    side = np.maximum(side, poly(p))
k = int(f * S)
side[cv2.dilate(face, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0] = 0
for p in O.get("exclude", []):
    side[poly(p) > 0] = 0
fm, sm = soften(face), soften(side)
cv2.imwrite(str(out / "face-mask.png"), np.clip(fm, 0, 255).astype(np.uint8))
cv2.imwrite(str(out / "side-mask.png"), np.clip(sm, 0, 255).astype(np.uint8))
bg = src[..., :3].astype(np.float32) * (src[..., 3:4] / 255.0)
ov = bg.copy()
ov[..., 1] = np.clip(ov[..., 1] + fm * 0.5, 0, 255)   # face green
ov[..., 0] = np.clip(ov[..., 0] + sm * 0.5, 0, 255)   # side hair blue
fx_, fy_ = np.array(O["face"])[:, 0], np.array(O["face"])[:, 1]
x0_, y0_ = max(int(fx_.min()) - 40, 0), max(int(fy_.min()) - 40, 0)
crop = ov[y0_:int(fy_.max()) + 40, x0_:int(fx_.max()) + 40].astype(np.uint8)
cv2.imwrite(str(out / "masks-overlay.png"), cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
if "jaw" in O:
    jaw = np.array(O["jaw"], float)
    fill = src.copy()
    inside = poly(O["face"])[::S, ::S] > 127
    sk = src[..., :3].astype(np.float32)
    xs_ = np.arange(int(jaw[0, 0]), int(jaw[-1, 0]) + 1)
    refs = np.array([sk[int(np.interp(x, jaw[:, 0], jaw[:, 1])) - 4:int(np.interp(x, jaw[:, 0], jaw[:, 1])) - 1,
                        max(x - 1, 0):x + 2].reshape(-1, 3).mean(0) for x in xs_])
    kern = np.ones(9) / 9  # smooth across columns: no vertical streaks
    refs = np.stack([np.convolve(np.pad(refs[:, c], 4, mode="edge"), kern, "valid") for c in range(3)], 1)
    for x, ref in zip(xs_, refs):
        yj = float(np.interp(x, jaw[:, 0], jaw[:, 1]))
        for y in range(int(np.ceil(yj)), H):
            if inside[y, x]:
                a_ = min(1.0, (y - yj) / 2.0)  # 2 px blend below the jaw line
                fill[y, x, :3] = (sk[y, x] * (1 - a_) + ref * a_ * (1 - 0.004 * (y - yj))).astype(np.uint8)
    cv2.imwrite(str(out / "src-neckfill.png"), fill)
if "even_strength" in O:
    base_img = cv2.imread(str(out / "src-neckfill.png"), cv2.IMREAD_UNCHANGED) if "jaw" in O else src.copy()
    k_, sg = float(O["even_strength"]), float(O.get("even_sigma", 6))
    m = np.clip(fm / 255.0, 0, 1)
    c = base_img[..., :3].astype(np.float32) / 255
    lin_ = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = lin_ @ np.array([0.0722, 0.7152, 0.2126], np.float32)  # BGR
    hard = (m > 0.5).astype(np.float32)
    lo = cv2.GaussianBlur(Y * hard, (0, 0), sg) / np.maximum(cv2.GaussianBlur(hard, (0, 0), sg), 1e-4)
    med = float(np.median(Y[hard > 0]))
    gain = (med / np.maximum(lo, 1e-4)) ** k_
    gain = 1 + (np.clip(gain, 0.5, 2.5) - 1) * m
    lin2 = np.clip(lin_ * gain[..., None], 0, 1)
    c2 = np.where(lin2 <= 0.0031308, lin2 * 12.92, 1.055 * lin2 ** (1 / 2.4) - 0.055)
    ev = base_img.copy()
    ev[..., :3] = (c2 * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(out / "src-even.png"), ev)
    crop = lambda im: cv2.resize(im[60:160, 190:275, :3], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "src-even-compare.png"), np.concatenate([crop(src), crop(ev)], 1))
print("face px", int((fm > 127).sum()), "side px", int((sm > 127).sum()))
