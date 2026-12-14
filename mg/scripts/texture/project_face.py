"""Trial B: masked projection of the original front art onto the baseline paint atlas (no new inference).

    python project_face.py <paint.glb> <front-src.png> <fit_dir> <out_dir>
        [--warp none|euclidean|affine] [--feather 5] [--ellipse cx,cy,rx,ry] [--back] [--strength 1]
        [--mask art_frame_mask.png] [--nv 0.2,0.5] [--nv-top lo,hi] [--tex base.png] [--stretch y0,k]

fit_dir holds camera.json + zbuffer.npz from fit_camera.py (orthographic camera, 4x z-buffer in source pixels) and
ecc.json (2D registration of the art onto the baseline's painted face, which the paint model generated on this
geometry). --warp picks which registration is applied to the art before projecting; none = camera only.

For every texel of a front-facing triangle inside the face ellipse: barycentric position -> 3D point -> source
pixel; kept if its depth is within 3 mm (model units * 0.003) of the z-buffer front surface (occlusion test) and
weighted by ellipse feather * smoothstep(0.2, 0.5, n.view). Blending is done in linear light. Texels are rasterized
with a one-texel dilation per triangle so island borders are padded; texels outside the face are untouched.
Writes basecolor.png (full atlas), weight.png, run.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("glb")
ap.add_argument("src")
ap.add_argument("fit")
ap.add_argument("out")
ap.add_argument("--warp", default="affine", choices=["none", "euclidean", "affine"])
ap.add_argument("--feather", type=float, default=5.0)
ap.add_argument("--ellipse", default="230,107,25,30")
ap.add_argument("--back", action="store_true", help="fit_dir is a --back fit: mesh rotated 180 deg about Y")
ap.add_argument("--strength", type=float, default=1.0, help="scale the blend weight")
ap.add_argument("--mask", help="grayscale PNG in the art's pixel frame (255 = full weight, feathered); replaces --ellipse")
ap.add_argument("--nv", default="0.2,0.5", help="n.view ramp: weight 0 at lo, 1 at hi")
ap.add_argument("--nv-top", help="lo,hi: fade back to 0 between these n.view values (side-only passes)")
ap.add_argument("--stretch", help="y0,k: below geometry-frame row y0, stretch the art vertically by k (the mesh's lower face is longer than the art's)")
ap.add_argument("--tex", help="start from this base-colour PNG instead of the GLB's texture (chaining passes)")
a = ap.parse_args()
fit, out = Path(a.fit), Path(a.out)
out.mkdir(parents=True, exist_ok=True)

mesh = trimesh.load(a.glb, force="mesh")
V, F = np.array(mesh.vertices), np.array(mesh.faces)
if a.back:
    V = V * [-1, 1, -1]
UV = np.array(mesh.visual.uv)
mat = mesh.visual.material
teximg = getattr(mat, "baseColorTexture", None) or mat.image
if a.tex:
    from PIL import Image
    teximg = Image.open(a.tex)
tex = np.array(teximg.convert("RGB")).astype(np.float32) / 255
TH, TW = tex.shape[:2]
cam = json.load(open(fit / "camera.json"))["params"]
s, tx, ty, roll = cam["s"], cam["tx"], cam["ty"], cam["roll_rad"]
zbd = np.load(fit / "zbuffer.npz")
zb, S = zbd["zb"], int(zbd["S"])
src = cv2.imread(a.src, cv2.IMREAD_UNCHANGED)
srgb = cv2.cvtColor(src[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
srgb_ = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
src_lin = lin(srgb)

# 2D registration: geometry-frame point g (source px) -> art pixel. ECC warp is in 4x crop coordinates.
if a.warp == "none":
    W = np.eye(3)
else:
    e = json.load(open(fit / "ecc.json"))[a.warp]
    Wc = np.vstack([np.array(e["warp"]), [0, 0, 1]])
    c0 = json.load(open(fit / "ecc.json")).get("crop_src_px", [200, 78])  # crop register_face.py used
    o = np.array([c0[0] * S, c0[1] * S])
    T1 = np.array([[S, 0, -o[0]], [0, S, -o[1]], [0, 0, 1.0]])  # source px -> crop 4x
    W = np.linalg.inv(T1) @ Wc @ T1


def project(P):
    c, n = np.cos(roll), np.sin(roll)
    x = c * P[:, 0] - n * P[:, 1]
    y = n * P[:, 0] + c * P[:, 1]
    return np.stack([s * x + tx, -s * y + ty], 1)


cx, cy, rx, ry = map(float, a.ellipse.split(","))
fn = trimesh.Trimesh(V, F, process=False).face_normals
puv = project(V)
fc = puv[F].mean(1)
ell = ((fc[:, 0] - cx) / (rx + a.feather)) ** 2 + ((fc[:, 1] - cy) / (ry + a.feather)) ** 2
NV = [float(x) for x in a.nv.split(",")]
NVT = [float(x) for x in a.nv_top.split(",")] if a.nv_top else None
MASK = None
if a.mask:
    MASK = cv2.imread(a.mask, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    reach = cv2.dilate((MASK > 0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    fcs = fc.copy()
    if a.stretch:
        y0_, k_ = map(float, a.stretch.split(","))
        fcs[fcs[:, 1] > y0_, 1] = y0_ + (fcs[fcs[:, 1] > y0_, 1] - y0_) / k_
    fa = (W @ np.vstack([fcs.T, np.ones(len(fcs))]))[:2].T
    fi = np.round(fa).astype(int)
    ok_ = (fi[:, 0] >= 0) & (fi[:, 0] < reach.shape[1]) & (fi[:, 1] >= 0) & (fi[:, 1] < reach.shape[0])
    inside = np.zeros(len(fa), bool)
    inside[ok_] = reach[fi[ok_, 1], fi[ok_, 0]] > 0
    cand = np.nonzero(inside & (fn[:, 2] > NV[0] - 0.05))[0]
else:
    cand = np.nonzero((ell < 1.2) & (fn[:, 2] > NV[0] - 0.05))[0]

acc = np.zeros((TH, TW, 3), np.float32)
wsum = np.zeros((TH, TW), np.float32)
written = 0
for t in cand:
    tuv = UV[F[t]] * [TW, TH]
    tuv[:, 1] = TH - tuv[:, 1]
    x0, y0 = np.maximum(np.floor(tuv.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(tuv.max(0)).astype(int) + 2, [TW, TH])
    if x1 <= x0 or y1 <= y0:
        continue
    X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    A_, B_, C_ = tuv
    den = (B_[1] - C_[1]) * (A_[0] - C_[0]) + (C_[0] - B_[0]) * (A_[1] - C_[1])
    if abs(den) < 1e-9:
        continue
    l1 = ((B_[1] - C_[1]) * (X - C_[0]) + (C_[0] - B_[0]) * (Y - C_[1])) / den
    l2 = ((C_[1] - A_[1]) * (X - C_[0]) + (A_[0] - C_[0]) * (Y - C_[1])) / den
    l3 = 1 - l1 - l2
    # one-texel dilation: accept slightly outside, then clamp barycentrics onto the triangle
    edge = 1.0 / max(np.abs(den) ** 0.5, 1e-6) * 1.5
    ins = (l1 >= -edge) & (l2 >= -edge) & (l3 >= -edge)
    if not ins.any():
        continue
    L = np.stack([l1, l2, l3], -1)[ins]
    L = np.clip(L, 0, None)
    L /= L.sum(1, keepdims=True)
    P3 = L @ V[F[t]]
    g = project(P3)  # geometry-frame source px
    gi = np.clip((g * S).astype(int), 0, [zb.shape[1] - 1, zb.shape[0] - 1])
    zfront = zb[gi[:, 1], gi[:, 0]]
    vis = np.isfinite(zfront) & (P3[:, 2] > zfront - 0.003)
    gs_ = g.copy()
    if a.stretch:
        y0_, k_ = map(float, a.stretch.split(","))
        lowr = gs_[:, 1] > y0_
        gs_[lowr, 1] = y0_ + (gs_[lowr, 1] - y0_) / k_
    art = (W @ np.vstack([gs_.T, np.ones(len(gs_))]))[:2].T
    if MASK is not None:
        feather = cv2.remap(MASK, art[:, 0:1].astype(np.float32) - 0.5, art[:, 1:2].astype(np.float32) - 0.5,
                            cv2.INTER_LINEAR)[:, 0]
    else:
        r = np.sqrt(((g[:, 0] - cx) / rx) ** 2 + ((g[:, 1] - cy) / ry) ** 2)
        feather = np.clip((1 + a.feather / min(rx, ry) - r) / (a.feather / min(rx, ry)), 0, 1)
    sm = lambda x: x * x * (3 - 2 * x)
    nvw = sm(np.clip((fn[t, 2] - NV[0]) / (NV[1] - NV[0]), 0, 1))
    if NVT:
        nvw = nvw * (1 - sm(np.clip((fn[t, 2] - NVT[0]) / (NVT[1] - NVT[0]), 0, 1)))
    w = feather * nvw * vis
    if not (w > 0).any():
        continue
    col = np.stack([cv2.remap(src_lin[..., k], art[:, 0:1].astype(np.float32) - 0.5,
                              art[:, 1:2].astype(np.float32) - 0.5, cv2.INTER_CUBIC)[:, 0] for k in range(3)], 1)
    alpha = cv2.remap((src[..., 3].astype(np.float32) / 255), art[:, 0:1].astype(np.float32) - 0.5,
                      art[:, 1:2].astype(np.float32) - 0.5, cv2.INTER_LINEAR)[:, 0]
    w = w * np.clip(alpha, 0, 1) * a.strength
    yy, xx = Y[ins].astype(int), X[ins].astype(int)
    keep = w > wsum[yy, xx]  # one sample per texel: the most confident triangle wins
    acc[yy[keep], xx[keep]] = col[keep]
    wsum[yy[keep], xx[keep]] = w[keep]
    written += int(keep.sum())

base_lin = lin(tex)
outc = srgb_(base_lin * (1 - wsum[..., None]) + acc * wsum[..., None])
cv2.imwrite(str(out / "basecolor.png"), cv2.cvtColor((np.clip(outc, 0, 1) * 255 + 0.5).astype(np.uint8),
                                                     cv2.COLOR_RGB2BGR))
cv2.imwrite(str(out / "weight.png"), (wsum * 255).astype(np.uint8))
run = {"glb": a.glb, "src": a.src, "warp": a.warp, "warp_matrix_geo_to_art_px": W.tolist(), "feather_px": a.feather,
       "ellipse_src_px": None if a.mask else [cx, cy, rx, ry], "mask": a.mask, "nv": NV, "nv_top": NVT, "tex_in": a.tex, "stretch": a.stretch, "candidate_triangles": int(len(cand)), "texels_written": written,
       "texels_full_weight": int((wsum > 0.99).sum()), "atlas": [TW, TH], "camera": cam,
       "occlusion_tolerance_units": 0.003, "blend": "linear light", "back": a.back, "strength": a.strength}
json.dump(run, open(out / "run.json", "w"), indent=1)
print(json.dumps({k: run[k] for k in ("warp", "candidate_triangles", "texels_written", "texels_full_weight")}))
