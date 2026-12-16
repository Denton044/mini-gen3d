"""Copy a head-only paint run back into the full model's atlas (same UV layout: the head was cut with its UVs).

    python transfer_head.py <full.glb> <base.png> <head_paint.glb> <head-cut.json> <head_face_index.npy>
        <out_dir> [--protect w1.png,w2.png] [--protect-gain 1.0] [--fade 0.04] [--nv lo,hi] [--nv-az DEG]
        [--sphere cx,cy,cz,r[,fade]]

For every texel of a head triangle (rasterized in UV space with barycentrics): weight = fade from the cut edges
(linear over --fade model units inside the cut rectangle: x limits and the bottom plane) x (1 - protect), where
protect is the max of the given weight maps (atlas-space, e.g. project_face.py weight.png) times --protect-gain.
Blends head paint over base in linear light. Writes basecolor.png, weight.png, run.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
for k in ("full", "base", "head", "cut", "index", "out"):
    ap.add_argument(k)
ap.add_argument("--protect", default="")
ap.add_argument("--protect-gain", type=float, default=1.0)
ap.add_argument("--fade", type=float, default=0.04)
ap.add_argument("--nv", help="lo,hi: also weight by smoothstep of the triangle normal's +Z (front) component; the head run's back and sides are unusable")
ap.add_argument("--sphere", help="cx,cy,cz,r[,fade]: also weight by distance from this point (1 inside r - fade, 0 at r): limits a side view's paint to the head or the chest")
ap.add_argument("--nv-az", type=float, default=0.0, help="--nv measures the normal along the camera at this head_sheet azimuth (0 = front +Z, -45 = l34, 45 = r34) instead of +Z")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

full = trimesh.load(a.full, force="mesh")
V, F, UV = np.array(full.vertices), np.array(full.faces), np.array(full.visual.uv)
base = cv2.cvtColor(cv2.imread(a.base), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
hm = trimesh.load(a.head, force="mesh")
hmat = hm.visual.material
htex = np.array((getattr(hmat, "baseColorTexture", None) or hmat.image).convert("RGB")).astype(np.float32) / 255
TH, TW = base.shape[:2]
if htex.shape[:2] != (TH, TW):
    htex = cv2.resize(htex, (TW, TH), interpolation=cv2.INTER_AREA)
cut = json.load(open(a.cut))["rect_gltf"]
idx = np.load(a.index)
prot = np.zeros((TH, TW), np.float32)
for p in [x for x in a.protect.split(",") if x]:
    w = cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    prot = np.maximum(prot, cv2.resize(w, (TW, TH)))
prot = np.clip(prot * a.protect_gain, 0, 1)

wmap = np.zeros((TH, TW), np.float32)
FN = full.face_normals
NV = [float(x) for x in a.nv.split(",")] if a.nv else None
SPH = [float(x) for x in a.sphere.split(",")] if a.sphere else None
if SPH and len(SPH) == 4:
    SPH.append(0.03)
DIR = np.array([np.sin(np.radians(a.nv_az)), 0.0, np.cos(np.radians(a.nv_az))])
for t in idx:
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
    edge = 1.5 / max(abs(den) ** 0.5, 1e-6)
    ins = (l1 >= -edge) & (l2 >= -edge) & (l3 >= -edge)
    if not ins.any():
        continue
    L = np.clip(np.stack([l1, l2, l3], -1)[ins], 0, None)
    L /= L.sum(1, keepdims=True)
    P = L @ V[F[t]]
    d = np.minimum.reduce([P[:, 0] - cut["x"][0], cut["x"][1] - P[:, 0], P[:, 1] - cut["y_min"]])
    w = np.clip(d / a.fade, 0, 1)
    if SPH:
        dist = np.linalg.norm(P - SPH[:3], axis=1)
        w = w * np.clip((SPH[3] - dist) / SPH[4], 0, 1)
    if NV:
        q = np.clip((FN[t] @ DIR - NV[0]) / (NV[1] - NV[0]), 0, 1)
        w = w * q * q * (3 - 2 * q)
    yy, xx = Y[ins].astype(int), X[ins].astype(int)
    wmap[yy, xx] = np.maximum(wmap[yy, xx], w)

w = wmap * (1 - prot)
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
srgb = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
o = srgb(lin(base) * (1 - w[..., None]) + lin(htex) * w[..., None])
cv2.imwrite(str(out / "basecolor.png"), cv2.cvtColor((np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
cv2.imwrite(str(out / "weight.png"), (w * 255).astype(np.uint8))
run = {"full": a.full, "base": a.base, "head": a.head, "protect": a.protect, "protect_gain": a.protect_gain,
       "fade_units": a.fade, "nv": NV, "nv_az": a.nv_az, "sphere": SPH, "texels_any": int((w > 0).sum()), "texels_full": int((w > 0.99).sum())}
json.dump(run, open(out / "run.json", "w"), indent=1)
print(json.dumps(run))
