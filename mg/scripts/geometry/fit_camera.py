"""Fit an orthographic camera from the mesh to the original front art, then check it on facial landmarks.

    <python> fit_camera.py <paint.glb> <front-src.png> <landmarks.json> <out_dir> [--back] [--box x0,y0,x1,y1]

Mesh coordinates are the GLB's own (Y up, figure faces +Z). The camera looks along -Z with image x = +X.
Model: u = s * (R(roll) @ [x, y])_x + tx ; v = -s * (R(roll) @ [x, y])_y + ty   (pixels of front-src.png).
Step 1 fits s, tx, ty, roll to the alpha silhouette (IoU, Nelder-Mead). Yaw/pitch are fixed at 0 because the
shape was generated from this image as the azimuth-0 orthographic view; residuals on landmarks test that.
Step 2 rasterizes the mesh with a z-buffer in the source frame (4x supersampled) and writes a shaded overlay with
the landmarks; each landmark is lifted to the front-most surface point (triangle id + barycentrics).
Writes camera.json (transform, IoU, per-landmark residuals vs geometric features), overlay.png, landmarks3d.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize

glb, srcp, lmp, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
mesh = trimesh.load(glb, force="mesh")
V, F = np.array(mesh.vertices), np.array(mesh.faces)
BACK = "--back" in sys.argv  # camera on -Z looking +Z: rotate the mesh 180 deg about Y (a proper rotation)
if BACK:
    V = V * [-1, 1, -1]
    mesh = trimesh.Trimesh(V, F, process=False)
BOX = [int(x) for x in sys.argv[sys.argv.index("--box") + 1].split(",")] if "--box" in sys.argv else [180, 40, 290, 150]
src = cv2.imread(srcp, cv2.IMREAD_UNCHANGED)  # BGRA
H, W = src.shape[:2]
alpha = src[..., 3] > 127
LM = json.load(open(lmp))["points"]


def project(params, P=V):
    s, tx, ty, roll = params
    c, n = np.cos(roll), np.sin(roll)
    x = c * P[:, 0] - n * P[:, 1]
    y = n * P[:, 0] + c * P[:, 1]
    return np.stack([s * x + tx, -s * y + ty], 1)


def silhouette(params, scale=1):
    uv = project(params) * scale
    m = np.zeros((H * scale, W * scale), np.uint8)
    # One triangle at a time: a single fillPoly call over all triangles is even-odd, so overlapping triangles
    # cancel wherever they are larger than a pixel (IoU 0.39 instead of 0.73 on a 4096 px source, be-rogue 2026-12-21).
    for t in np.round(uv[F] * 4).astype(np.int32):
        cv2.fillConvexPoly(m, t, 1, lineType=cv2.LINE_8, shift=2)
    return m > 0


ys, xs = np.nonzero(alpha)
s0 = (ys.max() - ys.min()) / (V[:, 1].max() - V[:, 1].min())
p0 = [s0, xs.mean() - s0 * V[:, 0].mean(), ys.mean() + s0 * V[:, 1].mean(), 0.0]


def loss(p):
    m = silhouette(p)
    return -(m & alpha).sum() / max((m | alpha).sum(), 1)


res = minimize(loss, p0, method="Nelder-Mead",
               options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 400, "initial_simplex": None})
p = res.x
iou = -res.fun

# z-buffer raster in the source frame, head region only, 4x supersampled
S = 4
uv = project(p) * S
z = V[:, 2]
fx = uv[F]
head_box = np.array(BOX) * S  # x0,y0,x1,y1 in supersampled px
keep = (fx[:, :, 0].max(1) > head_box[0]) & (fx[:, :, 0].min(1) < head_box[2]) & \
       (fx[:, :, 1].max(1) > head_box[1]) & (fx[:, :, 1].min(1) < head_box[3])
tid = np.full((H * S, W * S), -1, np.int64)
zb = np.full((H * S, W * S), -np.inf)
bary = np.zeros((H * S, W * S, 2))
for t in np.nonzero(keep)[0]:
    a, b, c = fx[t]
    x0, y0 = np.maximum(np.floor(fx[t].min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(fx[t].max(0)).astype(int) + 1, [W * S, H * S])
    if x1 <= x0 or y1 <= y0:
        continue
    X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(den) < 1e-12:
        continue
    l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
    l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
    l3 = 1 - l1 - l2
    ins = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
    zz = l1 * z[F[t, 0]] + l2 * z[F[t, 1]] + l3 * z[F[t, 2]]
    win = ins & (zz > zb[y0:y1, x0:x1])  # camera on +Z: larger z is nearer
    zb[y0:y1, x0:x1][win] = zz[win]
    tid[y0:y1, x0:x1][win] = t
    bary[y0:y1, x0:x1][win] = np.stack([l1, l2], -1)[win]
np.savez_compressed(out / "zbuffer.npz", tid=tid, zb=zb, bary=bary, S=S, params=p)

# shaded geometry (normal . view) for the overlay
fn = mesh.face_normals
shade = np.zeros((H * S, W * S))
hit = tid >= 0
shade[hit] = np.clip(fn[tid[hit], 2], 0, 1)
x0, y0, x1, y1 = head_box
g = (shade[y0:y1, x0:x1] * 255).astype(np.uint8)
sb = cv2.resize(src[BOX[1]:BOX[3], BOX[0]:BOX[2], :3], (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
ov = cv2.addWeighted(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), 0.6, sb, 0.4, 0)
geo = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).copy()

# geometric features: nose tip = nearest-to-camera point around the nose landmark; eye socket = deepest point
# (min z) around each eye landmark, relative to a local plane fit; residuals in source px
feat = {}


def window(cx, cy, r):
    X0, X1 = int((cx - r) * S), int((cx + r) * S)
    Y0, Y1 = int((cy - r) * S), int((cy + r) * S)
    return X0, X1, Y0, Y1


lm3d = {}
for name, (u, v) in LM.items():
    ix, iy = int(u * S), int(v * S)
    t = int(tid[iy, ix])
    lm3d[name] = {"src_px": [u, v], "triangle": t, "bary": bary[iy, ix].tolist(),
                  "xyz": (bary[iy, ix, 0] * V[F[t, 0]] + bary[iy, ix, 1] * V[F[t, 1]] +
                          (1 - bary[iy, ix].sum()) * V[F[t, 2]]).tolist() if t >= 0 else None}
if "nose_tip" in LM:
    X0, X1, Y0, Y1 = window(*LM["nose_tip"], 6)
    w = np.where(np.isfinite(zb[Y0:Y1, X0:X1]), zb[Y0:Y1, X0:X1], -9)
    yy, xx = np.unravel_index(np.argmax(w), w.shape)
    feat["nose_tip"] = [(X0 + xx) / S, (Y0 + yy) / S]
for eye in ("eye_l_centre", "eye_r_centre"):
    if eye in LM:
        X0, X1, Y0, Y1 = window(*LM[eye], 5)
        w = zb[Y0:Y1, X0:X1]
        yy_, xx_ = np.mgrid[0:w.shape[0], 0:w.shape[1]]
        ok = np.isfinite(w)
        A = np.stack([xx_[ok], yy_[ok], np.ones(ok.sum())], 1)
        coef = np.linalg.lstsq(A, w[ok], rcond=None)[0]
        dev = np.full(w.shape, 9.0)
        dev[ok] = w[ok] - A @ coef
        yy, xx = np.unravel_index(np.argmin(dev), w.shape)
        feat[eye] = [(X0 + xx) / S, (Y0 + yy) / S]
resid = {k: float(np.hypot(feat[k][0] - LM[k][0], feat[k][1] - LM[k][1])) for k in feat}
for name, (u, v) in LM.items():
    q = (int((u * S - x0)), int((v * S - y0)))
    for img in (ov, geo):
        cv2.circle(img, q, 3, (0, 255, 255), -1)
for k, (u, v) in feat.items():
    q = (int((u * S - x0)), int((v * S - y0)))
    for img in (ov, geo):
        cv2.drawMarker(img, q, (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
sheet = np.concatenate([cv2.resize(sb, (440, 440)), cv2.resize(geo, (440, 440)), cv2.resize(ov, (440, 440))], 1)
cv2.imwrite(str(out / "overlay.png"), sheet)
cam = {"model": "orthographic, mesh rotated 180 about Y first" if BACK else "orthographic along -Z, image x = +X", "back": BACK, "box": BOX, "params": {"s": p[0], "tx": p[1], "ty": p[2],
       "roll_rad": p[3]}, "silhouette_iou": iou, "source": srcp, "source_size": [W, H], "mesh": glb,
       "mesh_sha_vertices": int(len(V)), "geometric_features_px": feat, "landmark_residuals_px": resid,
       "optimizer": {"success": bool(res.success), "nit": int(res.nit)}}
json.dump(cam, open(out / "camera.json", "w"), indent=1)
json.dump(lm3d, open(out / "landmarks3d.json", "w"), indent=1)
print(json.dumps({"iou": round(iou, 4), "params": [round(x, 4) for x in p], "residuals_px": resid}))
