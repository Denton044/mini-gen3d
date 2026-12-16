"""Find the azimuth/elevation a side (or any non-front) reference image was taken from, by landmarks.

    <python> fit_view.py <paint.glb> <fit-front dir> <view.json> <image.png> <out_dir>

<view.json> {"points": {name: [u, v]}, "front_extra": {name: [u, v]}, "az_range": [lo, hi], "el_range": [lo, hi]}
  points       landmarks in <image.png> pixels. A name is looked up in <fit-front>/landmarks3d.json (the front fit's
               landmarks lifted onto the mesh); names not there must be in front_extra.
  points3d     optional {name: [x, y, z]}: mesh positions given directly (overrides the lifted ones).
  scale        optional: fix the image scale (px per glTF unit), e.g. scale_px_per_unit of another fit of the
               same image; a few face points alone cannot separate a turned head from a smaller one.
  front_extra  more landmarks in front-src.png pixels, lifted onto the mesh here by casting a ray along -Z from
               the front camera (camera.json: gltf x = (u - tx)/s, gltf y = (ty - v)/s; roll ignored).
Model: orthographic. Camera at azimuth az (0 = front, +az toward +X, the head_sheet / transfer_head convention:
direction (sin az, 0, cos az)) and elevation el (+ = above); the 3D points rotated by Rx(el) Ry(-az) are mapped to
the image by a 2D similarity (scale, rotation, translation; least squares). az/el come from a grid search
(1 degree), minimising the RMS residual in image pixels.
Writes view-fit.json (az, el, similarity, residuals per point, the lifted 3D points) and overlay.png (the mesh
seen from the fitted camera, shaded, over the image, with the landmarks: yellow = marked, magenta = model).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

glb, fitd, vj, imgp, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
view = json.load(open(vj))
mesh = trimesh.load(glb, force="mesh")
V, F = np.array(mesh.vertices), np.array(mesh.faces)
cam = json.load(open(fitd / "camera.json"))["params"]
lm3d = {k: v["xyz"] for k, v in json.load(open(fitd / "landmarks3d.json")).items() if v.get("xyz")}

# lift the extra front points: front-most hit of a ray along -Z
extra = view.get("front_extra", {})
if extra:
    T = V[F]                                              # (n, 3, 3); point-in-triangle in the XY plane
    a_, b_, c_ = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]
    den = (b_[:, 1] - c_[:, 1]) * (a_[:, 0] - c_[:, 0]) + (c_[:, 0] - b_[:, 0]) * (a_[:, 1] - c_[:, 1])
    ok = np.abs(den) > 1e-12
    for n, (u, v) in extra.items():
        x, y = (u - cam["tx"]) / cam["s"], (cam["ty"] - v) / cam["s"]
        with np.errstate(divide="ignore", invalid="ignore"):
            l1 = ((b_[:, 1] - c_[:, 1]) * (x - c_[:, 0]) + (c_[:, 0] - b_[:, 0]) * (y - c_[:, 1])) / den
            l2 = ((c_[:, 1] - a_[:, 1]) * (x - c_[:, 0]) + (a_[:, 0] - c_[:, 0]) * (y - c_[:, 1])) / den
        l3 = 1 - l1 - l2
        ins = ok & (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not ins.any():
            print(f"warning: front_extra {n} missed the mesh")
            continue
        zz = l1[ins] * T[ins, 0, 2] + l2[ins] * T[ins, 1, 2] + l3[ins] * T[ins, 2, 2]
        lm3d[n] = [x, y, float(zz.max())]                 # the front-most hit (camera on +Z)

lm3d.update(view.get("points3d", {}))                     # explicit mesh positions (e.g. an ear tip found on the mesh)
pts = {k: v for k, v in view["points"].items() if k in lm3d}
missing = sorted(set(view["points"]) - set(pts))
if len(pts) < 3:
    raise SystemExit(f"need 3+ landmarks with 3D positions, have {sorted(pts)} (missing {missing})")
names = sorted(pts)
P = np.array([lm3d[n] for n in names])
U = np.array([pts[n] for n in names], float)


def rot(az, el):
    a, e = np.radians(az), np.radians(el)
    Ry = np.array([[np.cos(-a), 0, np.sin(-a)], [0, 1, 0], [-np.sin(-a), 0, np.cos(-a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return Rx @ Ry


def q2d(X, az, el):
    R = rot(az, el)
    Y = X @ R.T
    return np.stack([Y[:, 0], -Y[:, 1]], 1), Y[:, 2]   # image y down


SCALE = view.get("scale")                                # px per glTF unit, fixed (e.g. from a fit of the same image)


def similarity(Q, U):
    mq, mu = Q.mean(0), U.mean(0)
    A, B = Q - mq, U - mu
    zq, zu = A[:, 0] + 1j * A[:, 1], B[:, 0] + 1j * B[:, 1]
    c = (np.conj(zq) @ zu) / (np.conj(zq) @ zq)          # complex scale+rotation
    if SCALE:
        c = SCALE * c / abs(c)
    z = c * zq + (mu[0] + 1j * mu[1])                  # zq is already centred on mq
    return c, mq, mu, np.stack([z.real, z.imag], 1)


curve = {}
best = None
azr, elr = view.get("az_range", [-150, 150]), view.get("el_range", [-30, 30])
for az in np.arange(azr[0], azr[1] + 1):
    for el in np.arange(elr[0], elr[1] + 1):
        Q, _ = q2d(P, az, el)
        c, mq, mu, fit = similarity(Q, U)
        r = np.sqrt(((fit - U) ** 2).sum(1).mean())
        curve[int(az)] = min(curve.get(int(az), 1e9), float(r))
        if best is None or r < best[0]:
            best = (r, az, el, c, mq, mu, fit)
r, az, el, c, mq, mu, fit = best
res = {n: float(np.hypot(*(fit[i] - U[i]))) for i, n in enumerate(names)}

# overlay: z-buffered shading of the mesh from the fitted camera
img = cv2.imread(imgp, cv2.IMREAD_UNCHANGED)
H, W = img.shape[:2]
Q, depth = q2d(V, az, el)
z = c * (Q[:, 0] + 1j * Q[:, 1]) + (mu[0] + 1j * mu[1]) - c * (mq[0] + 1j * mq[1])
uv = np.stack([z.real, z.imag], 1)
R = rot(az, el)
fn = mesh.face_normals @ R.T
shade = np.zeros((H, W), np.float32)
zb = np.full((H, W), -np.inf, np.float32)
order = np.argsort(depth[F].mean(1))                     # far to near: painter's algorithm
for t in order:
    if fn[t, 2] <= 0:
        continue
    tri = np.round(uv[F[t]] * 4).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    x0, y0 = np.maximum(uv[F[t]].min(0).astype(int) - 1, 0)
    x1, y1 = np.minimum(uv[F[t]].max(0).astype(int) + 2, [W, H])
    if x1 <= x0 or y1 <= y0:
        continue
    cv2.fillPoly(m, [tri], 1, shift=2)
    shade[m > 0] = fn[t, 2]
g = cv2.cvtColor((shade * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
ov = cv2.addWeighted(g, 0.55, img[..., :3], 0.45, 0)
for i, n in enumerate(names):
    cv2.circle(ov, tuple(np.round(U[i]).astype(int)), 3, (0, 255, 255), -1)
    cv2.drawMarker(ov, tuple(np.round(fit[i]).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
    cv2.putText(ov, n, tuple(np.round(U[i]).astype(int) + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
cv2.imwrite(str(out / "overlay.png"), np.concatenate([img[..., :3], ov], 1))
info = {"az": float(az), "el": float(el), "rms_px": float(r), "residuals_px": res, "scale_px_per_unit": float(abs(c)),
        "roll_deg": float(np.degrees(np.angle(c))), "points_used": names, "points_missing_3d": missing,
        "points3d": {n: lm3d[n] for n in names}, "rms_by_az": {k: round(v, 2) for k, v in curve.items() if k % 10 == 0}, "image": imgp, "mesh": glb,
        "convention": "camera direction (sin az, 0, cos az) in glTF, +el above; head_sheet / transfer_head azimuth"}
json.dump(info, open(out / "view-fit.json", "w"), indent=1)
print(json.dumps({k: info[k] for k in ("az", "el", "rms_px", "roll_deg", "residuals_px")}))
