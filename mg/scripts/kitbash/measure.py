"""Depth-shaded orthographic views of a mesh with a coordinate grid, for reading joints and cut planes off.

    python measure.py <ply> <out.png> [--box x0,y0,z0,x1,y1,z1] [--views front,back,left,right,top] [--px 700]

Figure frame: y up, facing +z. front is seen from +z (x to the right), right from +x (z to the right),
left from -x (z to the left), back from -z (x to the left), top from +y (x right, z down the image is the front)."""
import argparse

import cv2
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("out"); ap.add_argument("--box"); ap.add_argument("--views", default="front,right,top")
ap.add_argument("--px", type=int, default=520)
a = ap.parse_args()
m = trimesh.load(a.ply, process=False)
P, _ = trimesh.sample.sample_surface(m, 6000000, seed=0)
if a.box:
    b = np.array([float(v) for v in a.box.split(",")]).reshape(2, 3)
    P = P[((P > b[0]) & (P < b[1])).all(1)]
PX = a.px
VIEWS = {"front": (0, 1, 2, 1, 1), "back": (0, 1, 2, -1, -1), "right": (2, 1, 0, 1, 1), "left": (2, 1, 0, -1, -1), "top": (0, 2, 1, 1, -1)}
AX = "xyz"


def view(name):
    ia, ib, idp, sign, flip = VIEWS[name]                      # flip: image x runs against the axis
    la, ha, lb, hb = P[:, ia].min() - .03, P[:, ia].max() + .03, P[:, ib].min() - .03, P[:, ib].max() + .03
    W, H = int((ha - la) * PX), int((hb - lb) * PX)
    ux = lambda t: ((t - la) if flip > 0 or name == "top" else (ha - t)) * PX
    vy = lambda t: ((hb - t) if name != "top" else (t - lb)) * PX
    u, v, dep = ux(P[:, ia]).astype(int).clip(0, W - 1), vy(P[:, ib]).astype(int).clip(0, H - 1), P[:, idp] * sign
    o = np.argsort(dep)
    Z = np.full((H, W), -9., np.float32)
    Z[v[o], u[o]] = dep[o]
    Z = cv2.dilate(Z, np.ones((3, 3)))
    bg = Z < -8
    Zs = cv2.GaussianBlur(np.where(bg, np.nan_to_num(Z[~bg].min()), Z), (0, 0), 1.2)
    gx, gy = cv2.Sobel(Zs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Zs, cv2.CV_32F, 0, 1, ksize=3)
    n = np.dstack([-gx * PX / 8, gy * PX / 8, np.ones_like(Z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    im = (np.dstack([np.clip(n @ np.array([-.4, .5, .77]), .05, 1)] * 3) * 235).astype(np.uint8)
    im[bg] = (40, 40, 46)
    for t in np.arange(-1.5, 1.51, .05):
        t = round(float(t), 2)
        major, mid = abs(round(t * 100)) % 50 == 0, abs(round(t * 100)) % 10 == 0
        col = (0, 200, 255) if major else (110, 130, 140) if mid else (70, 78, 84)
        if la < t < ha:
            x = int(ux(t)); cv2.line(im, (x, 0), (x, H), col, 1)
            if mid: cv2.putText(im, f"{t:g}", (x + 2, 11), 0, .38, (0, 255, 255), 1)
        if lb < t < hb:
            y = int(vy(t)); cv2.line(im, (0, y), (W, y), col, 1)
            if mid: cv2.putText(im, f"{t:g}", (2, y - 2), 0, .38, (0, 255, 255), 1)
    cv2.putText(im, f"{name}: across {AX[ia]}, {'down' if name == 'top' else 'up'} {AX[ib]}", (8, H - 8), 0, .55, (0, 255, 0), 2)
    return im


ims = [view(v) for v in a.views.split(",")]
H = max(i.shape[0] for i in ims)
cv2.imwrite(a.out, np.hstack([cv2.copyMakeBorder(i, 0, H - i.shape[0], 0, 8, cv2.BORDER_CONSTANT) for i in ims]))
