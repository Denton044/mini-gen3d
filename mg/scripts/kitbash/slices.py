"""Horizontal sections of a mesh (x across, z up the image = front at the top), one tile per height.

    python slices.py <ply> <out.png> y0,y1,... [--box x0,z0,x1,z1] [--px 600]"""
import argparse

import cv2
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("out"); ap.add_argument("ys"); ap.add_argument("--box"); ap.add_argument("--px", type=int, default=600)
a = ap.parse_args()
m = trimesh.load(a.ply, process=False)
x0, z0, x1, z1 = [float(v) for v in a.box.split(",")] if a.box else (m.bounds[0][0], m.bounds[0][2], m.bounds[1][0], m.bounds[1][2])
PX, tiles = a.px, []
W, H = int((x1 - x0) * PX), int((z1 - z0) * PX)
for yv in [float(v) for v in a.ys.split(",")]:
    im = np.full((H, W, 3), (40, 40, 46), np.uint8)
    seg = trimesh.intersections.mesh_plane(m, plane_normal=[0, 1, 0], plane_origin=[0, yv, 0])     # outlines only
    for p, q in np.stack([(seg[..., 0] - x0) * PX, (z1 - seg[..., 2]) * PX], -1).astype(int):
        cv2.line(im, tuple(int(v) for v in p), tuple(int(v) for v in q), (255, 255, 255), 2)
    for t in np.arange(-1.5, 1.51, .05):
        t = round(float(t), 2)
        mid = abs(round(t * 100)) % 10 == 0
        col = (0, 200, 255) if abs(round(t * 100)) % 50 == 0 else (110, 130, 140) if mid else (70, 78, 84)
        if x0 < t < x1:
            x = int((t - x0) * PX); cv2.line(im, (x, 0), (x, H), col, 1)
            if mid: cv2.putText(im, f"{t:g}", (x + 2, 11), 0, .38, (0, 255, 255), 1)
        if z0 < t < z1:
            y = int((z1 - t) * PX); cv2.line(im, (0, y), (W, y), col, 1)
            if mid: cv2.putText(im, f"{t:g}", (2, y - 2), 0, .38, (0, 255, 255), 1)
    cv2.putText(im, f"y = {yv:g}: across x, up z", (8, H - 8), 0, .55, (0, 255, 0), 2)
    tiles.append(cv2.copyMakeBorder(im, 0, 0, 0, 8, cv2.BORDER_CONSTANT))
cv2.imwrite(a.out, np.hstack(tiles))
