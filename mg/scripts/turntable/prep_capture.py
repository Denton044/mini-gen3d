"""Viewer captures (a colour pass and a flat-colour pass of the same scripted turn) -> turn.mov and sil.mov.

    python prep_capture.py <colour.mp4> <silhouette.mp4> <out dir> [--size 648]

Both are cropped to one square round the canvas centre (the camera's axis) that holds the figure in every frame,
and scaled to --size. A pass can lose a frame near the start: the two are lined up on the figure's outline first."""
import argparse
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("colour"); ap.add_argument("sil"); ap.add_argument("out"); ap.add_argument("--size", type=int, default=648)
a = ap.parse_args()


def read(p):
    v, F = cv2.VideoCapture(p), []
    while True:
        ok, f = v.read()
        if not ok:
            return F
        F.append(f)


T, S = read(a.colour), read(a.sil)
mask = lambda f: f.max(2) > 110                               # the flat colour is bright, the backdrop dark
edge = lambda f: cv2.Canny(cv2.GaussianBlur(f, (0, 0), 1.5), 20, 60) > 0


def score(i, j):                                              # how well the outline of sil[j] lies on edges of colour[i]
    m = mask(S[j]).astype(np.uint8)
    ring = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((5, 5))) > 0
    return (edge(T[i]) & ring).sum() / max(ring.sum(), 1)


# the same turn angle sits at colour[i] and sil[i + s]; s may change once where a frame was lost
probe = [5, 60, 200, 400, min(len(T), len(S)) - 10]
shift = [max((-2, -1, 0, 1, 2), key=lambda s: score(i, i + s)) for i in probe]
print("frames", len(T), len(S), "shift at", probe, "=", shift)
if len(set(shift[1:])) != 1:
    raise SystemExit("the passes do not line up by one shift after the start: look at them")
s, first = shift[-1], 10                                      # start after the place where a frame can go missing
pairs = [(i, i + s) for i in range(first, len(T)) if 0 <= i + s < len(S)]
H, W = T[0].shape[:2]
box = [W, 0, H, 0]
for _, j in pairs:
    ys, xs = np.nonzero(mask(S[j]))
    box = [min(box[0], xs.min()), max(box[1], xs.max()), min(box[2], ys.min()), max(box[3], ys.max())]
half = int(max(W / 2 - box[0], box[1] - W / 2, H / 2 - box[2], box[3] - H / 2) * 1.04) + 8
if half > min(W, H) // 2:
    print("WARNING: the figure comes too close to the canvas edge in some frame")
half = min(half, W // 2, H // 2)
x0, y0, out = W // 2 - half, H // 2 - half, Path(a.out)
crop = lambda f: cv2.resize(f[y0:y0 + 2 * half, x0:x0 + 2 * half], (a.size, a.size), interpolation=cv2.INTER_AREA)
ws = [cv2.VideoWriter(str(out / n), cv2.VideoWriter_fourcc(*"MJPG"), 30, (a.size, a.size)) for n in ("turn.avi", "sil.avi")]
for w in ws:
    w.set(cv2.VIDEOWRITER_PROP_QUALITY, 97)
for i, j in pairs:
    ws[0].write(crop(T[i])); ws[1].write(crop(S[j]))
for w, n in zip(ws, ("turn", "sil")):
    w.release()
    (out / f"{n}.avi").rename(out / f"{n}.mov")
print(f"{len(pairs)} frames, figure box x {box[:2]} y {box[2:]} in {W}x{H}, crop {2 * half} px at ({x0}, {y0}), scale {a.size / (2 * half):.4f}")
