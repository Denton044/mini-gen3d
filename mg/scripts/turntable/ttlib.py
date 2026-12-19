"""Context and numpy-only helpers shared by the turntable steps. No torch here: the tests import it."""
import json
import os
from pathlib import Path

import numpy as np


def context():
    """(cfg, data dir) of the running step. mg turntable sets MG_TT_CTX."""
    c = json.load(open(os.environ["MG_TT_CTX"]))
    return c["cfg"], Path(c["work"]) / "data"


def ROOT_OF(D):
    """Repository root from a run's data dir (runs/<name>/tt/data)."""
    return Path(D).resolve().parents[3]


def ss(t):
    """Smoothstep, clamped to 0..1."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def frame_ids(fr):
    return list(range(fr["first"], fr["last"] + 1, fr.get("step", 3)))


def soft_region(planes, x, y, z):
    """1 inside every plane, 0 outside, soft over each plane's width. A plane is [nx, ny, nz, c, width]:
    inside where nx*x + ny*y + nz*z + c > 0. x, y, z broadcast."""
    w = 1.0
    for nx, ny, nz, c, d in planes:
        w = w * ss((nx * x + ny * y + nz * z + c) / d)
    return w


def in_boxes(P, boxes):
    """Points inside any axis-aligned box {"min": [x, y, z], "max": [x, y, z]}; null = unbounded."""
    m = np.zeros(len(P), bool)
    for b in boxes:
        k = np.ones(len(P), bool)
        for a in range(3):
            lo, hi = b.get("min", [None] * 3)[a], b.get("max", [None] * 3)[a]
            if lo is not None:
                k &= P[:, a] > lo
            if hi is not None:
                k &= P[:, a] < hi
        m |= k
    return m


def loop_stretch(pairs, ids, th):
    """Factor that makes the turn between matching frames 360 degrees (median over the pairs)."""
    t = [abs(np.interp(b, ids, th) - np.interp(a, ids, th)) for a, b in pairs]
    return 2 * np.pi / float(np.median(t))


def offset(cfg):
    """figure.offset [x, z]: where this figure's own origin sits from the turn axis, in its own coordinates
    (several figures on one turntable). Zero for a figure turning on the axis."""
    o = cfg.get("figure", {}).get("offset", [0, 0])
    return np.array([o[0], 0., o[1]])


def project(X, t, C, off=(0, 0, 0)):
    """Pixels of points X (n, 3) at turn angle t; C has f, e, cx, cy, ro. The camera is 5 units from the axis.
    off moves the figure's origin away from the axis (see offset)."""
    f, e, cx, cy, ro = [float(C[k]) for k in ("f", "e", "cx", "cy", "ro")]
    X = X + np.asarray(off, X.dtype)
    c, s = np.cos(t), np.sin(t)
    x, z, y = c * X[:, 0] + s * X[:, 2], -s * X[:, 0] + c * X[:, 2], X[:, 1]
    y2, d = np.cos(e) * y - np.sin(e) * z, 5 - np.sin(e) * y - np.cos(e) * z
    u, v = f * x / d, -f * y2 / d
    return cx + np.cos(ro) * u - np.sin(ro) * v, cy + np.sin(ro) * u + np.cos(ro) * v
