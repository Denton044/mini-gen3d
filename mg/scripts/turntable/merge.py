"""One closed sculpt from the parts, blended as distance fields -> solid.ply.

The bust above the seam, the body below it and in the keep_body regions; thin hanging parts (chains) straight from
the visual hull; anything clearly outside the hull is cut; a flat underside at floor_y."""
import gc

import numpy as np
import trimesh
from scipy import ndimage as ndi
from skimage import measure

from sdflib import Grid
from ttlib import context, soft_region, ss

cfg, D = context()
mc = cfg["merge"]
grid = Grid(mc["box"], mc["h"])
h, lo, n, floor = grid.h, grid.lo, grid.n, mc["floor_y"]
x, y, z = grid.axes()


def field(name, level):
    m = trimesh.load(D / name, process=False)
    v = np.array(m.vertices)
    if level:                                                 # lift a foot that the sculpt put below the floor
        (x0, x1), (y0, y1) = level["x"], level["y"]
        v[:, 1] += level["dy"] * ss((v[:, 0] - x0) / (x1 - x0)) * ss((v[:, 1] - y0) / (y1 - y0))
    d, bad = grid.sdf(v, np.array(m.faces))
    print(name, "open columns", bad, flush=True)
    return d


S = field("body.ply", mc.get("level"))
if "bust" in cfg:
    T, seam = field("bustfit.ply", None), mc["seam"]
    w = ss((y - seam["y"]) / seam["width"])
    if "torso" in seam:                                       # a lower, softer seam across the chest
        t = seam["torso"]
        tor = ss((t["half"] - abs(x - t["x"])) / t["soft"])
        w = w * (1 - tor) + ss((y - t["y"]) / t["width"]) * tor
    keep = 0
    for planes in mc.get("keep_body", {}).values():
        keep = np.maximum(keep, soft_region(planes, x, y, z))
    w = (w * (1 - keep)).astype(np.float32)
    S = S * (1 - w) + T * w
    del T, w, keep
gc.collect()

vol, hc = np.load(D / "hullvol.npy"), cfg["hull"]
h0, px = np.array(hc["box"][0]), 5 / float(np.load(D / "calib.npz")["f"])     # px: one footage pixel in figure units
low = ss((floor + .128 - y) / .05)                            # the frame edge hides the hem: loosen the hull there
for a in range(0, n[0], 40):
    g = np.meshgrid((x[a:a + 40, 0, 0] - h0[0]) / hc["h"], (y[0, :, 0] - h0[1]) / hc["h"], (z[0, 0] - h0[2]) / hc["h"], indexing="ij")
    hv = ndi.map_coordinates(vol, g, order=1, mode="nearest") * px
    s = np.maximum(S[a:a + 40], np.where(y > floor + .078, hv - .009 - .03 * low, -1))
    for p in mc.get("hull_parts", {}).values():
        ins = (np.sqrt((x[a:a + 40] - p["x"]) ** 2 + (z - p["z"]) ** 2) < p["r"]) & (y > p["y"][0]) & (y < p["y"][1])
        closed = ndi.maximum_filter1d(ndi.minimum_filter1d(hv, 4, axis=1), 4, axis=1)     # joins links one pixel apart
        s = np.where(ins, np.minimum(closed, hv) - .0008, s)
    S[a:a + 40] = s
S = np.maximum(S, floor - y)
if "feet" in mc:                                              # a scenic base in the footage: below the ankles keep the boots only
    ft = mc["feet"]
    out = np.full((S.shape[0], S.shape[2]), 1., np.float32)
    for cx_, cz_, rx, rz in ft["keep"]:
        e = (np.sqrt(((x[:, 0, :] - cx_) / rx) ** 2 + ((z[:, 0, :] - cz_) / rz) ** 2) - 1) * min(rx, rz)
        out = np.minimum(out, e)
    below = y[0, :, 0] < ft["below"]
    S[:, below, :] = np.maximum(S[:, below, :], out[:, None, :])
    for cx_, cz_, rx, rz, ang, y0, y1 in ft.get("cut", []):     # scenic props that rise above `below` (a rock slab)
        c, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        u, w_ = (x[:, 0, :] - cx_) * c + (z[:, 0, :] - cz_) * s_, -(x[:, 0, :] - cx_) * s_ + (z[:, 0, :] - cz_) * c
        e = (np.sqrt((u / rx) ** 2 + (w_ / rz) ** 2) - 1) * min(rx, rz)
        rows = (y[0, :, 0] >= y0) & (y[0, :, 0] <= y1)
        S[:, rows, :] = np.maximum(S[:, rows, :], -e[:, None, :])
    if "ref" in ft:                                           # under the ankles: the boot's own outline at ref, extruded down,
        yy = y[0, :, 0]                                       # joined with the sculpt close to it (base flanges go, gouges fill)
        sec = np.maximum(S[:, int(np.argmin(abs(yy - ft["ref"]))), :], out)
        under = yy < ft["ref"]
        S[:, under, :] = np.minimum(np.maximum(S[:, under, :], sec[:, None, :] - ft.get("margin", .006)), sec[:, None, :])
        S = np.maximum(S, floor - y)
if "scenic_base" in mc:                                       # keep the footage's base: its sculpted top on a clean rim
    sb = mc["scenic_base"]                                    # (the black rim drops out of the masks, so its sides and
    rad = np.sqrt((x[:, 0, :] - sb["centre"][0]) ** 2 + (z[:, 0, :] - sb["centre"][1]) ** 2)[:, None, :] - sb["r"]
    yy = y[0, :, 0][None, :, None]                            # underside come out ragged)
    S = np.maximum(S, np.where(yy < sb["top"] + sb.get("clip_above", .04), rad, -1))      # flanges outside the rim go
    rim = np.maximum(np.maximum(rad + np.clip(yy - sb["top"] + sb.get("bevel", .015), 0, None), floor - yy), yy - sb["top"])
    S = np.where(yy <= sb["top"], rim, np.minimum(S, rim)).astype(np.float32)
lab, k = ndi.label(S < 0, np.ones((3, 3, 3)))
size = ndi.sum(S < 0, lab, range(1, k + 1))
for j in np.argsort(size)[::-1][1:6]:
    print("dropped loose part", int(size[j]), "voxels near", (np.array(ndi.center_of_mass(lab == j + 1)) * h + lo).round(3).tolist())
S[np.isin(lab, 1 + np.nonzero(size < size.max() * .5)[0])] = .004
v, F, _, _ = measure.marching_cubes(ndi.gaussian_filter(S, .6), 0.)
m = max(trimesh.Trimesh(v * h + lo, F).split(only_watertight=False), key=lambda c: len(c.faces))
if m.volume < 0:
    m.invert()
trimesh.smoothing.filter_taubin(m, iterations=4)
m.export(D / "solid.ply")
if not m.is_watertight:
    raise SystemExit("the merged sculpt is not watertight")
print(f"RESULT {len(m.faces)} triangles, watertight, bounds {m.bounds.round(3).tolist()}")
