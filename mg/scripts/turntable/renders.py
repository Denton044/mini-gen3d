"""Rendered turntable views instead of a recording (deepwood-scout, 2026-12-17): still images of the model on a
flat background, taken by an orbit camera whose pose is known (here exported from Hero Forge's three.js viewer).

renders.dir holds one image per turn angle, named by renders.pattern with {az} the camera azimuth in degrees
(0 = the figure's front, increasing when the camera moves round to the figure's left hand, as in three.js with
y up). The camera looks at the axis point the figure frame calls the origin from renders.dist units away, at
renders.elev_deg above level, with a vertical field of view renders.fov_deg. Masks are the pixels that differ
from the flat background colour, less enclosed gaps of exactly that colour; there is no camera solve, so calib.npz is written from these numbers.

The figure frame (camera 5 units from the axis) is the viewer's world scaled by 5 / renders.dist and centred on
the look-at point."""
import shutil

import cv2
import numpy as np
from scipy import ndimage as ndi

from ttlib import frame_ids


def _cfg(cfg):
    r = cfg["renders"]
    return r, list(range(0, 360, r["step_deg"]))


def _path(cfg, D, az):
    r = cfg["renders"]
    return D.parents[3] / r["dir"] / r["pattern"].format(az=az)


def render_masks(cfg, D):
    r, azs = _cfg(cfg)
    ids = frame_ids(cfg["frames"])
    if len(ids) != len(azs):
        raise SystemExit(f"frames.first..last must give {len(azs)} frames, one per {r['step_deg']} degrees")
    for sub in ("fr", "mk"):
        (D / sub).mkdir(parents=True, exist_ok=True)
    bgc = np.array(r.get("background", [128, 128, 128])[::-1], np.float32)        # given as RGB
    tiles, area, show = [], [], set(np.linspace(0, len(ids) - 1, 10).astype(int))
    for j, (i, az) in enumerate(zip(ids, azs)):
        p = _path(cfg, D, az)
        f = cv2.imread(str(p))
        if f is None:
            raise SystemExit(f"missing render {p}")
        cv2.imwrite(str(D / f"fr/{i:04d}.png"), f)
        diff = np.abs(f.astype(np.float32) - bgc).max(2)
        bgpix = diff < r.get("threshold", 10)
        lab, _ = ndi.label(bgpix)                                 # background = flat pixels connected to the border
        edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        m = ~np.isin(lab, edge[edge > 0])
        hole = diff < r.get("hole_threshold", 3)                  # enclosed gaps (between legs, under a cloak):
        hl, n = ndi.label(hole & m)                               # exact background colour, big enough not to be
        if n:                                                     # a grey patch on the figure
            sz = ndi.sum(np.ones_like(hl), hl, range(1, n + 1))
            m &= ~np.isin(hl, 1 + np.nonzero(sz >= r.get("hole_px", 200))[0])
        k, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        m = np.isin(l, [q for q in range(1, k) if st[q, 4] > 25]).astype(np.uint8) * 255
        cv2.imwrite(str(D / f"mk/{i:04d}.png"), m)
        cv2.imwrite(str(D / f"mk/c{i:04d}.png"), m)
        area.append(int((m > 0).sum()))
        if j in show:
            t = cv2.resize(f, None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
            cn, _ = cv2.findContours(cv2.resize(m, t.shape[1::-1], interpolation=cv2.INTER_NEAREST), cv2.RETR_CCOMP, 1)
            cv2.drawContours(t, cn, -1, (255, 255, 0), 1)
            cv2.putText(t, f"{i}: az {az}", (8, 24), 0, .7, (0, 0, 255), 2)
            tiles.append(t)
    cv2.imwrite(str(D / "bg.png"), np.broadcast_to(bgc, f.shape).astype(np.uint8))
    cv2.imwrite(str(D / "masks.jpg"), np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))
    print(f"RESULT {len(ids)} renders, mask area {min(area)}..{max(area)} px")


def render_camera(cfg, D):
    r, azs = _cfg(cfg)
    ids = np.array(frame_ids(cfg["frames"]))
    h = cv2.imread(str(D / f"fr/{ids[0]:04d}.png")).shape[0]
    f = h / 2 / np.tan(np.radians(r["fov_deg"]) / 2)
    e = np.radians(r["elev_deg"])
    cx, cy = r.get("cx", h / 2), r.get("cy", h / 2)
    th = -np.radians(np.array(azs, float))                    # the camera moving round = the figure turning back
    np.savez(D / "calib.npz", p=np.zeros(0), f=f, e=e, cx=cx, cy=cy, ro=0., th=th, ids=ids, X=np.zeros((0, 3)),
             te=np.zeros(0))
    deg, tiles = np.degrees(th), []
    for a in range(-40, 45, 10):
        k = int(np.argmin(abs((deg - cfg["camera"]["front_deg"] - a + 180) % 360 - 180)))
        t = cv2.resize(cv2.imread(str(D / f"fr/{ids[k]:04d}.png")), None, fx=.3, fy=.3, interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"{ids[k]}: {deg[k] % 360:.1f} deg", (8, 24), 0, .6, (255, 255, 255), 2)
        tiles.append(t)
    cv2.imwrite(str(D / "fronts.jpg"), np.hstack(tiles))
    print(f"RESULT camera from renders: f {f:.1f} px, elevation {r['elev_deg']} deg, {len(ids)} views every {r['step_deg']} deg, "
          f"one figure unit = {r['dist'] / 5:.3f} viewer units")
