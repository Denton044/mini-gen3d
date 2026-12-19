"""Several figures on one turntable (zombie-pair, 2026-12-17): each figure is its own character whose masks and
camera come from the shared run (figure.from). The shared run's hull (hull.keep "all") has one piece per figure;
a figure's mask in each frame is the shared mask inside that piece's outline, widened by figure.grow_px. Where the
other figure stands in front, its pixels inside the outline stay in the mask: the hull is then too big there, never
cut away."""
import shutil

import cv2
import numpy as np
import trimesh

from ttlib import frame_ids, project


def source(cfg, D):
    S = D.parents[2] / cfg["figure"]["from"] / "tt" / "data"
    if not (S / "calib.npz").exists():
        raise SystemExit(f"run the shared character first: no {S / 'calib.npz'}")
    return S


def piece(cfg, S):
    """The shared hull's piece nearest figure.piece (x, z in the shared run's coordinates)."""
    parts = trimesh.load(S / "hull.ply").split(only_watertight=False)
    want = np.array(cfg["figure"]["piece"], float)
    return min(parts, key=lambda m: np.linalg.norm(m.bounds.mean(0)[[0, 2]] - want))


def split_masks(cfg, D):
    S = source(cfg, D)
    C = np.load(S / "calib.npz")
    ids, th = list(C["ids"]), C["th"]
    m = piece(cfg, S)
    grow = cfg["figure"].get("grow_px", 6)
    for sub in ("fr", "mk"):
        (D / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(S / "bg.png", D / "bg.png")
    tiles, show, cover = [], set(np.linspace(0, len(ids) - 1, 10).astype(int)), []
    for j, i in enumerate(frame_ids(cfg["frames"])):
        k = ids.index(i)
        f = cv2.imread(str(S / f"fr/{i:04d}.png"))
        cv2.imwrite(str(D / f"fr/{i:04d}.png"), f)
        sm = cv2.imread(str(S / f"mk/c{i:04d}.png"), 0)
        u, v = project(m.vertices, th[k], C)
        reg = np.zeros_like(sm)
        cv2.fillPoly(reg, list(np.round(np.stack([u, v], 1)[m.faces] * 4).astype(np.int32)), 255, shift=2)
        reg = cv2.dilate(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
        out = np.where(reg > 0, sm, 0).astype(np.uint8)
        cv2.imwrite(str(D / f"mk/c{i:04d}.png"), out)
        cover.append(int((out > 0).sum()))
        if j in show:
            t = np.clip(f * 1.8, 0, 255).astype(np.uint8)
            cn, _ = cv2.findContours(out, cv2.RETR_CCOMP, 1)
            cv2.drawContours(t, cn, -1, (255, 255, 0), 1)
            cv2.putText(t, str(i), (8, 24), 0, .7, (0, 0, 255), 2)
            tiles.append(t)
    cv2.imwrite(str(D / "masks.jpg"), np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))
    print(f"RESULT split from {cfg['figure']['from']}: piece {m.bounds.round(3).tolist()}, mask area {min(cover)}..{max(cover)} px")


def shared_camera(cfg, D):
    S = source(cfg, D)
    shutil.copy(S / "calib.npz", D / "calib.npz")
    C = np.load(D / "calib.npz")
    deg, ids, tiles = np.degrees(C["th"]), C["ids"], []
    for a in range(-40, 45, 10):
        k = int(np.argmin(abs((deg - cfg["camera"]["front_deg"] - a + 180) % 360 - 180)))
        t = np.clip(cv2.imread(str(D / f"fr/{ids[k]:04d}.png")) * 1.5, 0, 255).astype(np.uint8)
        cv2.putText(t, f"{ids[k]}: {deg[k] % 360:.1f} deg", (12, 30), 0, .8, (255, 255, 255), 2)
        tiles.append(t)
    cv2.imwrite(str(D / "fronts.jpg"), np.hstack(tiles))
    print(f"RESULT camera from {cfg['figure']['from']}")
