"""Frames of the recording -> fr/, figure masks -> mk/ (isnet) and mk/c* (isnet + background difference), bg.png, masks.jpg.

isnet alone loses chain links and sword tips; the difference from the static background brings them back. The
background is the median of each pixel over the frames where it is clearly outside the figure.

frames.mask_video: the masks are read from a silhouette pass instead (same frames, figure brighter than 110), for
a figure the cut-out model cannot separate (a black horse on the viewer's dark background)."""
import warnings

import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove

from ttlib import ROOT_OF, context, frame_ids

cfg, D = context()
fr = cfg["frames"]
if cfg.get("figure", {}).get("from"):
    from split import split_masks                     # one of several figures: cut its masks from the shared run
    split_masks(cfg, D)
    raise SystemExit(0)
if "renders" in cfg:
    from renders import render_masks                  # still renders with a known camera, not a recording
    render_masks(cfg, D)
    raise SystemExit(0)
IDS = frame_ids(fr)
(D / "fr").mkdir(parents=True, exist_ok=True)
(D / "mk").mkdir(exist_ok=True)
cap, F, i = cv2.VideoCapture(str(D / "turn.mov")), [], 0
want = set(IDS)
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i in want:
        F.append(f)
    i += 1
if len(F) != len(IDS):
    raise SystemExit(f"the recording has {i} frames, frames.last is {fr['last']}")
F, A = np.array(F), []
exact = fr.get("mask_video")                         # a second pass of the same turn with the figure in one flat bright colour
if exact:
    cap, S, i = cv2.VideoCapture(str(ROOT_OF(D) / exact)), {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            S[i] = ((f.max(2) > 110) * 255).astype(np.uint8)
        i += 1
    if len(S) != len(IDS) or S[IDS[0]].shape != F[0].shape[:2]:
        raise SystemExit(f"frames.mask_video has {i} frames of {f.shape[1::-1] if i else None}: it must match the recording")
ses = None if exact else new_session("isnet-general-use")
for i, f in zip(IDS, F):
    cv2.imwrite(str(D / f"fr/{i:04d}.png"), f)
    if exact:
        A.append(S[i])
        cv2.imwrite(str(D / f"mk/{i:04d}.png"), S[i])
        continue
    x = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    a = np.array(remove(Image.fromarray(x[..., ::-1]), session=ses, only_mask=True))
    a = cv2.resize(a, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA)
    A.append(a)
    cv2.imwrite(str(D / f"mk/{i:04d}.png"), a)
A = np.array(A)

bg, ok = np.zeros(F.shape[1:], np.float32), np.zeros(F.shape[1:3], bool)
out = np.array([cv2.dilate(a, np.ones((9, 9))) for a in A]) < 20
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)      # pixels never outside the figure: filled below
    for y in range(F.shape[1]):
        for ch in range(3):
            bg[y, :, ch] = np.nanmedian(np.where(out[:, y], F[:, y, :, ch].astype(np.float32), np.nan), 0)
        ok[y] = out[:, y].sum(0) > 5
w, b2 = ok.astype(np.float32), np.nan_to_num(bg)
blur = lambda x: cv2.GaussianBlur(x, (0, 0), 18)
bg = np.where(ok[..., None], b2, blur(b2 * w[..., None]) / np.maximum(blur(w), 1e-3)[..., None])
cv2.imwrite(str(D / "bg.png"), bg)

area, tiles, show = [], [], set(np.linspace(0, len(IDS) - 1, 10).astype(int))
for j, (i, f, a) in enumerate(zip(IDS, F, A)):
    df = cv2.GaussianBlur(np.abs(f.astype(np.float32) - bg).max(2), (3, 3), 0)
    sat = f.max(2).astype(int) - f.min(2)
    near = cv2.dilate((a > 110).astype(np.uint8), np.ones((25, 25))) > 0
    m = (a > 110) | ((df > 14) & (sat > 22) & near) | ((df > 26) & near)
    m &= ~((df < 5) & (a < 200))
    if exact:
        m = a > 110
    if fr.get("grow_above"):                             # dark thin props isnet drops (scholar's trident in the back views)
        cand = df > 12                                   # background noise is about 2-6 here
        cand[fr["grow_above"]:] = 0                      # not into the floor shadow
        k, l = cv2.connectedComponents((cand | m).astype(np.uint8))
        m = np.isin(l, np.unique(l[m & (l > 0)]))
    s = fr.get("side", 8)
    m[:fr.get("top", 0)] = 0
    m[:, :s] = 0
    m[:, m.shape[1] - s:] = 0
    m[fr.get("bottom", m.shape[0]):] = 0
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2)))
    k, l, st, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(l, [q for q in range(1, k) if st[q, 4] > 25]).astype(np.uint8) * 255
    cv2.imwrite(str(D / f"mk/c{i:04d}.png"), m)
    area.append(int((m > 0).sum()))
    if j in show:
        t = np.clip(f * 1.8, 0, 255).astype(np.uint8)
        cn, _ = cv2.findContours(m, cv2.RETR_CCOMP, 1)
        cv2.drawContours(t, cn, -1, (255, 255, 0), 1)
        cv2.putText(t, str(i), (8, 24), 0, .7, (0, 0, 255), 2)
        tiles.append(t)
cv2.imwrite(str(D / "masks.jpg"), np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))
print(f"RESULT {len(IDS)} frames, background known {ok.mean():.3f}, mask area {min(area)}..{max(area)} px")
