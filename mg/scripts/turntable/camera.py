"""Orbit camera from point tracks: focal length, elevation, centre column, roll and one turn angle per frame -> calib.npz.

The image row the camera points at cannot be solved from the tracks (it trades against elevation): it is given.
The free solve never closes the loop exactly. Matching frames one turn apart give the error, and the angles are
stretched evenly to make that turn 360 degrees; forcing closure inside the solve makes a kink."""
import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from ttlib import context, frame_ids, loop_stretch

cfg, D = context()
cam, fc, ids = cfg["camera"], cfg["frames"], frame_ids(cfg["frames"])
if cfg.get("figure", {}).get("from"):
    from split import shared_camera                   # one of several figures: the shared run's camera
    shared_camera(cfg, D)
    raise SystemExit(0)
if "renders" in cfg:
    from renders import render_camera                 # the renders' camera is known: no solve
    render_camera(cfg, D)
    raise SystemExit(0)
cap, small, fr, i = cv2.VideoCapture(str(D / "turn.mov")), [], {}, 0
want = set(ids)
while True:
    ok, f = cap.read()
    if not ok:
        break
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    y, x = (int(v * .08) for v in g.shape)
    small.append(cv2.resize(g[y:-y, x:-x], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.float32))
    if i in want:
        fr[i] = f
    i += 1

# matching frames one turn apart
turn, pairs = cam["turn_frames"], []
for a in (ids[0], ids[0] + 6, ids[0] + 12):
    b = np.arange(int(a + .9 * turn), min(int(a + 1.1 * turn), len(small)))
    err = [np.abs(small[a] - small[q]).mean() for q in b]
    pairs.append((a, int(b[int(np.argmin(err))])))
    print(f"frame {a} looks like frame {pairs[-1][1]} (difference {min(err):.2f})")

BG = cv2.imread(str(D / "bg.png")).astype(np.int16) if cam.get("features") == "background" else None

# Lucas-Kanade tracks, checked forwards and backwards
clahe = cv2.createCLAHE(3, (8, 8))
G = [clahe.apply(cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY)) for i in ids]
lk = dict(winSize=(13, 13), maxLevel=2, criteria=(3, 30, .01))
tracks, act = [], []
for k in range(len(ids)):
    if act:
        p = np.float32([t[-1][1] for t in act]).reshape(-1, 1, 2)
        q, st, _ = cv2.calcOpticalFlowPyrLK(G[k - 1], G[k], p, None, **lk)
        r, s2, _ = cv2.calcOpticalFlowPyrLK(G[k], G[k - 1], q, None, **lk)
        good = (st.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(p - r, axis=2).ravel() < .4)
        keep = []
        for t, o, x in zip(act, good, q.reshape(-1, 2)):
            if o:
                t.append((k, x.tolist()))
                keep.append(t)
            else:
                tracks.append(t)
        act = keep
    m, hsv = np.zeros_like(G[k]), cv2.cvtColor(fr[ids[k]], cv2.COLOR_BGR2HSV)
    if cam.get("features") == "background":              # unpainted (grey) model: differs from the known background
        m[np.abs(fr[ids[k]].astype(np.int16) - BG).max(2) > 25] = 255
    else:
        m[(hsv[..., 1] > 70) & (hsv[..., 2] > 35)] = 255     # coloured pixels: the figure, not a grey background
    m[:12] = 0
    m[-12:] = 0
    m[:, :10] = 0
    m[:, -10:] = 0
    m = cv2.erode(m, np.ones((3, 3)))
    for t in act:
        cv2.circle(m, tuple(int(v) for v in t[-1][1]), 5, 0, -1)
    new = cv2.goodFeaturesToTrack(G[k], 500 - min(len(act), 450), .01, 5, mask=m)
    if new is not None:
        act += [[(k, x.tolist())] for x in new.reshape(-1, 2)]
tracks = [t for t in tracks + act if len(t) >= 8 and np.ptp([x[1][0] for x in t]) > 12]
rng = np.random.default_rng(0)
if len(tracks) > 2500:
    tracks = [tracks[i] for i in rng.choice(len(tracks), 2500, replace=False)]
if len(tracks) < 200:
    raise SystemExit(f"only {len(tracks)} usable tracks: the recording is too short, blurred or grey")
ti = np.concatenate([[i] * len(t) for i, t in enumerate(tracks)])
fi = np.array([o[0] for t in tracks for o in t])
uv = np.array([o[1] for t in tracks for o in t])
F, N, KN = len(ids), len(tracks), 12
kf = np.linspace(0, F - 1, KN)


def cams(p):
    """p = f, elevation, cx, cy, roll, radians per step, then a spline of deviations from an even turn."""
    th = p[5] * (np.arange(F) - F / 2) + CubicSpline(kf, np.r_[0, p[6:6 + KN - 2], 0])(np.arange(F))
    return (*p[:5], th)


def points(p, W):
    """Best 3D point of every track for camera p (linear least squares)."""
    f, e, cx, cy, ro, th = cams(p)
    a = th[fi]
    ce, se, c, s = np.cos(e), np.sin(e), np.cos(a), np.sin(a)
    R0, R1, R2 = np.c_[c, 0 * a, s], np.c_[se * s, 0 * a + ce, -se * c], np.c_[-ce * s, 0 * a + se, ce * c]
    q = uv - [cx, cy]
    u, v = np.cos(ro) * q[:, 0] + np.sin(ro) * q[:, 1], np.sin(ro) * q[:, 0] - np.cos(ro) * q[:, 1]
    A = np.stack([f * R0 + u[:, None] * R2, f * R1 + v[:, None] * R2], 1) / 5
    b = np.stack([u * 5, v * 5], 1) / 5
    M, B = np.zeros((N, 3, 3)), np.zeros((N, 3))
    np.add.at(M, ti, np.einsum("n,nki,nkj->nij", W, A, A))
    np.add.at(B, ti, np.einsum("n,nki,nk->ni", W, A, b))
    return np.linalg.solve(M + np.eye(3) * 1e-3, B[..., None])[..., 0]


def resid(p, X):
    f, e, cx, cy, ro, th = cams(p)
    X, t = X[ti], th[fi]
    c, s = np.cos(t), np.sin(t)
    x, z, y = c * X[:, 0] + s * X[:, 2], -s * X[:, 0] + c * X[:, 2], X[:, 1]
    y2, d = np.cos(e) * y - np.sin(e) * z, 5 - np.sin(e) * y - np.cos(e) * z
    u, v = f * x / d, -f * y2 / d
    return np.stack([cx + np.cos(ro) * u - np.sin(ro) * v, cy + np.sin(ro) * u + np.cos(ro) * v], 1) - uv


def solve(p, free, scale, rounds):
    """Robust solve of the entries `free` of p; the points are eliminated."""
    W = np.ones(len(ti))

    def full(q):
        o = p.copy()
        o[free] = q
        return o
    for _ in range(rounds):
        r = np.linalg.norm(resid(p, points(p, W)), axis=1)
        sg = max(.5, np.median(r))
        W = 1 / (1 + (r / sg) ** 2) ** 2
        s = least_squares(lambda q: (np.sqrt(W)[:, None] * resid(full(q), points(full(q), W))).ravel(), p[free],
                          x_scale=scale, max_nfev=10)
        p = full(s.x)
    X = points(p, W)
    return p, X, np.linalg.norm(resid(p, X), axis=1)


def free_solve(spin):
    st = {"f": 1200, "elev": .05, "cx": fr[ids[0]].shape[1] / 2, **cam.get("start", {})}
    p = np.r_[st["f"], st["elev"], st["cx"], cam["centre_y"], 0, spin * 2 * np.pi / (turn / fc.get("step", 3)), np.zeros(KN - 2)]
    free = np.r_[0, 1, 2, 4:len(p)]
    p, X, r = solve(p, free, np.r_[100, .02, 3, .01, 1e-3, np.ones(KN - 2) * .01], 14)
    print(f"spin {spin:+d}: median error {np.median(r):.3f} px")
    return np.median(r), spin, p


spin = cam.get("spin", "auto")
med, spin, p = min((free_solve(s) for s in ((1, -1) if spin == "auto" else (spin,))), key=lambda t: t[0])
K = loop_stretch(pairs, ids, cams(p)[5])
p[5:] *= K
p, X, r = solve(p, np.r_[0, 1, 2, 4], np.r_[100, .02, 3, .01], 10)
f, e, cx, cy, ro, th = cams(p)
err = np.array([np.median(r[ti == i]) for i in range(N)])
np.savez(D / "calib.npz", p=p, f=f, e=e, cx=cx, cy=cy, ro=ro, th=th, ids=ids, X=X, te=err)

# frames around the front, to read front_deg from
deg, tiles = np.degrees(th), []
for a in range(-40, 45, 10):
    k = int(np.argmin(abs((deg - cam["front_deg"] - a + 180) % 360 - 180)))
    t = np.clip(fr[ids[k]] * 1.5, 0, 255).astype(np.uint8)
    cv2.putText(t, f"{ids[k]}: {deg[k] % 360:.1f} deg", (12, 30), 0, .8, (255, 255, 255), 2)
    tiles.append(t)
cv2.imwrite(str(D / "fronts.jpg"), np.hstack(tiles))
print(f"RESULT spin {spin:+d}, stretch {K:.4f}, median error {np.median(r):.3f} px, {(err < 1).sum()}/{N} tracks under 1 px, "
      f"f {f:.0f}, elevation {np.degrees(e):.2f} deg, cx {cx:.1f}")
