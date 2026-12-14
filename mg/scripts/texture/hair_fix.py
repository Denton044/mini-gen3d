"""Clean the sides and back of the hair in texture space: hair colour, deblock, procedural strands.

    python hair_fix.py <texel-maps.npz> <base.png> <head_face_index.npy> <head-thickness.npy>
        <face-weight.png> <out_dir> [--thin 0.06] [--ymin 0.66] [--front 0.35,0.6] [--chroma 1.0]
        [--lcompress 0.55] [--smooth 3] [--strand 0.10] [--strand-freq 90] [--lift 0]
        [--feather3d 0.012] [--thinfrac f.npy] [--head-maps head.npz] [--pal-pct 50] [--pad 4]

Region (all per texel, from texel_maps.py): head triangles (head_face_index) that are thick (thickness from
thickness.py > --thin, so ears and spikes are left alone), above y = --ymin, outside the face (face weight > 0.05,
front-facing, dilated). Weight fades out on front-facing surfaces (normal +Z smoothstep over --front, reversed) so
the good front strands stay, then is feathered in 3D (--feather3d radius) against the face, ears and body.
Palette: median Lab of the kept front strands (region texels with normal +Z > 0.6).
Inside the region: a,b move to the palette (x --chroma); L is smoothed (mask-aware Gaussian, sigma --smooth texels),
pulled toward the palette L by --lcompress, raised by --lift, and modulated by vertical strand noise computed from
3D position (cylinder angle around the skull axis x --strand-freq, y x 6), so it is seamless across UV islands.
Writes basecolor.png, weight.png, run.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
for k in ("maps", "base", "index", "thick", "face", "out"):
    ap.add_argument(k)
ap.add_argument("--thin", type=float, default=0.06)
ap.add_argument("--ymin", type=float, default=0.66)
ap.add_argument("--front", default="0.35,0.6")
ap.add_argument("--chroma", type=float, default=1.0)
ap.add_argument("--lcompress", type=float, default=0.55)
ap.add_argument("--smooth", type=float, default=3.0)
ap.add_argument("--strand", type=float, default=0.10)
ap.add_argument("--strand-freq", type=float, default=90)
ap.add_argument("--lift", type=float, default=0.0)
ap.add_argument("--bshift", type=float, default=0.0, help="added to the palette's Lab b (more golden when positive)")
ap.add_argument("--feather3d", type=float, default=0.012, help="3D feather radius in glTF units (replaces the old UV-space feather)")
ap.add_argument("--thinfrac", help="per head triangle fraction of thin neighbours (3D, r 0.02); thin triangles below 0.5 are internal-layer hits, not ears, and are treated as thick")
ap.add_argument("--head-maps", help="texel_maps.py --conservative output for head.glb (indices are head-local)")
ap.add_argument("--pal-pct", type=float, default=50, help="palette L percentile of the kept front strands (a,b stay median)")
ap.add_argument("--pad", type=int, default=4, help="texels of colour padding into uncovered atlas space next to the region")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

d = np.load(a.maps)
tri, pos, nrm = d["tri"], d["pos"], d["nrm"]
H, W = tri.shape
idx = np.load(a.index)
th = np.load(a.thick)
thick = np.full(tri.max() + 1, np.nan, np.float32)
th = np.where(np.isfinite(th), th, 9.0)
if a.thinfrac:
    th = np.where((th <= a.thin) & (np.load(a.thinfrac) < 0.5), 9.0, th)
thick[idx] = th
cov = (tri >= 0).astype(np.float32)
if a.head_maps:  # head-only raster (texel_maps.py --conservative on head.glb): head triangles win every texel they use
    hd = np.load(a.head_maps)
    ht = hd["tri"]
    hm = ht >= 0
    tri = np.where(hm, idx[np.maximum(ht, 0)], tri)
    pos = np.where(hm[..., None], hd["pos"], pos)
    nrm = np.where(hm[..., None], hd["nrm"], nrm)
    cov = np.maximum(cov, hm.astype(np.float32))
T = np.where(tri >= 0, thick[np.maximum(tri, 0)], np.nan)
head = ~np.isnan(T)
nz = nrm[..., 2]
face = cv2.resize(cv2.imread(a.face, 0), (W, H)) / 255.0
face = (face > 0.05) & head & (nz > 0.0)
face = cv2.dilate(face.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
region = head & (T > a.thin) & ~face & (pos[..., 1] > a.ymin)

f0, f1 = [float(v) for v in a.front.split(",")]
q = np.clip((nz - f0) / (f1 - f0), 0, 1)
w = region * (1 - q * q * (3 - 2 * q))
w = w.astype(np.float32)
if a.feather3d > 0:  # feather in 3D: share of region samples near each texel's surface point (seam-free)
    from scipy.spatial import cKDTree
    covered = (tri >= 0) & ~np.isnan(T)
    P = pos[covered]
    R = region[covered]
    sub = np.random.default_rng(3).choice(len(P), min(len(P), 60000), replace=False)
    kd = cKDTree(P[sub])
    near = kd.query_ball_point(pos[region], a.feather3d)
    share = np.array([R[sub][n].mean() if len(n) else 1.0 for n in near], np.float32)
    share = np.clip((share - 0.5) * 2, 0, 1)  # 0 at the boundary midpoint, 1 well inside
    w[region] *= share * share * (3 - 2 * share)

bgr = cv2.imread(a.base)
lab = cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)  # L 0-100, a/b about -127..127
L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
good = region & (nz > 0.6)
pal = np.median(lab[good], axis=0)
pal[0] = np.percentile(lab[good][:, 0], a.pal_pct)
bright = good & (L >= pal[0])
pal[1:] = np.median(lab[bright][:, 1:], axis=0)
pal_sd = lab[good].std(axis=0)
pal[2] += a.bshift

m = region.astype(np.float32)
den = cv2.GaussianBlur(m, (0, 0), a.smooth) + 1e-6
Ls = cv2.GaussianBlur(L * m, (0, 0), a.smooth) / den
As = cv2.GaussianBlur(A * m, (0, 0), a.smooth) / den
Bs = cv2.GaussianBlur(B * m, (0, 0), a.smooth) / den

# vertical strand noise, periodic around the skull axis
cx, cz = np.median(pos[region & (pos[..., 1] > 0.8)][:, [0, 2]], axis=0)
theta = np.arctan2(pos[..., 0] - cx, pos[..., 2] - cz)
rng = np.random.default_rng(7)


def vnoise(u, v, period):
    lat = rng.random((int(period), 64)).astype(np.float32)
    iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - iu, v - iv
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    g = lambda i, j: lat[i % int(period), j % 64]
    return (g(iu, iv) * (1 - fu) * (1 - fv) + g(iu + 1, iv) * fu * (1 - fv) +
            g(iu, iv + 1) * (1 - fu) * fv + g(iu + 1, iv + 1) * fu * fv)


per = int(a.strand_freq)
u = (theta + np.pi) / (2 * np.pi) * per
v = pos[..., 1] * 6
n = 0.6 * vnoise(u, v, per) + 0.3 * vnoise(u * 2, v * 2, per * 2) + 0.1 * vnoise(u * 4, v * 3, per * 4)
n = (n - 0.5) * 2  # about -1..1

Ln = (Ls * (1 - a.lcompress) + pal[0] * a.lcompress + a.lift) * (1 + a.strand * n)
An = As * (1 - a.chroma) + pal[1] * a.chroma
Bn = Bs * (1 - a.chroma) + pal[2] * a.chroma
new = np.stack([Ln, An, Bn], -1).astype(np.float32)
mix = lab * (1 - w[..., None]) + new * w[..., None]
if a.pad > 0:  # uncovered texels near the region take the region's new colour (bilinear sampling bleeds them in)
    wr = (w > 0.5).astype(np.float32)
    k = 2 * a.pad + 1
    num = cv2.blur(mix * wr[..., None], (k, k))
    dn = cv2.blur(wr, (k, k))
    fill = (cov == 0) & (dn > 0)
    mix[fill] = num[fill] / dn[fill][:, None]
o = cv2.cvtColor(mix, cv2.COLOR_LAB2BGR)
cv2.imwrite(str(out / "basecolor.png"), (np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8))
cv2.imwrite(str(out / "weight.png"), (np.clip(w, 0, 1) * 255).astype(np.uint8))
run = {k: v for k, v in vars(a).items()}
run.update({"palette_lab": [round(float(x), 2) for x in pal], "palette_sd": [round(float(x), 2) for x in pal_sd],
            "skull_axis_xz": [float(cx), float(cz)], "texels_region": int(region.sum()),
            "texels_good": int(good.sum())})
json.dump(run, open(out / "run.json", "w"), indent=1)
print(json.dumps({k: run[k] for k in ("palette_lab", "palette_sd", "texels_region", "texels_good")}))
