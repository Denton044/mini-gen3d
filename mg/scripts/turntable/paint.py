"""Paint an unpainted (grey) sculpt in another figure's scheme -> color.glb (repainted), painted.png, paintcheck.jpg.

zombie-pair, 2026-12-17: the recording shows bare grey sculpts; the user wanted the approved zombie's paint and base.
The footage still gives the shading (tex.png from the texture step): each texel's brightness, ranked within its
region, picks a colour from that region's colours on the source figure (palette.npz, darkest to lightest), mixed
with a 3D noise so the paint is mottled. Regions are shapes in figure coordinates (paint.regions, first match wins,
default paint.default). Base texels take the colour of the nearest point of the source base (merge.base), the rim
paint.rim. Eyes glow (paint.eyes, around landmarks3d.json)."""
import json

import trimesh.visual as tv
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from common import *
from ttlib import ROOT_OF, in_boxes, soft_region

pc, TS = cfg["paint"], cfg["lowpoly"].get("texture", 2048)
L = np.load(D / "low.npz")
vm, fuv, uv = L["vm"], L["fuv"].astype(np.int32), L["uv"]
V, F, UV, Nv = tensor(L["v"][vm]), tensor(fuv, torch.int32), tensor(uv), tensor(L["n"][vm])
r, _ = dr.rasterize(glctx, torch.cat([UV * 2 - 1, torch.full_like(UV[:, :1], .5), torch.ones_like(UV[:, :1])], 1)[None], F, (TS, TS))
cov = (r[0, ..., 3] > 0).cpu().numpy()
ys, xs = np.nonzero(cov)
P = interp(V, r, F).cpu().numpy()[ys, xs].astype(np.float64)
src = cv2.imread(str(D / "tex.png"))[..., ::-1].astype(np.float32)
lum = (src[ys, xs] @ [.3, .59, .11]) / 255.
pal = np.load(ROOT_OF(D) / pc["palette"])


def noise(P, scale, seed):
    """Smooth 3D value noise in 0..1 at the given wavelength (figure units)."""
    g = np.random.default_rng(seed).random((64, 64, 64)).astype(np.float32)
    g = ndi.gaussian_filter(g, 1.2, mode="wrap")
    g = (g - g.min()) / (g.max() - g.min())
    q = (P / scale * 4) % 64
    n = ndi.map_coordinates(g, q.T, order=1, mode="wrap")
    q2 = (P / scale * 10 + 17) % 64                          # a finer octave, as the brush-stippled mottle has
    n = .65 * n + .35 * ndi.map_coordinates(g, q2.T, order=1, mode="wrap")
    return (n - n.min()) / max(n.max() - n.min(), 1e-6)


def inside(P, shapes):
    m = np.zeros(len(P), bool)
    for s in shapes:
        if "box" in s:
            k = in_boxes(P, [s["box"]])
        elif "sphere" in s:
            k = np.linalg.norm(P - s["sphere"][:3], axis=1) < s["sphere"][3]
        elif "ellipsoid" in s:                                 # [x, y, z, rx, ry, rz]
            e = np.array(s["ellipsoid"])
            k = (((P - e[:3]) / e[3:]) ** 2).sum(1) < 1
        else:
            k = soft_region([[*pl[:4], 1e-6] for pl in s["planes"]], P[:, 0], P[:, 1], P[:, 2]) > .5
        if "not" in s:
            k &= ~inside(P, s["not"])
        m |= k
    return m


label = np.full(len(P), pc.get("default", "cloth"), object)
done = np.zeros(len(P), bool)
amp = pc.get("edge_wobble", 0.)                              # ragged region edges rather than straight cuts
Pw = P + amp * (np.stack([noise(P, .05, 11 + a) for a in range(3)], 1) - .5) if amp else P
for reg in pc["regions"]:
    k = inside(Pw, reg["shapes"]) & ~done
    label[k], done = reg["name"], done | k

# base: nearest coloured point of the source base, in its own frame
base = np.zeros(len(P), bool)
out = np.zeros((len(P), 3), np.float32)
if "base" in cfg["merge"]:
    bc = cfg["merge"]["base"]
    B = np.load(ROOT_OF(D) / bc["npz"])
    sc, a = bc["scale"], np.radians(bc.get("rot_deg", 0))
    u, w = (P[:, 0] - bc["at"][0]) / sc, (P[:, 2] - bc["at"][1]) / sc
    xo, zo = np.cos(a) * u + np.sin(a) * w + B["centre"][0], -np.sin(a) * u + np.cos(a) * w + B["centre"][1]
    yo = (P[:, 1] - bc.get("dy", 0)) / sc
    gx = (xo - B["ax"][0]) / (B["ax"][1] - B["ax"][0])
    gz = (zo - B["az"][0]) / (B["az"][1] - B["az"][0])
    Gm = ndi.maximum_filter(np.nan_to_num(B["G"], nan=float(B["rim_top"])), 5)     # covers the steep sides of rocks
    g = ndi.map_coordinates(Gm, [gz, gx], order=1, mode="nearest")
    rad = np.hypot(xo - B["centre"][0], zo - B["centre"][1])
    base = yo < g + pc.get("base_above", .008) / sc
    rim = base & ((rad > float(B["r"]) - .006) | (yo < float(B["rim_top"]) + .002))
    _, i = cKDTree(B["pts"]).query(np.c_[xo, yo, zo][base & ~rim], k=4, workers=-1)
    out[base & ~rim] = B["rgb"][i].mean(1)
    out[rim] = pc.get("rim", [40, 46, 52])
    label[base] = "base"

keep = pc.get("keep_figure", False)                      # a painted model on a borrowed base: the footage stays on the figure
if keep:
    out[~base] = src[ys, xs][~base]
if keep and "grey" in pc:                                  # painted model, clothes repainted grey (zombie-d): cloth is the
    gc = pc["grey"]                                        # dark texels inside shapes; inside always it is every texel
    hsv = cv2.cvtColor((src[ys, xs][None] / 255).astype(np.float32), cv2.COLOR_RGB2HSV)[0]
    blood = (hsv[:, 1] > gc.get("blood_sat", .5)) & ((hsv[:, 0] < 18) | (hsv[:, 0] > 340)) & (lum > .12)
    lumf = lum
    if gc.get("smooth"):                                   # brightness averaged over nearby surface: dirt on skin stays skin
        sub = np.random.default_rng(0).choice(len(P), min(len(P), 200000), replace=False)
        _, nn = cKDTree(P[sub]).query(P, k=gc["smooth"], workers=-1)
        lumf = lum[sub][nn].mean(1)
    dark = lumf < gc.get("skin_lum", .47)
    cl = ~base & ~inside(Pw, gc.get("keep", [])) & ((inside(Pw, gc["shapes"]) & dark) | inside(Pw, gc.get("always", []))) & ~blood
    out[cl] = np.clip(lum[cl] * 255 * gc.get("gain", .9) + gc.get("lift", 25), 0, 255)[:, None] * np.array(gc.get("tint", [.98, .98, 1.]))
    label[cl] = "cloth_grey"
for name in (set() if keep else set(label) - {"base"}):
    k = label == name
    if name not in pal:
        out[k] = pc["flat"][name]
        continue
    t = pal[name] * pc.get("gain", {}).get(name, 1.)
    rank = np.argsort(np.argsort(lum[k])) / max(k.sum() - 1, 1)              # brightness rank within the region
    mix = pc.get("mottle", .45)
    q = np.clip(rank * (1 - mix) + mix * noise(P[k], pc.get("mottle_scale", .12), 1), 0, 1)
    out[k] = t[(q * (len(t) - 1)).astype(int)]
    for b in pc.get("blotches", {}).get(name, []):                # [colour r, g, b, strength, threshold, scale, seed]
        n = noise(P[k], b[5], int(b[6]))
        wgt = np.clip((n - b[4]) / pc.get("blotch_soft", .2), 0, 1)[:, None] * b[3]
        out[k] = out[k] * (1 - wgt) + np.array(b[:3]) * wgt

if pc.get("shade") and not keep:                                          # the sculpt's recesses from the footage, as a wash would darken them
    fig = label != "base"
    rel = lum[fig] / max(np.median(lum[fig]), 1e-3)
    out[fig] *= ((1 - pc["shade"]) + pc["shade"] * np.clip(rel, .25, 1.25))[:, None]
if "eyes" in pc and not keep:                                              # glowing eyes round the eye landmarks
    lm = json.load(open(D / "landmarks3d.json"))
    for e in lm.values():
        d = np.linalg.norm(P - e["xyz"], axis=1)
        wgt = np.clip((pc["eyes"]["r"] - d) / (pc["eyes"]["r"] * .5), 0, 1)[:, None]
        out = out * (1 - wgt) + np.array(pc["eyes"]["colour"]) * wgt

T = np.zeros((TS, TS, 3), np.float32)
T[ys, xs] = out
_, (a_, b_) = ndi.distance_transform_edt(~cov, return_indices=True)
img = np.clip(T[a_, b_], 0, 255).astype(np.uint8)
cv2.imwrite(str(D / "painted.png"), img[..., ::-1])
m = trimesh.Trimesh(L["v"][vm], fuv, vertex_normals=L["n"][vm], process=False)
m.visual = tv.TextureVisuals(uv=np.c_[uv[:, 0], 1 - uv[:, 1]], material=tv.material.PBRMaterial(
    name="figure", baseColorTexture=Image.fromarray(img), metallicFactor=0., roughnessFactor=.85))
m.export(D / "color.glb")

# region labels and paint from four sides, lit by the footage shading only through the palette
cols = {n: np.random.default_rng(abs(hash(n)) % 999).integers(60, 255, 3) for n in set(label)}
LT = np.zeros((TS, TS, 3), np.float32)
LT[ys, xs] = np.array([cols[n] for n in label])
LT = LT[a_, b_]
tiles = []
for tex_ in (LT, img.astype(np.float32)):
    row = []
    for az in (0, 90, 180, 270):
        M = mvp(np.radians(az))
        rr, _ = dr.rasterize(glctx, clip(V, M), F, (H, W))
        o = dr.texture(tensor(tex_ / 255.)[None].contiguous(), interp(UV, rr, F)[None].contiguous(), filter_mode="linear")[0].cpu().numpy()
        row.append(o * (rr[0, ..., 3:] > 0).cpu().numpy() + (rr[0, ..., 3:] == 0).cpu().numpy() * .85)
    tiles.append(np.hstack(row))
cv2.imwrite(str(D / "paintcheck.jpg"), (np.vstack(tiles)[..., ::-1] * 255).clip(0, 255).astype(np.uint8))
print("RESULT " + ", ".join(f"{n} {(label == n).mean():.3f}" for n in sorted(set(label))))
