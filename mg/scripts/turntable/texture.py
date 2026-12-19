"""Atlas colour from the footage -> tex.png, color.glb, texcheck.jpg; eye landmarks -> landmarks3d.json.

Two averages over all frames: many views (cos^6) give the broad colour without seams, the squarest views (cos^40)
give the detail. The face uses only frames near its front, or the eyes of neighbouring frames smear."""
import json

import trimesh.visual as tv
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from common import *
from ttlib import in_boxes

tc, TS, fc = cfg["texture"], cfg["lowpoly"].get("texture", 2048), np.array(cfg["lowpoly"]["face"]["centre"])
L = np.load(D / "low.npz")
vm, fuv, uv = L["vm"], L["fuv"].astype(np.int32), L["uv"]
V, F, UV, Nv = tensor(L["v"][vm]), tensor(fuv, torch.int32), tensor(uv), tensor(L["n"][vm])
r, _ = dr.rasterize(glctx, torch.cat([UV * 2 - 1, torch.full_like(UV[:, :1], .5), torch.ones_like(UV[:, :1])], 1)[None], F, (TS, TS))
cov = (r[0, ..., 3] > 0).cpu().numpy()
ys, xs = np.nonzero(cov)
P3 = interp(V, r, F).cpu().numpy()[ys, xs].astype(np.float64)
N3 = interp(Nv, r, F)
N3 = (N3 / N3.norm(dim=-1, keepdim=True).clamp(min=1e-6)).cpu().numpy()[ys, xs]
tone = lambda im: np.clip(im[..., ::-1] / 255. * tc.get("gain", 1.), 0, 1) ** tc.get("gamma", 1.)
face = np.clip((tc.get("face_r", .125) - np.linalg.norm((P3 - fc) / [1, 1.25, 1.2], axis=1)) / .03, 0, 1) * np.clip((N3[:, 2] + .05) / .25, 0, 1)
thin = in_boxes(P3, tc.get("thin", []))                       # ears, spikes: background colour leaks in easily
BG = tone(crop(cv2.imread(str(D / "bg.png"))))
BG_RGB = cfg.get("renders", {}).get("background", [128, 128, 128])
A, S = np.zeros((2, len(P3), 3)), np.zeros((2, len(P3)))

def add_view(im, dt, M, bg, dg, gain=1.):
    """Add one view's colours to the two averages. im, dt: image and distance inside its mask; M: its matrix."""
    hh, ww = im.shape[:2]
    Mn = M.cpu().numpy().astype(np.float64)
    eye = -np.linalg.solve(Mn[[0, 1, 3]][:, :3], Mn[[0, 1, 3]][:, 3])
    rr, _ = dr.rasterize(glctx, clip(V, M), F, (hh, ww))
    dep = np.linalg.norm(eye - interp(V, rr, F).cpu().numpy(), axis=2)
    dep[~(rr[0, ..., 3] > 0).cpu().numpy()] = 9
    d5 = dep.astype(np.float32)
    edge = cv2.dilate(d5, np.ones((5, 5))) - cv2.erode(d5, np.ones((5, 5))) > .07
    q = np.c_[P3, np.ones(len(P3))] @ Mn.T
    u, v = (q[:, 0] / q[:, 3] + 1) / 2 * ww - .5, (q[:, 1] / q[:, 3] + 1) / 2 * hh - .5
    ui, vi = u.round().astype(int).clip(0, ww - 1), v.round().astype(int).clip(0, hh - 1)
    d = eye - P3
    dl = np.linalg.norm(d, axis=1)
    cs = (d / dl[:, None] * N3).sum(1)
    g = np.nonzero((u > 1) & (v > 1) & (u < ww - 2) & (v < hh - 2) & (dl < dep[vi, ui] + .012) & (cs > .12) & (dt[vi, ui] >= 1))[0]
    rows = int(np.ceil(len(g) / 1024))                        # cv2.remap wants an image, not a list
    grid = lambda a: np.resize(a[g], (rows, 1024)).astype(np.float32)
    col = cv2.remap(im, grid(u), grid(v), cv2.INTER_CUBIC, borderMode=1).reshape(-1, 3)[:len(g)]
    off = np.abs(col - (bg[vi[g], ui[g]] if bg.ndim == 3 else bg)).max(1)     # close to the background colour: probably background
    w = np.where(thin[g], np.clip((off - .10) / .12, 0, 1) ** 2 + 1e-4, np.clip((off - .02) / .05, .05, 1))
    w = w * np.clip(dt[vi, ui][g] / 3., 0, 1) ** 2 * np.where(edge[vi, ui][g], .03, 1.) * gain
    front = (1 - face[g]) + face[g] * (np.exp(-(dg / tc.get("face_view_deg", 14.)) ** 2) + .0005)
    for j, pw in enumerate((6, 40)):
        wj = cs[g] ** pw * w * front + 1e-9 * w
        A[j][g] += wj[:, None] * col
        S[j][g] += wj


for k in range(len(ids)):
    add_view(tone(crop(frame(k))).astype(np.float32), cv2.distanceTransform((crop(mask(k)) > 0).astype(np.uint8), cv2.DIST_L2, 5),
             mvp(th[k]), BG, deg[k])
for x in tc.get("extra", []):                                 # closer renders with their own exact cameras (other elevations,
    from ttlib import ROOT_OF                                 # look-at height and lens): they outweigh the turntable where they see
    fx = x["size"] / 2 / np.tan(np.radians(x["fov_deg"]) / 2)
    oy, n_ = (x["look_y"] - x["base_look_y"]) * 5 / x["dist"], 0
    for ring in x["rings"]:
        for az in np.arange(0, 360, ring["step_deg"]):
            p = ROOT_OF(D) / x["dir"] / x["pattern"].format(ring=ring["name"], az=az)
            im = cv2.imread(str(p))
            mk = cv2.imread(str(p.with_name("mask_" + p.name)), 0)
            if im is None or mk is None:
                raise SystemExit(f"missing extra view or its mask: {p}")
            t, e_ = -np.radians(az + cfg["camera"]["front_deg"]), np.radians(ring["elev_deg"])
            c_, s_, ce, se = np.cos(t), np.sin(t), np.cos(e_), np.sin(e_)
            Mx = np.eye(4)
            Mx[:3, :3] = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]]) @ np.array([[c_, 0, s_], [0, 1, 0], [-s_, 0, c_]])
            Mx[:3, 3] = Mx[:3, :3] @ [0, -oy, 0]
            Mx[2, 3] -= 5
            K = np.zeros((4, 4))
            K[0, 0], K[1, 1], K[2], K[3] = 2 * fx / x["size"], -2 * fx / x["size"], [0, 0, 2 / 6, 16 / 6], [0, 0, -1, 0]
            add_view(tone(im).astype(np.float32), cv2.distanceTransform((mk > 0).astype(np.uint8), cv2.DIST_L2, 5),
                     torch.tensor(K @ Mx, dtype=torch.float32, device=dev), tone(np.array(BG_RGB[::-1], np.float32)[None, None])[0, 0],
                     (np.degrees(t) + 180) % 360 - 180, x.get("weight", 8.))
            n_ += 1
    print(n_, "extra views", flush=True)
seen = S[0] > 1e-8
c = A / np.maximum(S, 1e-30)[..., None]
_, i = cKDTree(P3[seen]).query(P3[~seen], k=12, workers=-1)   # unseen texels: the colour around them in 3D
for j in (0, 1):
    c[j][~seen] = np.median(c[j][seen][i], axis=1)
T = np.zeros((2, TS, TS, 3), np.float32)
T[:, ys, xs] = c
bl = lambda x: cv2.GaussianBlur(x, (0, 0), 10)
low = bl(T[0] - T[1]) / np.maximum(bl(cov.astype(np.float32)), 1e-3)[..., None]
O = np.clip(T[1] + low * cov[..., None], 0, 1)
_, (a, b) = ndi.distance_transform_edt(~cov, return_indices=True)
O = O[a, b]
img = (O * 255 + .5).astype(np.uint8)
cv2.imwrite(str(D / "tex.png"), img[..., ::-1])
m = trimesh.Trimesh(L["v"][vm], fuv, vertex_normals=L["n"][vm], process=False)
m.visual = tv.TextureVisuals(uv=np.c_[uv[:, 0], 1 - uv[:, 1]], material=tv.material.PBRMaterial(
    name="figure", baseColorTexture=Image.fromarray(img), metallicFactor=0., roughnessFactor=.85))
m.export(D / "color.glb")

# footage above, model below: whole figure and face
tiles, tex = [], tensor(O)[None].contiguous()
for az, close in ((0, 0), (45, 0), (180, 0), (0, 1), (-35, 1), (40, 1)):
    k, res = nearest(az), (H, W)
    im, M = tone(crop(frame(k))), mvp(th[k])
    if close:
        x, y = to_px(M, fc)
        x, y = int(np.clip(x - 65, 0, W - 130)), int(np.clip(y - 70, 0, H - 130))
        M, res = mvp(th[k], x0=x + X0, y0=y + Y0, w=130, h=130), (H, H)
        im = cv2.resize(im[y:y + 130, x:x + 130], (H, H), interpolation=cv2.INTER_CUBIC)
    rr, _ = dr.rasterize(glctx, clip(V, M), F, res)
    o = dr.texture(tex, interp(UV, rr, F)[None].contiguous(), filter_mode="linear")[0].cpu().numpy()
    tiles.append(np.vstack([im, o * (rr[0, ..., 3:] > 0).cpu().numpy()]))
cv2.imwrite(str(D / "texcheck.jpg"), (np.hstack(tiles)[..., ::-1] * 255).clip(0, 255).astype(np.uint8))

# eye pixels of the front frame lifted onto the model: verify_glb.py measures the face texels there
o = render(tensor(L["v"]), tensor(L["f"], torch.int32), mvp(th[nearest(0)]), tensor(L["v"]))[0].cpu().numpy()
lm = {}
for name, (x, y) in cfg["export"]["eyes_px"].items():
    hit = o[int(round(y)) - Y0, int(round(x)) - X0]
    if hit[3] < .5:
        raise SystemExit(f"export.eyes_px.{name} [{x}, {y}] is not on the figure in frame {ids[nearest(0)]}")
    lm[name] = {"src_px": [x, y], "xyz": hit[:3].tolist()}
json.dump(lm, open(D / "landmarks3d.json", "w"), indent=1)
print(f"RESULT {seen.mean():.3f} of the texels seen in the footage")
