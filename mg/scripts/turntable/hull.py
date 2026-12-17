"""Visual hull on a fine grid -> hullvol.npy (signed pixels to the nearest silhouette edge, positive outside) and hull.ply.

The fifth worst frame decides each voxel, so a few bad masks cannot cut a hole. Rows below hull.unknown_below and
pixels beside the frame count as unknown, not as empty."""
from scipy import ndimage as ndi
from skimage import measure

from common import *
from ttlib import project

hc = cfg["hull"]
h, side = hc["h"], cfg["frames"].get("side", 8) + 1
S = []
for k in range(len(ids)):
    m = mask(k) > 0
    m[hc.get("unknown_below", len(m)):] = True
    m[:, :side] = True
    S.append((ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)).astype(np.float32))
hp, wp = S[0].shape
ax, ay, az = [np.arange(a, b, h) for a, b in zip(*hc["box"])]
vol = np.zeros((len(ax), len(ay), len(az)), np.float32)
YZ = np.stack(np.meshgrid(ay, az, indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
for a in range(0, len(ax), 8):
    G = np.concatenate([np.c_[np.full(len(YZ), x, np.float32), YZ] for x in ax[a:a + 8]])
    top = np.full((5, len(G)), -99., np.float32)
    for k in range(len(S)):
        u, v = project(G, th[k], C)
        d = ndi.map_coordinates(S[k], [v.clip(0, hp - 1), u.clip(0, wp - 1)], order=1)
        d = np.where((u < 0) | (u > wp - 1), np.maximum(d, 0.), d)
        for j in range(5):
            sw = d > top[j]
            t = top[j][sw].copy()
            top[j][sw] = d[sw]
            d[sw] = t
    vol[a:a + 8] = top[4].reshape(-1, len(ay), len(az))
np.save(D / "hullvol.npy", vol)
lab, n = ndi.label(vol < .3)
occ = lab == 1 + np.argmax(ndi.sum(vol < .3, lab, range(1, n + 1)))
v2 = ndi.gaussian_filter(np.clip(np.where(ndi.binary_dilation(occ, iterations=2), vol, 5.), -4, 4), .6)
V, F, _, _ = measure.marching_cubes(-v2, -.2)
m = trimesh.Trimesh(V * h + [ax[0], ay[0], az[0]], F)
m.export(D / "hull.ply")
_, M = load_views()
r = iou(tensor(m.vertices), tensor(m.faces, torch.int32), [mvp(t) for t in th], M)
print(f"RESULT hull IoU mean {r[0]} min {r[1]}, bounds {m.bounds.round(3).tolist()}")
