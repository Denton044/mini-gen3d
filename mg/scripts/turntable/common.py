"""Camera, frames and rasteriser on the GPU, shared by the steps after the camera solve."""
import cv2
import mtldiffrast.torch as dr
import numpy as np
import torch
import torch.nn.functional as Fn
import trimesh

from ttlib import context, offset

cfg, D = context()
dev = "mps"
C = np.load(D / "calib.npz")
f, e, cx, cy, ro = [float(C[k]) for k in ("f", "e", "cx", "cy", "ro")]
X0, Y0, W, H = cfg["crop"]
_th = C["th"] - np.radians(cfg["camera"]["front_deg"])
_n = int(np.ceil(360 / np.degrees(abs(_th[-1] - _th[0])) * (len(_th) - 1))) + 1      # one turn, so no side counts twice
th, ids = _th[:_n], C["ids"][:_n]
deg = (np.degrees(th) + 180) % 360 - 180
OFF = offset(cfg)
glctx = dr.MtlRasterizeContext()


def nearest(az):
    """Index of the frame that shows the figure turned by az degrees."""
    return int(np.argmin(abs((deg - az + 180) % 360 - 180)))


def frame(k):
    return cv2.imread(str(D / f"fr/{ids[k]:04d}.png"))


def mask(k):
    return cv2.imread(str(D / f"mk/c{ids[k]:04d}.png"), 0)


def crop(a):
    return a[Y0:Y0 + H, X0:X0 + W]


def mvp(t, x0=X0, y0=Y0, w=W, h=H):
    c, s, ce, se = np.cos(t), np.sin(t), np.cos(e), np.sin(e)
    M = np.eye(4)
    M[:3, :3] = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    M[:3, 3] = M[:3, :3] @ OFF                                # figure origin off the turn axis (figure.offset)
    M[2, 3] -= 5                                              # the camera looks down -z
    cr, sr, n, fa = np.cos(ro), np.sin(ro), 2., 8.
    K = np.zeros((4, 4))                                      # row 0 is the top of the image
    K[0] = [2 * f * cr / w, 2 * f * sr / w, -(2 * (cx - x0) / w - 1), 0]
    K[1] = [2 * f * sr / h, -2 * f * cr / h, -(2 * (cy - y0) / h - 1), 0]
    K[2] = [0, 0, n / (fa - n), n * fa / (fa - n)]
    K[3] = [0, 0, -1, 0]
    return torch.tensor(K @ M, dtype=torch.float32, device=dev)


def to_px(M, p):
    """Crop pixel of point p under matrix M."""
    q = M.cpu().numpy() @ np.r_[p, 1]
    return (q[0] / q[3] + 1) / 2 * W, (q[1] / q[3] + 1) / 2 * H


def load_views():
    I = np.array([crop(frame(k))[..., ::-1] / 255. for k in range(len(ids))])
    M = np.array([crop(mask(k)) / 255. for k in range(len(ids))])
    return torch.tensor(I, dtype=torch.float32), torch.tensor(M, dtype=torch.float32)


def clip(V, M):
    return (torch.cat([V, torch.ones_like(V[:, :1])], 1) @ M.T)[None]


def interp(a, r, F):
    return dr.interpolate(a[None].contiguous(), r, F)[0][0].to(dev)


def render(V, F, M, attr=None, res=(H, W)):
    """Antialiased coverage, or attributes plus coverage."""
    p = clip(V, M)
    r, _ = dr.rasterize(glctx, p, F, res)
    o, _ = dr.interpolate((torch.ones_like(V[:, :1]) if attr is None else attr)[None], r, F)
    hit = (r[..., 3:] > 0).float().to(dev)
    o = o.to(dev) * hit
    if attr is not None:
        o = torch.cat([o, hit], -1)
    return dr.antialias(o.contiguous(), r, p, F)[0], r


def blur(x, s):
    return Fn.avg_pool2d(x[None, None], s, 1, s // 2)[0, 0] if s > 1 else x


def silhouette_loss(o, g, sizes):
    return sum(((blur(o, s) - blur(g, s)) ** 2).mean() for s in sizes)


def iou(V, F, P, M, rows=None, step=8):
    r = []
    with torch.no_grad():
        for k in range(0, len(P), step):
            a, g = render(V, F, P[k])[0][..., 0].cpu() > .5, M[k] > .5
            if rows:
                a, g = a[:rows[k]], g[:rows[k]]
            r.append(((a & g).sum() / (a | g).sum()).item())
    return round(float(np.mean(r)), 4), round(float(np.min(r)), 4)


def tensor(a, t=torch.float32):
    return torch.tensor(np.asarray(a), dtype=t, device=dev)
