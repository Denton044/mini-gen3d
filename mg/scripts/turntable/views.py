"""Cut-out front, left, back and right frames for the shape model: v4/ whole figure, bust4/ above bust.view_cut_y."""
from common import *


def sheet(out, cut_y, half_x=None, centre=(0, 0), feather=0):
    (D / out).mkdir(exist_ok=True)
    figs, tiles = [], []
    for name, az in (("front", 0), ("left", 270), ("back", 180), ("right", 90)):
        k = nearest(az)
        im, m = frame(k), mask(k)
        fade = np.ones(m.shape, np.float32)
        if cut_y is not None:
            c3 = [centre[0], cut_y, centre[1]]                    # the box centre: the turn axis unless the head is off it
            m[int(to_px(mvp(th[k]), c3)[1]) + Y0:] = 0
            if half_x is not None:                            # wide props (two axes) would keep the head small
                u, r = to_px(mvp(th[k]), c3)[0] + X0, f * half_x / 5    # centre column, half width in px
                m[:, :max(int(u - r), 0)] = 0
                m[:, int(u + r):] = 0
                if feather:                                   # a hard cut through a prop reads as a flat wall: fade it out
                    c = np.arange(m.shape[1], dtype=np.float32)
                    fade *= np.clip(np.minimum(c - (u - r), (u + r) - c) / feather, 0, 1)[None, :]
            n, l, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
            m = np.where(l == 1 + np.argmax(st[1:, 4]), 255, 0).astype(np.uint8)
        ys, xs = np.nonzero(m)
        figs.append((name, im, m, xs.min(), xs.max(), ys.min(), ys.max(), fade))
    k = 1024 / (max(max(q[4] - q[3], q[6] - q[5]) for q in figs) / .9)      # one scale for all four views
    for name, im, m, x0, x1, y0, y1, fade in figs:
        A = np.float32([[k, 0, 512 - k * (x0 + x1) / 2], [0, k, 512 - k * (y0 + y1) / 2]])
        g = (np.clip(im / 255. * 1.25, 0, 1) ** .8 * 255).astype(np.uint8)    # the model expects evenly lit renders
        g = cv2.warpAffine(g, A, (1024, 1024), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        if cut_y is None:
            a = cv2.warpAffine(cv2.GaussianBlur(m, (3, 3), 0), A, (1024, 1024), flags=cv2.INTER_CUBIC)
        else:
            a = cv2.warpAffine(cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), .8), A, (1024, 1024), flags=cv2.INTER_CUBIC)
            a = np.clip((a - .6) / .25, 0, 1)
            a = (a * cv2.warpAffine(fade, A, (1024, 1024), flags=cv2.INTER_LINEAR, borderValue=1.0) * 255).astype(np.uint8)
        cv2.imwrite(str(D / out / f"{name}.png"), np.dstack([g, a]))
        a = a[..., None] / 255.
        tiles.append(cv2.resize((g * a + 255 * (1 - a)).astype(np.uint8), (512, 512)))
    cv2.imwrite(str(D / out / "sheet.jpg"), np.hstack(tiles))


sheet("v4", None)
if "bust" in cfg:
    sheet("bust4", cfg["bust"]["view_cut_y"], cfg["bust"].get("view_half_x"), cfg["bust"].get("view_centre", (0, 0)),
          cfg["bust"].get("view_feather_px", 0))
print("RESULT look at v4/sheet.jpg" + (" and bust4/sheet.jpg" if "bust" in cfg else ""))
