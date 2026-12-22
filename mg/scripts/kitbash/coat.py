"""Repaint a material of the base (a horse's coat, its mane) to a new colour, keeping its light and dark variation.

Used by join.py for `recolour` entries with "mode": "paint" (entries without a mode keep the old hue shift).

    {"what": "coat", "mode": "paint",
     "seed":  [{"hue": [11, 17], "sat": [150, 255], "value": [105, 255], "region": {...}}, ...],
     "keep":  [{"hue": [10, 18], "sat": [120, 255], "value": [55, 255]}],
     "region": {...}, "except": {...},
     "smooth": {"cell": 0.008, "sigma": 1.5, "at": 0.35, "width": 0.15},
     "colour": [196, 175, 160], "contrast": 1.0,
     "zones": [{"what": "grey muzzle", "region": {...}, "colour": [140, 125, 120]}]}

A sample is repainted by the product of four weights:
- seed field: the share of samples in its neighbourhood that pass a `seed` rule (a rule may carry its own `region`,
  e.g. looser values on the shadowed legs), on a voxel grid of `cell` blurred by `sigma` cells, through a soft step at
  `at` (+- `width`). Islands of material-coloured samples on the tack (a lit patch of a saddle bag) have a low share
  and stay; a dark dapple inside the coat has a high one and goes.
- keep: the sample's own colour passes a `keep` rule (soft at the edges), so tack inside the coat (a strap, the
  reins) is never painted however coat-like its surroundings are.
- region / except (base coordinates): where the entry may act at all.
- not already taken by an earlier paint entry (entries run in order: the mane before the coat).
The new colour is `colour` times (sample luminance / median luminance of the seeds) ** `contrast`; `zones` blend
another target colour in by their region weight (the drawing's grey muzzle); a zone with `relevel` {cell, sigma}
divides by the local mean luminance of the painted samples instead, which keeps the small-scale grain but evens out
large-scale darkening that belongs to the old colour scheme (a chestnut's dark lower legs). Selection uses the original colours."""
import numpy as np
from scipy import ndimage as ndi


def _soft_range(v, lo, hi, w):
    """1 inside [lo, hi], falling to 0 over w outside it."""
    return np.clip(np.minimum(v - lo, hi - v) / w + 1, 0, 1)


def _rule(r, hsv, pts, region, soft):
    h0, h1 = r.get("hue", [0, 180])
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    if soft:
        if h0 <= h1:
            wh = _soft_range(H, h0, h1, 1.5)
        else:
            wh = np.maximum(_soft_range(H, h0, 180, 1.5), _soft_range(H, 0, h1, 1.5))
        w = wh * _soft_range(S, *r.get("sat", [0, 255]), 12) * _soft_range(V, *r.get("value", [0, 255]), 12)
    else:
        hue = (H >= h0) & (H <= h1) if h0 <= h1 else (H >= h0) | (H <= h1)
        w = (hue & (S >= r.get("sat", [0, 255])[0]) & (S <= r.get("sat", [0, 255])[1])
             & (V >= r.get("value", [0, 255])[0]) & (V <= r.get("value", [0, 255])[1])).astype(np.float32)
    if "region" in r:
        w = w * region(r["region"], pts[:, 0], pts[:, 1], pts[:, 2])
    return w


def _field(pts, seed, cell, sigma, of=None):
    """Share of seed samples per voxel, blurred, read back at each sample (trilinear). With `of`: the seed-weighted
    mean of `of` instead."""
    lo = pts.min(0) - 2 * cell
    ijk = np.floor((pts - lo) / cell).astype(int)
    shape = ijk.max(0) + 2
    flat = np.ravel_multi_index(ijk.T, shape)
    n = np.bincount(flat, minlength=np.prod(shape)).reshape(shape).astype(np.float32)
    if of is not None:
        n = np.bincount(flat, weights=seed, minlength=np.prod(shape)).reshape(shape).astype(np.float32)
    s = np.bincount(flat, weights=seed if of is None else seed * of, minlength=np.prod(shape)).reshape(shape).astype(np.float32)
    n, s = ndi.gaussian_filter(n, sigma), ndi.gaussian_filter(s, sigma)
    F = s / np.maximum(n, 1e-6)
    t = np.clip((pts - lo) / cell - .5, 0, np.array(shape) - 1.001)
    i = np.floor(t).astype(int)
    f = t - i
    out = 0.
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * F[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
    return out


def paint(entries, pts, rgb, hsv, region, log=print):
    """entries: the paint entries in order. Returns (new rgb uint8, [weight per entry]). hsv: OpenCV HSV of the original."""
    out = rgb.astype(np.float32)
    taken = np.zeros(len(pts), np.float32)
    lum = rgb.astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32) + 1
    weights = []
    for e in entries:
        seed = np.max([_rule(r, hsv, pts, region, False) for r in e["seed"]], axis=0)
        sm = e.get("smooth", {})
        F = _field(pts, seed, sm.get("cell", .008), sm.get("sigma", 1.5))
        at, wd = sm.get("at", .35), sm.get("width", .15)
        w = np.clip((F - at) / (2 * wd) + .5, 0, 1)
        w = w * w * (3 - 2 * w)
        if "keep" in e:
            w = w * np.max([_rule(r, hsv, pts, region, True) for r in e["keep"]], axis=0)
        if "region" in e:
            w = w * region(e["region"], pts[:, 0], pts[:, 1], pts[:, 2])
        if "except" in e:
            w = w * (1 - region(e["except"], pts[:, 0], pts[:, 1], pts[:, 2]))
        w = w * (1 - taken)
        core = (seed > .5) & (w > .5)
        ref = np.median(lum[core]) if core.sum() > 100 else np.median(lum[w > .5])
        ratio = (lum / ref) ** e.get("contrast", 1.)
        tgt = np.array(e["colour"], np.float32)[None] * np.ones((len(pts), 1), np.float32)
        for z in e.get("zones", []):
            wz = region(z["region"], pts[:, 0], pts[:, 1], pts[:, 2])
            if "colour" in z:
                tgt = tgt * (1 - wz[:, None]) + np.array(z["colour"], np.float32)[None] * wz[:, None]
            if "relevel" in z:                                 # the zone's own large-scale level -> 1 (dark points evened out)
                rl = z["relevel"]
                local = _field(pts, (w > .5).astype(np.float32), rl.get("cell", .03), rl.get("sigma", 2.), of=lum)
                rz = (lum / np.maximum(local, 1)) ** e.get("contrast", 1.)
                ratio = ratio * (1 - wz) + rz * wz
        new = np.clip(tgt * ratio[:, None], 0, 255)
        out = out * (1 - w[:, None]) + new * w[:, None]
        taken = np.maximum(taken, w)
        weights.append(w)
        log(f"recoloured (paint) {e.get('what', '')}: {(w > .5).mean():.3f} of the base samples (soft edge {((w > .05) & (w <= .5)).mean():.3f}), "
            f"seed median luminance {ref - 1:.0f} -> {np.array(e['colour']) @ [.2126, .7152, .0722]:.0f}")
    return (out + .5).astype(np.uint8), weights
