"""Fit the generated sculpts to the frames by rendering: shape/shape.glb -> body.ply, then bust/shape.glb -> bustfit.ply.

First a similarity with a scale per axis, then a stiff bend: a cubic B-spline lattice (no creases at cell borders)
whose strain is measured on mesh edges and on random short probes through the volume. Only length change counts, so
parts may turn. A free warp matches the outline a little better and crushes faces and books: do not loosen it."""
import sys
import time

from common import *

fc, rng = cfg["fit"], None
I, M = load_views()
P = [mvp(t) for t in th]
N = len(P)


def parts(path, min_faces):
    m = trimesh.load(path, force="mesh")
    m.merge_vertices()
    return trimesh.util.concatenate([c for c in m.split(only_watertight=False) if len(c.faces) > min_faces])


def similarity(V, ctr, F, cat, rows, its, lr, slow, sizes):
    q = torch.zeros(7, device=dev, requires_grad=True)

    def move():
        c, s = torch.cos(q[0]), torch.sin(q[0])
        X = (V - ctr) * torch.exp(q[4:7])
        return torch.stack([c * X[:, 0] + s * X[:, 2], X[:, 1], -s * X[:, 0] + c * X[:, 2]], 1) + ctr + q[1:4]
    opt = torch.optim.Adam([q], lr=lr)
    for it in range(its):
        L = 0
        for k in rng.choice(N, 3, replace=False):
            L = L + silhouette_loss(render(cat(move()), F, P[k])[0][:rows[k], :, 0], M[k][:rows[k]].to(dev), sizes)
        opt.zero_grad()
        L.backward()
        opt.step()
        if it == int(its * .7):
            opt.param_groups[0]["lr"] = lr / 4
    return move().detach()


def stiff(V1, edges, F, cat, others, rows, levels):
    """others: colours of the fixed vertices that cat() appends."""
    lo = V1.min(0).values - .08
    ext = V1.max(0).values + .08 - lo

    def lattice(X, n):
        h = float(ext.max()) / n
        r = (ext / h).ceil().long() + 3
        g = ((X - lo) / h).clamp(min=0)
        i = torch.minimum(g.floor().long(), r - 4)
        t = g - i.float()
        B = torch.stack([(1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t ** 2 + 4) / 6, (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6, t ** 3 / 6], 0)
        ix, ww = [], []
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    ix.append(((i[:, 0] + a) * r[1] + i[:, 1] + b) * r[2] + i[:, 2] + c)
                    ww.append(B[a, :, 0] * B[b, :, 1] * B[c, :, 2])
        return [int(x) for x in r], torch.stack(ix, 1), torch.stack(ww, 1)[..., None]
    lev = [lattice(V1, n) for n in levels]
    G = [torch.zeros(int(np.prod(r)), 3, device=dev, requires_grad=True) for r, _, _ in lev]
    field = lambda L, act: sum((g[i] * w).sum(1) for j, ((_, i, w), g) in enumerate(zip(L, G)) if j < act)
    n = 24000
    A = V1[torch.randperm(len(V1), device="cpu")[:n].to(dev)] + .01 * torch.randn(n, 3, device=dev)
    dl = torch.randn(n, 3, device=dev)
    dl = dl / dl.norm(dim=1, keepdim=True) * (.015 + .05 * torch.rand(n, 1, device=dev))
    la, lb, L0 = [lattice(A, k) for k in levels], [lattice(A + dl, k) for k in levels], dl.norm(dim=1)
    elen = lambda V: (V[edges[:, 0]] - V[edges[:, 1]]).norm(dim=1)
    e1 = elen(V1)
    e0 = e1.clamp(min=2e-3)
    col = torch.full_like(V1, .3).requires_grad_()
    opt = torch.optim.Adam([{"params": [g], "lr": l} for g, l in zip(G, (3e-3, 2e-3, 1e-3))] + [{"params": [col], "lr": .02}])
    its = fc["iters"]
    for it in range(its):
        s = it / its
        act = 1 + min(2, int(s * 5))                          # coarse lattice first
        V, L = V1 + field(lev, act), 0
        for k in rng.choice(N, 3, replace=False):
            g, im, late, r = M[k][:rows[k]].to(dev), I[k][:rows[k]].to(dev), s > .35, rows[k]
            o = render(cat(V if late else V.detach()), F, P[k], torch.cat([col, others]))[0][:r]
            a = o[..., 3] if late else render(cat(V), F, P[k])[0][:r, :, 0]
            L = L + 3 * silhouette_loss(a, g, (1, 9, 31)) + ((o[..., :3] - im).abs() * (g * (a.detach() > .9))[..., None]).mean()
        es = (elen(V) - e1) / e0
        ps = (dl + field(lb, act) - field(la, act)).norm(dim=1) / L0 - 1
        L = L + fc["reg"] * (1 + 9 * max(0, 1 - s * 2)) * ((es ** 2).mean() + 2 * (ps ** 2).mean())
        opt.zero_grad()
        L.backward()
        opt.step()
        if it == int(its * .8):
            for pg in opt.param_groups:
                pg["lr"] *= .3
    return V.detach(), col.detach().clamp(0, 1), ps.abs().quantile(.99).item()


def save(V, faces, col, name):
    trimesh.Trimesh(V.cpu().numpy(), faces, vertex_colors=(col.cpu().numpy() * 255).astype(np.uint8), process=False).export(D / name)


def fit_body():
    m = parts(D / "shape/shape.glb", 1500)
    V = np.array(m.vertices)
    k = nearest(0)                                            # start from the figure's box in the front frame
    ys, xs = np.nonzero(mask(k)[:cfg["hull"].get("unknown_below")] > 0)
    V = (V - (V.max(0) + V.min(0)) / 2) * ((xs.max() - xs.min()) * 5 / f / np.ptp(V[:, 0]))
    V[:, 0] += ((xs.max() + xs.min()) / 2 - cx) * 5 / f
    V[:, 1] += (cy - ys.min()) * 5 / f - V[:, 1].max()
    V[:, 2] -= np.median(V[:, 2])
    F, rows, same = tensor(m.faces, torch.int32), [H] * N, lambda V: V
    ctr = tensor([V[:, 0].mean(), V[:, 1].mean(), 0.])
    V1 = similarity(tensor(V), ctr, F, same, rows, 300, .006, .7, (1, 31, 61))
    print("body: similarity IoU", iou(V1, F, P, M), flush=True)
    V2, col, p99 = stiff(V1, tensor(m.edges_unique, torch.int64), F, same, torch.zeros(0, 3, device=dev), rows, (5, 10, 20))
    save(V2, m.faces, col, "body.ply")
    return f"body IoU {iou(V2, F, P, M)} strain p99 {p99:.3f}"


def fit_bust():
    """The close-up sculpt replaces everything above bust_from_y; the rest of the body stays in the picture."""
    yc = fc["bust_from_y"]
    body, b = trimesh.load(D / "body.ply", process=False), parts(D / "bust/shape.glb", 3000)
    BV, BF, pv = np.array(body.vertices), np.array(body.faces), np.array(b.vertices)
    up = BV[:, 1] > yc
    hx = cfg["bust"].get("view_half_x")
    if hx is not None:                                        # the narrowed close-up has no wide props: keep the body's
        cx_, cz_ = cfg["bust"].get("view_centre", (0, 0))    # a head off the turn axis (a hunched figure)
        up &= (np.abs(BV[:, 0] - cx_) < hx) & (np.abs(BV[:, 2] - cz_) < hx)
    top = BV[up]
    pv = (pv - (pv.max(0) + pv.min(0)) / 2) * np.ptp(top[:, 1]) / np.ptp(pv[:, 1]) + (top.max(0) + top.min(0)) / 2
    V, RV = tensor(pv), tensor(BV)
    F = torch.cat([tensor(b.faces, torch.int32), tensor(BF[~up[BF].any(1)], torch.int32) + len(V)])
    cat, rows = lambda V: torch.cat([V, RV]), [int(to_px(m, [0, yc - .06, 0])[1]) for m in P]
    V1 = similarity(V, V.mean(0), F, cat, rows, 500, .004, .7, (1, 15, 41))
    print("bust: similarity IoU", iou(cat(V1), F, P, M, rows), flush=True)
    others = tensor(np.array(body.visual.vertex_colors)[:, :3] / 255.)
    V2, col, p99 = stiff(V1, tensor(b.edges_unique, torch.int64), F, cat, others, rows, (3, 6, 12))
    save(V2, b.faces, col, "bustfit.ply")
    return f"bust IoU {iou(cat(V2), F, P, M, rows)} strain p99 {p99:.3f}"


def fit_scan():
    """A photogrammetry scan already placed in the figure frame (data/<fit.scan>) replaces everything above
    bust_from_y: its solver guessed the lens, so it is a little out of proportion; the same similarity and stiff
    bend pull it onto the exact views -> scanfit.ply."""
    yc = fc["bust_from_y"]
    body, b = trimesh.load(D / "body.ply", process=False), trimesh.load(D / fc["scan"], process=False)
    b.update_faces((b.vertices[b.faces][:, :, 1] > yc - .05).all(1))
    b.remove_unreferenced_vertices()
    BV, BF = np.array(body.vertices), np.array(body.faces)
    up = BV[:, 1] > yc
    V, RV = tensor(b.vertices), tensor(BV)
    F = torch.cat([tensor(b.faces, torch.int32), tensor(BF[~up[BF].any(1)], torch.int32) + len(V)])
    cat, rows = lambda V: torch.cat([V, RV]), [int(to_px(m, [0, yc - .06, 0])[1]) for m in P]
    print("scan: placed IoU", iou(cat(V), F, P, M, rows), flush=True)
    V1 = similarity(V, V.mean(0), F, cat, rows, 500, .002, .7, (1, 15, 41))
    print("scan: similarity IoU", iou(cat(V1), F, P, M, rows), flush=True)
    others = tensor(np.array(body.visual.vertex_colors)[:, :3] / 255.)
    V2, col, p99 = stiff(V1, tensor(b.edges_unique, torch.int64), F, cat, others, rows, (3, 6, 12))
    save(V2, b.faces, col, "scanfit.ply")
    return f"scan IoU {iou(cat(V2), F, P, M, rows)} strain p99 {p99:.3f}"


t0, out = time.time(), []
for part, fn in (("body", fit_body), ("bust", fit_bust), ("scan", fit_scan)):
    if part == sys.argv[1]:
        rng = np.random.default_rng(0)
        torch.manual_seed(0)
        out.append(fn())
print("RESULT", "; ".join(out), f"in {time.time() - t0:.0f} s")
