"""The pipeline stages. Each reads the latest run of the stages before it and the character config, and writes one
run folder (see core.Run). Order: shape, paint, fit, project, head, cleanup, export; judge renders any model.

Inference (shape, paint, head paint) runs only when the config gives no `cache`, one heavy process at a time.
"""
import json
import shutil
from pathlib import Path

import numpy as np

from . import derive as D
from .core import MgError, Run, blender, hunyuan_python, outputs, py, script

ORDER = ["shape", "paint", "fit", "project", "head", "cleanup", "export"]


def _csv(v):
    return ",".join(str(x) for x in v)


def _derived(char):
    return D.load(char.latest("fit") / "derived.json")


# ---------------------------------------------------------------- shape / paint
def shape(char, force=False, label=None):
    sc = char.stage_cfg("shape")
    if sc.get("cache"):
        src = char.file(sc["cache"])
        r = Run(char, "shape", sc, [src], [], force, label)
        if not r.reused:
            shutil.copy(src, r.dir / "shape.glb")
            r.finish({"shape": r.dir / "shape.glb"}, notes=f"cache {sc['cache']}")
        return r
    f, b = char.ref("shape_front", "front"), char.ref("shape_back", "back")
    # Side views (Hunyuan's convention: left = the figure's own left side, nose to image left). Shape input only:
    # nothing else reads them. Absent ones add no input, so existing run keys are unchanged.
    sides = {"left": char.ref("shape_left"), "right": char.ref("shape_right")}
    # With a side view (3-4 views) attention memory reaches 26-35 GB on a 36 GB Mac, so run through
    # turntable/hy_chunk.py (query-chunked attention, same maths), as mg turntable does. 1-2 view runs fit without it
    # and keep their command and run key unchanged, so they stay reproducible.
    chunk = any(sides.values()) and sc.get("preset") != "single"
    scripts = ["hunyuan/hy_run.py"] + (["turntable/hy_chunk.py"] if chunk else [])
    r = Run(char, "shape", sc, [x for x in (f, b, *sides.values()) if x], scripts, force, label)
    if not r.reused:
        cmd = [hunyuan_python(), *([script("turntable/hy_chunk.py")] if chunk else []), script("hunyuan/hy_run.py"),
               r.dir, "--front", f, "--skip-paint",
               "--seed", sc.get("seed", 42), "--raster", sc.get("raster", "mtl")]
        if sc.get("preset"):
            cmd += ["--shape-preset", sc["preset"]]
        if sc.get("preset") != "single":
            for v, p in (("back", b), *sides.items()):
                if p:
                    cmd += [f"--{v}", p]
        r.sh(cmd, heavy=True)
        r.finish({"shape": r.dir / "shape.glb"})
    return r


def paint(char, force=False, label=None):
    sc = char.stage_cfg("paint")
    shp = outputs(char.latest("shape"))["shape"]
    if sc.get("cache"):
        src = char.file(sc["cache"])
        r = Run(char, "paint", sc, [src], ["texture/extract_texture.py"], force, label)
        if not r.reused:
            shutil.copy(src, r.dir / "paint.glb")
            r.sh([py(), script("texture/extract_texture.py"), r.dir / "paint.glb", r.dir / "basecolor.png"])
            r.finish({"paint": r.dir / "paint.glb", "basecolor": r.dir / "basecolor.png"}, notes=f"cache {sc['cache']}")
        return r
    f = char.ref("shape_front", "front")
    r = Run(char, "paint", sc, [shp, f], ["hunyuan/hy_run.py", "texture/extract_texture.py"], force, label)
    if not r.reused:
        shutil.copy(shp, r.dir / "shape.glb")
        r.sh([hunyuan_python(), script("hunyuan/hy_run.py"), r.dir, "--front", f, "--paint-only", "--dump",
              "--texture-size", sc.get("texture_size", 1024), "--raster", sc.get("raster", "mtl")], heavy=True)
        r.sh([py(), script("texture/extract_texture.py"), r.dir / "paint.glb", r.dir / "basecolor.png"])
        r.finish({"paint": r.dir / "paint.glb", "basecolor": r.dir / "basecolor.png"})
    return r


# ---------------------------------------------------------------- fit + derive
def fit(char, force=False, label=None):
    import trimesh
    pnt = outputs(char.latest("paint"))["paint"]
    front = char.ref("front")
    lm = char.ann("front_landmarks")
    if not lm:
        raise MgError(f"{char.name}: annotations.front_landmarks missing: run mg annotate and place them")
    if lm.get("verified") is False:
        raise MgError(f"{char.name}: front_landmarks not verified: check overlay-front.png, then set verified")
    from PIL import Image
    if Image.open(front).mode not in ("RGBA", "LA"):
        raise MgError(f"{char.name}: {front.name} has no alpha; the camera fit needs the figure's silhouette: "
                      f"run mg cutout {char.name} <image>")
    pre = D.values(D.derive(char))
    back, bk = char.ref("back"), char.ann("back", {})
    cfg = {"landmarks": lm["points"], "held_out": lm.get("held_out", []), "pre": pre, "back": bk}
    r = Run(char, "fit", cfg, [pnt, front] + ([back] if back else []),
            ["geometry/fit_camera.py", "geometry/register_face.py"], force, label)
    if r.reused:
        return r
    lmf = r.dir / "landmarks.json"
    json.dump({"source": str(front), "points": D.visible(lm["points"]), "held_out": lm.get("held_out", [])},
              open(lmf, "w"), indent=1)
    ff = r.dir / "fit-front"
    r.sh([py(), script("geometry/fit_camera.py"), pnt, front, lmf, ff, "--box", _csv(pre["fit_box_px"])])
    r.sh([py(), script("geometry/register_face.py"), pnt, front, ff, lmf,
          "--crop", _csv(pre["face_crop_px"]), "--ellipse", _csv(pre["face_ecc_ellipse_px"])])
    outs = {"fit_front": ff / "camera.json", "landmarks3d": ff / "landmarks3d.json", "overlay": ff / "overlay.png"}
    if back and bk.get("box_px"):
        empty = r.dir / "landmarks-back.json"
        json.dump({"points": {}}, open(empty, "w"))
        fb = r.dir / "fit-back"
        r.sh([py(), script("geometry/fit_camera.py"), pnt, back, empty, fb, "--back", "--box", _csv(bk["box_px"])])
        outs["fit_back"] = fb / "camera.json"
    m = trimesh.load(pnt, force="mesh")
    der = D.derive(char, json.load(open(ff / "landmarks3d.json")), m.bounds.tolist())
    json.dump(der, open(r.dir / "derived.json", "w"), indent=1)
    outs["derived"] = r.dir / "derived.json"
    cam = json.load(open(ff / "camera.json"))
    r.finish(outs, notes={"front_iou": cam.get("silhouette_iou"), "residuals_px": cam.get("landmark_residuals_px")})
    return r


# ---------------------------------------------------------------- project
def project(char, force=False, label=None):
    sc = char.stage_cfg("project")
    po = outputs(char.latest("paint"))
    fd = char.latest("fit")
    ol = char.ann("outlines")
    if not sc.get("enabled", True) or not ol:
        r = Run(char, "project", {"enabled": False}, [po["basecolor"]], [], force, label)
        if not r.reused:
            shutil.copy(po["basecolor"], r.dir / "basecolor.png")
            r.finish({"basecolor": r.dir / "basecolor.png"}, notes="projection off: paint texture passed through")
        return r
    if ol.get("verified") is False:
        raise MgError(f"{char.name}: outlines not verified: check overlay-front.png, then set verified")
    front, back, bk = char.ref("front"), char.ref("back"), char.ann("back", {})
    cfg = {"sc": sc, "outlines": ol, "back": bk}
    scripts = ["texture/make_masks.py", "texture/project_face.py"]
    r = Run(char, "project", cfg, [po["paint"], front, fd / "run.json"] + ([back] if back else []), scripts, force, label)
    if r.reused:
        return r
    olf = r.dir / "outlines.json"
    json.dump({k: v for k, v in ol.items() if k != "verified"}, open(olf, "w"), indent=1)
    masks = r.dir / "masks"
    r.sh([py(), script("texture/make_masks.py"), front, olf, masks])
    pnt, ff = po["paint"], fd / "fit-front"
    tex = None
    if back and bk.get("ellipse_px") and (fd / "fit-back").exists():
        b = sc.get("back", {})
        cmd = [py(), script("texture/project_face.py"), pnt, back, fd / "fit-back", r.dir / "p1-back", "--back",
               "--warp", "none", "--ellipse", _csv(bk["ellipse_px"]), "--feather", b.get("feather", 12),
               "--nv", _csv(b.get("nv", [0.0, 0.25]))]
        r.sh(cmd)
        tex = r.dir / "p1-back" / "basecolor.png"
    if ol.get("side") and (masks / "side-mask.png").exists():
        s = sc.get("side", {})
        cmd = [py(), script("texture/project_face.py"), pnt, front, ff, r.dir / "p2-side", "--warp", "none",
               "--mask", masks / "side-mask.png", "--nv", _csv(s.get("nv", [0.0, 0.15]))]
        if s.get("nv_top"):
            cmd += ["--nv-top", _csv(s["nv_top"])]
        if tex:
            cmd += ["--tex", tex]
        r.sh(cmd)
        tex = r.dir / "p2-side" / "basecolor.png"
    f = sc.get("face", {})
    src = masks / "src-even.png" if (masks / "src-even.png").exists() else front
    cmd = [py(), script("texture/project_face.py"), pnt, src, ff, r.dir / "p3-face", "--warp", f.get("warp", "euclidean"),
           "--mask", masks / "face-mask.png"]
    if tex:
        cmd += ["--tex", tex]
    if f.get("stretch"):
        cmd += ["--stretch", _csv(f["stretch"])]
    r.sh(cmd)
    r.finish({"basecolor": r.dir / "p3-face" / "basecolor.png", "face_weight": r.dir / "p3-face" / "weight.png",
              "masks_overlay": masks / "masks-overlay.png"})
    return r


# ---------------------------------------------------------------- head close-up
def _head_cut(char, r, pnt, ff):
    rect = char.ann("head_rect_px")
    if not rect:
        raise MgError(f"{char.name}: annotations.head_rect_px missing")
    cut = r.dir / "cut"
    r.sh([py(), script("geometry/head_cut.py"), pnt, char.ref("front"), ff, cut, "--rect", _csv(rect)])
    return cut


def head(char, force=False, label=None):
    sc = char.stage_cfg("head")
    po = outputs(char.latest("paint"))
    base = outputs(char.latest("project"))["basecolor"]
    fd = char.latest("fit")
    cfg = {"sc": sc, "rect": char.ann("head_rect_px")}
    ins = [po["paint"], base, fd / "run.json", char.ref("front")] + ([char.file(sc["cache"])] if sc.get("cache") else [])
    vins = [char.file(v["ref"]) for v in sc.get("views", [])] + [char.file(v["cache"]) for v in sc.get("views", []) if v.get("cache")]
    scripts = ["geometry/head_cut.py", "texture/transfer_head.py"] + ([] if sc.get("cache") and all(
        v.get("cache") for v in sc.get("views", [])) else ["hunyuan/paint_variant.py"])
    r = Run(char, "head", cfg, ins + vins, scripts, force, label)
    if r.reused:
        return r
    cut = _head_cut(char, r, po["paint"], fd / "fit-front")
    outs = {"head_glb": cut / "head.glb", "head_index": cut / "head_face_index.npy", "head_cut": cut / "head-cut.json"}
    if not sc.get("enabled", True):
        shutil.copy(base, r.dir / "basecolor.png")
        outs["basecolor"] = r.dir / "basecolor.png"
        r.finish(outs, notes="close-up paint off: head cut only (cleanup needs it)")
        return r
    hp = r.dir / "paint-head"
    if sc.get("cache"):
        hp.mkdir()
        shutil.copy(char.file(sc["cache"]), hp / "paint.glb")
    else:
        cmd = [hunyuan_python(), script("hunyuan/paint_variant.py"), hp, "--shape", cut / "head.glb",
               "--front", cut / "ref-head-src.png", "--orient", sc.get("orient", "zflip")]
        if sc.get("yaw"):
            cmd += ["--yaw", sc["yaw"]]
        r.sh(cmd, heavy=True)
    cmd = [py(), script("texture/transfer_head.py"), po["paint"], base, hp / "paint.glb", cut / "head-cut.json",
           cut / "head_face_index.npy", r.dir / "transfer", "--nv", _csv(sc.get("transfer_nv", [0.25, 0.55]))]
    if sc.get("yaw"):
        cmd += ["--nv-az", sc["yaw"]]
    r.sh(cmd)
    outs.update({"basecolor": r.dir / "transfer" / "basecolor.png", "head_paint": hp / "paint.glb"})
    tex = outs["basecolor"]
    for v in sc.get("views", []):
        tex = _head_view(char, r, v, po["paint"], fd / "fit-front", cut, tex)
    outs["basecolor"] = tex
    r.finish(outs)
    return r


def _head_view(char, r, v, pnt, ff, cut, base):
    """One extra reference view: crop, paint a model cut from v["yaw"], blend in on the surfaces facing it."""
    d = r.dir / "views" / v["name"]
    d.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    im = np.array(Image.open(char.file(v["ref"])).convert("RGBA").crop(tuple(int(x) for x in v["rect"]))).astype(np.float32)
    if v.get("unpink"):
        rgb = im[..., :3] / 255
        mx, mn = rgb.max(-1), rgb.min(-1)
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        pink = (rgb[..., 0] > rgb[..., 1] + 0.15) & (rgb[..., 2] > rgb[..., 1] + 0.15) & (sat > 0.3) & (mx > 0.45)
        im[pink, 3] = 0
    ref = d / "ref.png"
    Image.fromarray(im.astype(np.uint8)).save(ref)
    vcut = cut
    if v.get("cut_rect"):
        vcut = d / "cut"
        r.sh([py(), script("geometry/head_cut.py"), pnt, char.ref("front"), ff, vcut, "--rect", _csv(v["cut_rect"])])
    hp = d / "paint"
    if v.get("cache"):
        hp.mkdir(exist_ok=True)
        shutil.copy(char.file(v["cache"]), hp / "paint.glb")
    else:
        r.sh([hunyuan_python(), script("hunyuan/paint_variant.py"), hp, "--shape", vcut / "head.glb", "--front", ref,
              "--orient", char.stage_cfg("head").get("orient", "zflip"), "--yaw", v["yaw"]], heavy=True)
    r.sh([py(), script("texture/transfer_head.py"), pnt, base, hp / "paint.glb", vcut / "head-cut.json",
          vcut / "head_face_index.npy", d / "transfer", "--nv", _csv(v["nv"]), "--nv-az", v.get("nv_az", v["yaw"]),
          "--sphere", _csv(v["sphere"])])
    return d / "transfer" / "basecolor.png"


# ---------------------------------------------------------------- cleanup
HAIR_ARGS = {"thin": "--thin", "front": "--front", "chroma": "--chroma", "lcompress": "--lcompress", "smooth": "--smooth",
             "strand": "--strand", "strand_freq": "--strand-freq", "lift": "--lift", "bshift": "--bshift",
             "pal_pct": "--pal-pct", "feather3d": "--feather3d", "pad": "--pad"}


def cleanup(char, force=False, label=None):
    sc = char.stage_cfg("cleanup")
    po = outputs(char.latest("paint"))
    ho = outputs(char.latest("head"))
    pr = outputs(char.latest("project"))
    dv = _derived(char)
    hair = sc.get("hair", {})
    sm = sc.get("smooth", {})
    cfg = {"sc": sc, "derived": {k: dv.get(k) for k in ("face_ellipsoid", "hair_ymin")}}
    ins = [po["paint"], ho["basecolor"], ho["head_glb"], ho["head_index"]] + ([pr["face_weight"]] if "face_weight" in pr else [])
    scripts = ["texture/texel_maps.py", "blender/thickness.py", "geometry/thinfrac.py", "texture/hair_fix.py",
               "blender/mesh_smooth.py"]
    r = Run(char, "cleanup", cfg, ins, scripts, force, label)
    if r.reused:
        return r
    tex = ho["basecolor"]
    if hair.get("enabled", True):
        fw = pr.get("face_weight")
        if fw is None:  # no projection: an empty face weight (the front-facing fade still protects the face)
            from PIL import Image
            fw = r.dir / "face-weight-empty.png"
            Image.new("L", Image.open(tex).size, 0).save(fw)
        r.sh([py(), script("texture/texel_maps.py"), po["paint"], r.dir / "texel-maps.npz"])
        r.sh([py(), script("texture/texel_maps.py"), ho["head_glb"], r.dir / "texel-maps-head.npz", "--conservative"])
        r.sh([blender(), "-b", "--python", script("blender/thickness.py"), "--", ho["head_glb"], r.dir / "head-thickness.npy"])
        r.sh([py(), script("geometry/thinfrac.py"), ho["head_glb"], r.dir / "head-thickness.npy", r.dir / "head-thinfrac.npy",
              "--thin", hair.get("thin", 0.06)])
        cmd = [py(), script("texture/hair_fix.py"), r.dir / "texel-maps.npz", tex, ho["head_index"], r.dir / "head-thickness.npy",
               fw, r.dir / "hair", "--ymin", dv["hair_ymin"], "--thinfrac", r.dir / "head-thinfrac.npy",
               "--head-maps", r.dir / "texel-maps-head.npz"]
        for k, flag in HAIR_ARGS.items():
            if k in hair:
                cmd += [flag, _csv(hair[k]) if isinstance(hair[k], list) else hair[k]]
        r.sh(cmd)
        tex = r.dir / "hair" / "basecolor.png"
    else:  # outputs must live in the run folder
        shutil.copy(tex, r.dir / "basecolor.png")
        tex = r.dir / "basecolor.png"
    r.sh([blender(), "-b", "--python", script("blender/mesh_smooth.py"), "--", po["paint"], r.dir / "master.glb",
          "--lambda", sm.get("lambda", 0.5), "--iter", sm.get("iter", 4), "--face", _csv(dv["face_ellipsoid"]),
          "--texture", tex])
    r.finish({"master": r.dir / "master.glb", "basecolor": tex})
    return r


# ---------------------------------------------------------------- export
def export(char, force=False, label=None):
    sc = char.stage_cfg("export")
    size = char.cfg["size"]
    master = outputs(char.latest("cleanup"))["master"]
    fd = char.latest("fit")
    dv = _derived(char)
    keys = ("protect_face_blender", "protect_head_blender", "protect_head_r", "protect_head_zmin")
    cfg = {"sc": sc, "size": size, "derived": {k: dv.get(k) for k in keys}}
    r = Run(char, "export", cfg, [master, fd / "fit-front" / "landmarks3d.json"],
            ["blender/tabletop_build.py", "blender/basekit.py", "texture/glb_shrink.py", "verify/verify_glb.py"], force, label)
    if r.reused:
        return r
    base = size["base_mm"]
    if isinstance(base, list):
        raise MgError("oval bases are supported by basekit but not yet wired into tabletop_build (round only)")
    r.sh([blender(), "-b", "--python", script("blender/tabletop_build.py"), "--", master, r.dir,
          "--height-mm", size["height_mm"], "--base-mm", base, "--base-tex", size.get("base_tex", "rich"),
          "--target", sc.get("target_tris", 39500), "--max", sc.get("max_tris", 40000),
          "--earth-step", sc.get("earth_step", 0.9), "--sink-mm", sc.get("sink_mm", 0.2), "--name", char.name,
          "--face", _csv(dv["protect_face_blender"]), "--head", _csv(dv["protect_head_blender"]),
          "--head-r", dv["protect_head_r"], "--head-zmin", dv["protect_head_zmin"]])
    from .turntable import shrink
    glb = shrink(r, r.dir / f"{char.name}-tabletop.glb", sc.get("max_mb", 4.5))
    # front_plus_z compares the eyes with a head centre. Use this model's own (the fit's protect_head_blender, Blender
    # x, y, z -> master glTF x, z, -y): the shape model recentres each mesh, so the paladin's fixed default can fall
    # outside another head. Without a derived centre, verify_glb.py keeps its default. Arguments are not in the run key.
    hb = dv.get("protect_head_blender")
    head = [_csv([hb[0], hb[2], -hb[1]])] if hb else []
    out = r.sh([py(), script("verify/verify_glb.py"), glb, r.dir / "build.json", fd / "fit-front" / "landmarks3d.json",
                r.dir / "verify.json", *head])
    ok = "all_pass True" in out
    r.finish({"glb": glb, "verify": r.dir / "verify.json", "build": r.dir / "build.json"},
             notes={"all_pass": ok, "summary": out.strip().split("\n")[-1]})
    if not ok:
        raise MgError(f"export: verification failed, see {r.dir / 'verify.json'}")
    return r


STAGES = {"shape": shape, "paint": paint, "fit": fit, "project": project, "head": head, "cleanup": cleanup,
          "export": export}


# ---------------------------------------------------------------- judge (any model)
def judge(char, glb=None, flat=False, force=False, label=None):
    if glb is None:
        glb = outputs(char.latest("cleanup"))["master"]
    glb = Path(glb).resolve()
    dv = _derived(char)
    head, full = dv.get("frame_head_blender"), dv.get("frame_full_blender")
    build = glb.parent / "build.json"
    if build.exists():  # an export: figure scaled to mm on a base, GLB in metres; move the master's frames with it
        t = json.load(open(build))["transform_master_to_mm"]
        k, off, zadd = t["scale"], np.array(t["offset_before_scale"]), t["z_add_mm"]
        hc = (np.array(head[:3]) + off) * k + [0, 0, zadd]
        head = [round(float(v), 5) for v in list(hc / 1000) + [head[3] * k / 1000]]
        lo, hi = mesh_bounds(glb)  # glTF, figure + base
        cb = (lo + hi) / 2
        full = [round(float(v), 5) for v in (cb[0], -cb[2], cb[1], max(hi - lo) * 1.05)]
    cfg = {"glb": str(glb), "flat": flat, "head": head, "full": full}
    r = Run(char, "judge", cfg, [glb], ["judge/sheet.py", "blender/head_sheet.py", "blender/swap_texture.py",
                                        "texture/flat_texture.py"], force, label)
    if r.reused:
        return r
    model = glb
    if flat:
        r.sh([py(), script("texture/flat_texture.py"), glb, r.dir / "flat.png"])
        r.sh([blender(), "-b", "--python", script("blender/swap_texture.py"), "--", glb, r.dir / "flat.png", r.dir / "flat.glb"])
        model = r.dir / "flat.glb"
    r.sh([py(), script("judge/sheet.py"), model, r.dir, "--blender", blender(), "--head", _csv(cfg["head"]),
          "--full", _csv(cfg["full"])])
    tmpl = {"stage": "cleanup", "pass": label or r.dir.name, "judge": "", "blind": False, "compared_to": "",
            "better": [], "defects": [], "verdict": "continue", "notes": f"model {glb}" + (" (flat-colour test)" if flat else "")}
    json.dump(tmpl, open(r.dir / "critique.template.json", "w"), indent=1)
    r.finish({"sheet_head": r.dir / "sheet-head.png", "sheet_full": r.dir / "sheet-full.png",
              "sheet_game": r.dir / "sheet-game.png"})
    return r


def mesh_bounds(glb):
    import trimesh
    return np.array(trimesh.load(glb, force="mesh").bounds)
