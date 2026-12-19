"""mg base: scenic scatter on a finished export's base (characters/<name>/base.json, schemas/base.schema.json).

Runs after either route's export and never changes it: the input is an export run's <name>-tabletop.blend, the output
a `base-preview` run (renders only) or a `base` run (GLB shrunk and verified like an export, plus the same renders).
"""
import json
import re
from pathlib import Path

from .core import MgError, Run, blender, py, script, validate

SCRIPTS = ["blender/scatter_base.py", "texture/glb_shrink.py", "verify/verify_glb.py"]


def run(char, preview=False, export=None, force=False, label=None, say=print):
    p = char.dir / "base.json"
    if not p.exists():
        raise MgError(f"{char.name}: no base.json (schemas/base.schema.json; worked example characters/sorceress/base.json)")
    cfg = json.load(open(p))
    validate(cfg, "base", f"characters/{char.name}/base.json")
    exp = Path(export).resolve() if export else char.latest("export")
    blend, build = exp / f"{char.name}-tabletop.blend", exp / "build.json"
    if not blend.exists():
        raise MgError(f"{exp} has no {blend.name}: run the export first")
    if build.exists() and json.load(open(build)).get("scenic_base"):
        raise MgError("this export keeps the recording's own scenic base (merge.scenic_base): mg base only covers the synthetic base")
    full = cfg["detail"] == "full"
    r = Run(char, "base-preview" if preview else "base", {"base": cfg, "export": exp.name}, [blend], SCRIPTS, force, label)
    if r.reused:
        return r
    cj = r.dir / "base.json"
    json.dump(cfg, open(cj, "w"), indent=1)
    out = r.sh([blender(), "-b", blend, "--python-exit-code", "1", "--python", script("blender/scatter_base.py"), "--",
                cj, r.dir, char.name, *(["--preview"] if preview else [])])
    stats = json.load(open(r.dir / "base-build.json"))
    _sheets(r.dir)
    outs = {"sheet": r.dir / "sheet.jpg", "base": r.dir / "base.jpg", "stats": r.dir / "base-build.json"}
    notes = {"detail": cfg["detail"], "tris": stats["tris"], "tris_before": stats["tris_before"]}
    if not preview:
        glb = r.dir / f"{char.name}-tabletop.glb"
        png = glb.with_name(glb.stem + "-png.glb")
        glb.rename(png)
        r.sh([py(), script("texture/glb_shrink.py"), png, glb, "--max-mb", cfg.get("export", {}).get("max_mb", 4.5)])
        lm = re.findall(r"(\S+landmarks3d\.json)", (exp / "commands.log").read_text()) if (exp / "commands.log").exists() else []
        if not lm or not build.exists():
            raise MgError(f"cannot verify: {exp} has no build.json or its commands.log names no landmarks3d.json")
        cp = _sh_ok(r, [py(), script("verify/verify_glb.py"), glb, build, lm[-1], r.dir / "verify.json"])
        ver = json.load(open(r.dir / "verify.json"))["checks"]
        failed = sorted(k for k, v in ver.items() if not v["pass"])
        if failed and not (full and failed == ["pilot_cap_40000"]):
            raise MgError(f"base: verification failed ({', '.join(failed)}), see {r.dir / 'verify.json'}")
        notes.update(all_pass=not failed, failed=failed, bytes=glb.stat().st_size, summary=cp.strip().split("\n")[-1])
        outs.update(glb=glb, verify=r.dir / "verify.json")
    r.finish(outs, notes=notes)
    return r


def _sh_ok(r, cmd):
    """verify_glb exits non-zero when a check fails; the caller decides which failures are allowed."""
    try:
        return r.sh(cmd)
    except MgError:
        return open(r.log).read()[-4000:]


def _sheets(d):
    from PIL import Image
    def row(names, h):
        ims = [Image.open(d / f"view-{n}.png").convert("RGB") for n in names]
        ims = [im.resize((round(im.width * h / im.height), h)) for im in ims]
        s = Image.new("RGB", (sum(im.width for im in ims), h))
        x = 0
        for im in ims:
            s.paste(im, (x, 0))
            x += im.width
        return s
    row(["front", "threeq", "back"], 1200).save(d / "sheet.jpg", quality=92)
    row(["base-close", "base-top"], 1000).save(d / "base.jpg", quality=92)
