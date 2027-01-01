"""mg: the mini-gen3d command line.

    mg new <name>                       start a character folder (refs/, brief.md, character.json skeleton)
    mg cutout <char> <image> [--as front|back] [--model M]
                                        cut the figure out of a reference: refs/<as>-src.png (alpha) + refs/<as>.png
    mg annotate <char> [--rect x0,y0,x1,y1] [--zoom 8] [--image front|back]
                                        gridded crops to read coordinates from, and overlays of what is annotated
    mg check <char>                     validate character.json, decisions.jsonl and every critique.json
    mg run <char> <stage>|all [--from S] [--until S] [--force] [--label L]
    mg judge <char> [--glb path] [--flat] [--label L]
                                        fixed render sheet (+ critique template) for the latest cleanup or any GLB
    mg compare <char> name=<judge run> [name=<judge run> ...] [--seed 7]
                                        blind sheet: shuffled letters, key in comparison-key.json (open after scoring)
    mg spin <file.glb> [--out F.mp4] [--clay] [--still N] [--elev 12] [--frames 144] [--res 1080] [--force]
                                        turntable video of a finished model: one full turn, 6 s (any GLB)
    mg turntable <char> [step] [--until S] [--force] [--status]
                                        rebuild from a recording of the model turning (characters/<char>/turntable.json)
    mg base <char> [--preview] [--export RUN] [--force] [--label L]
                                        scenic scatter on the export's base (characters/<char>/base.json)
    mg print check <file.stl> [--base 3] [--wall 0.4] [--fix]
                                        is a print file closed, one body, balanced, and how much of it is too thin
    mg print colour <solid.stl> <painted.npz|ply> [--out stem] [--slim N] [--base 3]
                                        colour print files (3MF and OBJ) from a print shape and a painted model
    mg status <char>                    latest run of every stage, verified flags, open decisions
    mg clock <name> start|pause|resume|stop|report [note]
                                        work clock: active time on a character, excluding waits for the user
"""
import argparse
import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from . import base as B
from . import clock as C
from . import stages as S
from . import turntable as T
from .core import ROOT, Character, MgError, blender, hunyuan_python, py, script, validate

SKELETON = {
    "name": None,
    "brief": "brief.md",
    "refs": {"front": "refs/front.png"},
    "size": {"height_mm": 32, "base_mm": 25, "base_tex": "rich", "label": "pilot default until the army slot is known"},
    "annotations": {},
    "stages": {"shape": {"seed": 42}, "paint": {"texture_size": 1024}, "project": {"enabled": True},
               "head": {"enabled": True, "orient": "zflip", "transfer_nv": [0.25, 0.55]},
               "cleanup": {"smooth": {"lambda": 0.5, "iter": 4}, "hair": {"enabled": False}},
               "export": {"target_tris": 39500, "max_tris": 40000}},
}


def cmd_new(a):
    d = ROOT / "characters" / a.name
    if d.exists():
        raise MgError(f"{d} exists")
    (d / "refs").mkdir(parents=True)
    c = dict(SKELETON, name=a.name)
    json.dump(c, open(d / "character.json", "w"), indent=1)
    (d / "brief.md").write_text(f"# {a.name}, brief\n\n**Reference:** \n\n**Must survive into the miniature:**\n- \n\n"
                                "**Target:** \n\n**Source measurements:** \n")
    (d / "decisions.jsonl").write_text("")
    print(f"{d}\nput the reference images in refs/, then follow SKILL.md (intake)")


def cmd_cutout(a):
    ch = Character(a.char)
    img = Path(a.image)
    if not img.is_absolute():
        img = (ch.dir / "refs" / img) if (ch.dir / "refs" / img).exists() else img.resolve()
    if not img.exists():
        raise MgError(f"{img} not found")
    outs = {(ch.dir / "refs" / f"{a.as_}{s}.png").resolve() for s in ("", "-src")}
    if img.resolve() in outs:
        raise MgError(f"{img.name} would be overwritten: keep the user's image under another name (e.g. {a.as_}-orig.png)")
    cmd = [hunyuan_python(), "-I", script("annotate/cutout.py"), img, ch.dir / "refs", a.as_, ch.runs / "cutout",
           "--model", a.model]
    subprocess.run([str(c) for c in cmd], check=True)
    c = json.load(open(ch.path))
    c["refs"][a.as_] = f"refs/{a.as_}-src.png"
    c["refs"][f"shape_{a.as_}"] = f"refs/{a.as_}.png"
    json.dump(c, open(ch.path, "w"), indent=1)
    print(f"refs.{a.as_} = refs/{a.as_}-src.png, refs.shape_{a.as_} = refs/{a.as_}.png\n"
          f"look at {ch.runs / 'cutout' / f'cutout-{a.as_}.png'} before going on")


def cmd_annotate(a):
    ch = Character(a.char)
    out = ch.runs / "annotate"
    out.mkdir(parents=True, exist_ok=True)
    img = ch.ref(a.image)
    if img is None:
        raise MgError(f"no {a.image} reference")
    tag = a.rect.replace(",", "_") if a.rect else "full"
    g = out / f"grid-{a.image}-{tag}.png"
    cmd = [py(), script("annotate/grid.py"), img, g, "--zoom", str(a.zoom if a.rect else 1), "--step",
           str(a.step if a.rect else 50), "--label", str(a.label if a.rect else 100)]
    if a.rect:
        cmd += ["--rect", a.rect]
    subprocess.run(cmd, check=True)
    subprocess.run([py(), script("annotate/overlay.py"), ch.path, out], check=True)


def cmd_check(a):
    ch = Character(a.char)  # validates character.json
    n = 0
    dp = ch.dir / "decisions.jsonl"
    if dp.exists():
        for i, line in enumerate(dp.read_text().splitlines(), 1):
            if line.strip():
                validate(json.loads(line), "decision", f"decisions.jsonl line {i}")
                n += 1
    crit = list(ch.runs.glob("**/critique.json")) if ch.runs.exists() else []
    for c in crit:
        validate(json.load(open(c)), "critique", str(c.relative_to(ROOT)))
    sc = list(ch.runs.glob("**/scores.json")) if ch.runs.exists() else []
    for c in sc:
        validate(json.load(open(c)), "scores", str(c.relative_to(ROOT)))
    unverified = [k for k, v in ch.cfg.get("annotations", {}).items() if isinstance(v, dict) and v.get("verified") is False]
    print(f"{ch.name}: character.json OK, {n} decisions, {len(crit)} critiques, {len(sc)} score sheets OK")
    if unverified:
        print(f"  not yet verified: {', '.join(unverified)}")


def cmd_run(a):
    ch = Character(a.char)
    if a.stage == "all":
        lo = S.ORDER.index(a.from_) if a.from_ else 0
        hi = S.ORDER.index(a.until) + 1 if a.until else len(S.ORDER)
        todo = S.ORDER[lo:hi]
    else:
        todo = [a.stage]
    for st in todo:
        r = S.STAGES[st](ch, force=a.force and (a.stage != "all" or st == todo[0]), label=a.label)
        rec = json.load(open(r.dir / "run.json"))
        print(f"{st:8s} {'reused' if r.reused else 'ran   '} {r.dir.relative_to(ROOT)}  ({rec['seconds']} s)"
              + (f"  {rec['notes']}" if rec.get("notes") else ""))


def cmd_judge(a):
    ch = Character(a.char)
    r = S.judge(ch, glb=a.glb, flat=a.flat, force=a.force, label=a.label)
    print(f"{'reused' if r.reused else 'ran'} {r.dir}\n{r.dir / 'sheet-head.png'}\n{r.dir / 'sheet-full.png'}\n"
          f"{r.dir / 'sheet-game.png'}\n"
          f"write {r.dir / 'critique.json'} from critique.template.json (schemas/critique.schema.json)")


def cmd_compare(a):
    import datetime as dt
    ch = Character(a.char)
    from .derive import load
    crop = load(ch.latest("fit") / "derived.json")["fit_box_px"]
    out = ch.runs / "compare" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    items = []
    for it in a.items:
        name, rd = it.split("=", 1)
        p = Path(rd)
        if not p.is_absolute():
            p = ch.runs / "judge" / rd
        items.append(f"{name}={p / 'head'}")
    subprocess.run([py(), script("judge/compare.py"), ch.ref("front"), out, *items, "--crop", ",".join(map(str, crop)),
                    "--seed", str(a.seed)], check=True)
    print(f"score {out / 'comparison.png'} into {out / 'scores.json'} (schemas/scores.schema.json) before opening the key")


def cmd_spin(a):
    glb = Path(a.glb).resolve()
    if not glb.is_file():
        raise MgError(f"no such file: {glb}")
    out = Path(a.out).resolve() if a.out else glb.with_name(f"{glb.stem}-turntable.mp4")
    made = Path(f"{out}.png") if a.still else out
    if made.exists() and not a.force:
        raise MgError(f"{made} exists: pass --force to replace it, or --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [blender(), "-b", "--python-exit-code", "1", "--python", script("blender/spin.py"), "--", glb, out]
    for k in ("frames", "fps", "res", "elev", "still"):
        cmd += [f"--{k}", getattr(a, k)]
    r = subprocess.run([str(c) for c in cmd + (["--clay"] if a.clay else [])], capture_output=True, text=True)
    if r.returncode or not made.exists():
        raise MgError(f"spin failed:\n{(r.stdout + r.stderr)[-1500:]}")
    print(made)


def cmd_turntable(a):
    ch = Character(a.char)
    if a.runs:
        ch.runs = Path(a.runs).resolve()
    if a.status:
        return T.status(ch)
    T.run(ch, only=a.step, until=a.until, force=a.force, shapes=a.shapes, label=a.label, say=lambda m: print(m, flush=True))


def cmd_base(a):
    ch = Character(a.char)
    r = B.run(ch, preview=a.preview, export=a.export, force=a.force, label=a.label)
    rec = json.load(open(r.dir / "run.json"))
    print(f"{rec['stage']} {'reused' if r.reused else 'ran'} {r.dir}  ({rec['seconds']} s)  {rec.get('notes')}\n"
          f"{r.dir / 'sheet.jpg'}\n{r.dir / 'base.jpg'}")


def cmd_print_check(a):
    stl = Path(a.stl).resolve()
    if not stl.is_file():
        raise MgError(f"no such file: {stl}")
    out = stl.with_suffix(".check.json")
    sound = subprocess.run([py(), script("print/check.py"), str(stl), "--base", str(a.base), "--out", str(out)]
                           + (["--fix"] if a.fix else [])).returncode
    if not out.exists():
        raise MgError(f"{stl.name} could not be read")
    walls = stl.with_suffix(".walls.json")
    r = subprocess.run([blender(), "-b", "--factory-startup", "--python-exit-code", "1", "--python", script("print/walls.py"),
                        "--", str(stl), str(walls), str(a.base), str(a.wall)], capture_output=True, text=True)
    if r.returncode or not walls.exists():
        raise MgError(f"walls failed:\n{(r.stdout + r.stderr)[-1500:]}")
    w = json.loads(walls.read_text())
    walls.unlink()
    out.write_text(json.dumps(json.loads(out.read_text()) | {"walls": w}, indent=1))
    print(f"  thin: {w['under_least_pct']}% of the surface is under {w['least_mm']} mm, {w['under_0.3_pct']}% under 0.3 mm"
          + "".join(f"\n    near {c['near_mm']}: {c['share_of_thin_pct']}% of it, mostly {c['median_mm']} mm" for c in w["worst"][:3])
          + f"\n{out}")
    if sound:
        raise MgError(f"{stl.name} is not one closed body" + ("" if a.fix else ": try --fix"))


def cmd_print_colour(a):
    stl = Path(a.stl).resolve()
    out = Path(a.out).resolve() if a.out else stl.with_name(f"{stl.stem}-colour")
    cmd = [py(), script("print/colour.py"), str(stl), str(Path(a.painted).resolve()), str(out), "--base", str(a.base),
           "--slim", str(a.slim), "--most", str(a.most)]
    if subprocess.run(cmd).returncode:
        raise MgError("no colour files made")
    print(f"{out}.3mf\n{out}-obj.zip\nopen one and look at it before sending it anywhere")


def cmd_clock(a):
    if a.event != "report":
        rec = C.mark(a.name, a.event, " ".join(a.note))
        print(f"clock {a.event} {rec['at']}" + (f"  {rec['note']}" if rec["note"] else ""))
    print(C.report(a.name)[0])


def cmd_status(a):
    ch = Character(a.char)
    for st in S.ORDER + ["judge"]:
        d = ch.latest(st, required=False)
        if d:
            rec = json.load(open(d / "run.json"))
            print(f"{st:8s} {d.relative_to(ROOT)}  {rec['date']}" + (f"  {rec['notes']}" if rec.get("notes") else ""))
        else:
            print(f"{st:8s} -")
    for k, v in ch.cfg.get("annotations", {}).items():
        if isinstance(v, dict) and "verified" in v:
            print(f"annotation {k}: {'verified' if v['verified'] else 'NOT verified'}")
    dp = ch.dir / "decisions.jsonl"
    if dp.exists():
        open_ = [json.loads(l) for l in dp.read_text().splitlines() if l.strip() and json.loads(l).get("status") == "proposed"]
        for d in open_:
            print(f"proposed, awaiting the user: [{d['stage']}] {d['what']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mg", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("new"); p.add_argument("name"); p.set_defaults(f=cmd_new)
    p = sp.add_parser("cutout"); p.add_argument("char"); p.add_argument("image")
    p.add_argument("--as", dest="as_", choices=["front", "back"], default="front")
    p.add_argument("--model", default="isnet-general-use"); p.set_defaults(f=cmd_cutout)
    p = sp.add_parser("annotate"); p.add_argument("char"); p.add_argument("--rect"); p.add_argument("--image", default="front")
    p.add_argument("--zoom", type=int, default=8); p.add_argument("--step", type=int, default=5); p.add_argument("--label", type=int, default=10)
    p.set_defaults(f=cmd_annotate)
    p = sp.add_parser("check"); p.add_argument("char"); p.set_defaults(f=cmd_check)
    p = sp.add_parser("run"); p.add_argument("char"); p.add_argument("stage", choices=S.ORDER + ["all"])
    p.add_argument("--from", dest="from_", choices=S.ORDER); p.add_argument("--until", choices=S.ORDER)
    p.add_argument("--force", action="store_true"); p.add_argument("--label"); p.set_defaults(f=cmd_run)
    p = sp.add_parser("judge"); p.add_argument("char"); p.add_argument("--glb"); p.add_argument("--flat", action="store_true")
    p.add_argument("--force", action="store_true"); p.add_argument("--label"); p.set_defaults(f=cmd_judge)
    p = sp.add_parser("compare"); p.add_argument("char"); p.add_argument("items", nargs="+"); p.add_argument("--seed", type=int, default=7)
    p.set_defaults(f=cmd_compare)
    p = sp.add_parser("spin"); p.add_argument("glb"); p.add_argument("--out"); p.add_argument("--clay", action="store_true")
    p.add_argument("--still", type=int, default=0, help="only this frame, as <out>.png (1 = front, 73 = back)")
    p.add_argument("--elev", type=float, default=12.0); p.add_argument("--frames", type=int, default=144)
    p.add_argument("--fps", type=int, default=24); p.add_argument("--res", type=int, default=1080)
    p.add_argument("--force", action="store_true"); p.set_defaults(f=cmd_spin)
    p = sp.add_parser("turntable"); p.add_argument("char"); p.add_argument("step", nargs="?", choices=T.ORDER)
    p.add_argument("--until", choices=T.ORDER); p.add_argument("--force", action="store_true"); p.add_argument("--status", action="store_true")
    p.add_argument("--runs", help="build in this folder instead of runs/<char> (trials)"); p.add_argument("--label")
    p.add_argument("--shapes", help="folder with shape.glb and bust.glb from an earlier run: skips inference")
    p.set_defaults(f=cmd_turntable)
    p = sp.add_parser("base"); p.add_argument("char"); p.add_argument("--preview", action="store_true")
    p.add_argument("--export", help="export run folder to build on (default: the latest export)")
    p.add_argument("--force", action="store_true"); p.add_argument("--label"); p.set_defaults(f=cmd_base)
    pr = sp.add_parser("print").add_subparsers(dest="what", required=True)
    p = pr.add_parser("check"); p.add_argument("stl"); p.add_argument("--base", type=float, default=0.0, help="height of the base in mm")
    p.add_argument("--wall", type=float, default=0.4, help="thinnest wall the printer holds, in mm"); p.add_argument("--fix", action="store_true")
    p.set_defaults(f=cmd_print_check)
    p = pr.add_parser("colour"); p.add_argument("stl"); p.add_argument("painted"); p.add_argument("--out", help="path without an ending")
    p.add_argument("--slim", type=int, default=0); p.add_argument("--most", type=int, default=1350000)
    p.add_argument("--base", type=float, default=0.0); p.set_defaults(f=cmd_print_colour)
    if find_spec("mg.publish"):  # an extra command that only some copies of this repo have
        from . import publish
        publish.add_command(sp)
    p = sp.add_parser("status"); p.add_argument("char"); p.set_defaults(f=cmd_status)
    p = sp.add_parser("clock"); p.add_argument("name"); p.add_argument("event", choices=list(C.EVENTS) + ["report"])
    p.add_argument("note", nargs="*"); p.set_defaults(f=cmd_clock)
    a = ap.parse_args(argv)
    try:
        a.f(a)
    except MgError as e:
        print(f"mg: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
