"""mg turntable: rebuild a character from a screen recording of its reference model turning (SKILL.md, "Turntable").

Config: characters/<name>/turntable.json (schemas/turntable.schema.json). Steps run in order in runs/<name>/tt/, one
process at a time; a step is skipped while its settings, its scripts and every step before it are unchanged, so an
interrupted build resumes where it stopped. The last step makes a normal export run."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .core import ROOT, SCRIPTS, MgError, Run, blender, file_hash, hunyuan_dir, hunyuan_python, key_of, script, validate

# step: config sections it reads, its scripts, what it writes in data/
STEPS = {
    "masks": (["figure", "frames", "renders"], ["masks.py", "split.py", "renders.py"], ["bg.png", "masks.jpg"]),
    "camera": (["figure", "frames", "camera", "renders"], ["camera.py", "split.py", "renders.py"], ["calib.npz", "fronts.jpg"]),
    "hull": (["figure", "hull", "crop"], ["hull.py", "common.py"], ["hullvol.npy", "hull.ply"]),
    "views": (["figure", "crop", "bust"], ["views.py", "common.py"], ["v4/front.png"]),
    "shape": (["shape"], ["hy_chunk.py"], ["shape/shape.glb"]),
    "bust": (["bust"], ["hy_chunk.py"], ["bust/shape.glb"]),
    "fit": (["figure", "fit", "crop"], ["fit.py", "common.py"], ["body.ply"]),
    "bustfit": (["figure", "fit", "bust", "crop"], ["fit.py", "common.py"], ["bustfit.ply"]),
    "merge": (["merge", "bust"], ["merge.py", "sdflib.py"], ["solid.ply"]),
    "lowpoly": (["lowpoly"], ["lowpoly.py"], ["low.npz"]),
    "texture": (["figure", "texture", "lowpoly", "export", "crop"], ["texture.py", "common.py"], ["color.glb", "landmarks3d.json"]),
    "paint": (["paint", "merge", "lowpoly", "figure"], ["paint.py", "common.py"], ["painted.png", "paintcheck.jpg"]),
    "bake": (["lowpoly"], ["bake.py"], ["master.glb"]),
}
# what each step builds on; hull, views and the two models do not depend on one another
NEEDS = {"masks": [], "camera": ["masks"], "hull": ["camera"], "views": ["camera"], "shape": ["views"], "bust": ["views"],
         "fit": ["shape"], "bustfit": ["fit", "bust"], "merge": ["fit", "bustfit", "hull"], "lowpoly": ["merge"],
         "texture": ["lowpoly"], "paint": ["texture"], "bake": ["texture", "paint"]}
ORDER = list(STEPS) + ["export"]
BUST_ONLY = ("bust", "bustfit")
OPTIONAL = ("figure", "paint", "renders")                                # sections left out of a step's key when absent


class Turntable:
    def __init__(self, char, shapes=None):
        p = char.dir / "turntable.json"
        if not p.exists():
            raise MgError(f"no {p}: copy characters/paladin/turntable.json and follow SKILL.md, Turntable")
        self.char, self.cfg = char, json.load(open(p))
        validate(self.cfg, "turntable", str(p.relative_to(ROOT)) if ROOT in p.parents else str(p))
        self.shapes = Path(shapes).resolve() if shapes else None
        self.work = char.runs / "tt"
        self.data = self.work / "data"
        self.steps = [s for s in STEPS if ("bust" in self.cfg or s not in BUST_ONLY) and ("paint" in self.cfg or s != "paint")]

    def key(self, step):
        sections, scripts, _ = STEPS[step]
        cfg = {"step": step, "cfg": {s: self.cfg.get(s) for s in sections if s in self.cfg or s not in OPTIONAL}, "video": self.source_sha(),
               "needs": [self.key(s) for s in NEEDS[step] if s in self.steps]}
        files = [self.shapes / f"{step}.glb"] if self.shapes and step in ("shape", "bust") else []
        if step in ("merge", "paint") and "base" in self.cfg["merge"]:      # data files the step reads count too
            files.append(ROOT / self.cfg["merge"]["base"]["npz"])
        if step == "paint":
            files.append(ROOT / self.cfg["paint"]["palette"])
        return key_of(cfg, files, [f"turntable/{s}" for s in [*scripts, "ttlib.py"]])

    def source_sha(self):
        """The recording's sha256, or for renders one sha256 over the image files' own."""
        if "renders" not in self.cfg:
            return self.cfg["video_sha256"]
        return self.cfg["renders"]["sha256"]

    def done(self, step):
        p = self.work / "steps" / f"{step}.json"
        if not p.exists() or not all((self.data / o).exists() for o in STEPS[step][2]):
            return None
        rec = json.load(open(p))
        return rec if rec["key"] == self.key(step) else None

    def prepare(self):
        self.data.mkdir(parents=True, exist_ok=True)
        (self.work / "steps").mkdir(exist_ok=True)
        v = self.data / "turn.mov"
        if "renders" in self.cfg:
            self.check_renders()
        elif not v.exists() or file_hash(v) != self.cfg["video_sha256"]:
            src = (ROOT / self.cfg["video"]).resolve()
            if not src.exists():
                raise MgError(f"recording not found: {src} (recordings are not in git)")
            if file_hash(src) != self.cfg["video_sha256"]:
                raise MgError(f"{src} is not the recording this config was written for (video_sha256 differs)")
            shutil.copy(src, v)
        self.ctx = self.work / "context.json"
        self.ctx.write_text(json.dumps({"cfg": self.cfg, "work": str(self.work)}, indent=1))
        self.env = dict(os.environ, MG_TT_CTX=str(self.ctx), MG_HUNYUAN=str(hunyuan_dir()), PYTORCH_ENABLE_MPS_FALLBACK="1")

    def check_renders(self):
        r = self.cfg["renders"]
        files = [ROOT / r["dir"] / r["pattern"].format(az=a) for a in range(0, 360, r["step_deg"])]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            raise MgError(f"renders not found: {missing[0]} and {len(missing) - 1} more (renders are not in git)")
        got = renders_sha(files)
        if got != r["sha256"]:
            raise MgError(f"the renders in {r['dir']} are not the ones this config was written for (sha256 {got})")

    def sh(self, step, cmd, heavy=False):
        """Output goes to steps/<step>.log as it comes; returns the RESULT line."""
        log, lock = self.work / "steps" / f"{step}.log", self.char.runs.parent / ".heavy.lock"
        if heavy:
            if lock.exists():
                raise MgError(f"another heavy (inference) step holds {lock}: run one at a time, or delete a stale lock")
            lock.write_text(f"{os.getpid()} {self.char.name} turntable {step}\n")
        try:
            with open(log, "w") as f:
                code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=self.env).returncode
        finally:
            if heavy and lock.exists():
                lock.unlink()
        text = log.read_text(errors="replace")
        if code:
            raise MgError(f"turntable {step} failed ({code}), see {log}\n" + "\n".join(text.strip().split("\n")[-15:]))
        res = [l[7:] for l in text.split("\n") if l.startswith("RESULT ")]
        return res[-1] if res else ""

    def run(self, step):
        t0, py, key = time.time(), hunyuan_python(), self.key(step)
        for o in STEPS[step][2]:                              # a failed step must not leave the previous result behind
            (self.data / o).unlink(missing_ok=True)
        if step in ("shape", "bust"):
            out, c = self.data / step, self.cfg[step]
            out.mkdir(exist_ok=True)
            if self.shapes:
                shutil.copy(self.shapes / f"{step}.glb", out / "shape.glb")
                res = f"copied from {self.shapes}"
            else:
                views = self.data / ("v4" if step == "shape" else "bust4")
                cmd = [py, script("turntable/hy_chunk.py"), script("hunyuan/hy_run.py"), out, "--skip-paint",
                       "--octree", c.get("octree", 256), "--seed", c.get("seed", 42)]
                if "preset" in c:                                   # e.g. "mv-turbo" (draft mode, only when the user asks)
                    cmd += ["--shape-preset", c["preset"]]
                if "steps" in c:                                    # diffusion steps; hy_run.py defaults to 30
                    cmd += ["--steps", c["steps"]]
                for v in c.get("views", ("front", "left", "back", "right")):    # leave out views another figure hides
                    cmd += [f"--{v}", views / f"{v}.png"]
                res = self.sh(step, cmd, heavy=True)
        elif step == "bake":
            res = self.sh(step, [blender(), "-b", "--python-exit-code", "1", "--python", script("turntable/bake.py"), "--",
                                 self.data, self.cfg["lowpoly"].get("texture", 2048)])
        else:
            extra = {"fit": ["body"], "bustfit": ["bust"]}.get(step, [])
            res = self.sh(step, [py, script(f"turntable/{STEPS[step][1][0]}"), *extra])
        missing = [o for o in STEPS[step][2] if not (self.data / o).exists()]
        if missing:
            raise MgError(f"turntable {step} did not write {', '.join(missing)}, see {self.work / 'steps'}")
        rec = {"step": step, "key": key, "seconds": round(time.time() - t0, 1), "result": res}
        (self.work / "steps" / f"{step}.json").write_text(json.dumps(rec, indent=1))
        return rec

    def export(self, force=False, label=None):
        """Tabletop GLB, checks, lit sheet and the comparison page, as a normal export run."""
        ec, size, d = self.cfg["export"], self.char.cfg["size"], self.data
        if isinstance(size["base_mm"], list):
            raise MgError("oval bases are not wired into tabletop_build (round only)")
        x, y, z = self.cfg["lowpoly"]["face"]["centre"]
        cfg = {"route": "turntable", "turntable": self.cfg, "size": size, "steps": {s: self.key(s) for s in self.steps}}
        files = ["blender/tabletop_build.py", "blender/basekit.py", "texture/glb_shrink.py", "verify/verify_glb.py", "turntable/shots.py",
                 "turntable/compare.py", "turntable/compare.html.tpl"]
        r = Run(self.char, "export", cfg, [d / "master.glb", d / "landmarks3d.json"], files, force, label or "turntable")
        if r.reused:
            return r
        name, py = self.char.name, hunyuan_python()
        r.sh([blender(), "-b", "--python-exit-code", "1", "--python", script("blender/tabletop_build.py"), "--", d / "master.glb", r.dir,
              "--height-mm", size["height_mm"], "--base-mm", size["base_mm"], "--base-tex", size.get("base_tex", "rich"), "--name", name,
              "--centre", ec.get("centre", "torso"), "--face", f"{x:.4f},{y:.4f},0.1,0.12", "--head", f"{x:.4f},{.09 - z:.4f},{y:.4f}",
              "--head-r", ec.get("head_r", .26), "--head-zmin", ec.get("head_zmin", .6),
              *(["--scenic", "{:.4f},{:.4f},{:.4f}".format(sb["centre"][0], -sb["centre"][1], sb["r"])]
                if (sb := self.cfg["merge"].get("scenic_base")) else [])])
        glb = shrink(r, r.dir / f"{name}-tabletop.glb", ec.get("max_mb", 4.5))
        out = r.sh([py, script("verify/verify_glb.py"), glb, r.dir / "build.json", d / "landmarks3d.json", r.dir / "verify.json"])
        if "all_pass True" not in out:
            raise MgError(f"export: verification failed, see {r.dir / 'verify.json'}")
        t = json.load(open(r.dir / "build.json"))["transform_master_to_mm"]
        shots = r.dir / "shots"
        shots.mkdir()
        r.sh([blender(), "-b", "--python-exit-code", "1", "--python", script("turntable/shots.py"), "--", glb, shots,
              (x + t["offset_before_scale"][0]) * t["scale"] / 1000])
        sheet(shots, r.dir / "sheet.jpg")
        old = self.cfg.get("compare", {}).get("old")
        old = ROOT / old if old and (ROOT / old).exists() else None
        r.sh([py, script("turntable/compare.py"), r.dir, r.dir / "compare.html", *([old] if old else [])], env={"MG_TT_CTX": str(self.ctx)})
        r.finish({"glb": glb, "verify": r.dir / "verify.json", "build": r.dir / "build.json", "sheet": r.dir / "sheet.jpg",
                  "compare": r.dir / "compare.html"}, notes={"all_pass": True, "summary": out.strip().split("\n")[-1]})
        return r


def renders_sha(files):
    import hashlib
    return hashlib.sha256("".join(file_hash(f) for f in files).encode()).hexdigest()


def shrink(r, glb, max_mb):
    """Keep Blender's lossless file as <name>-tabletop-png.glb; the shrunk one (WebP textures, quantized vertices,
    under max_mb) takes the usual name."""
    png = glb.with_name(glb.stem + "-png.glb")
    glb.rename(png)
    r.sh([hunyuan_python(), script("texture/glb_shrink.py"), png, glb, "--max-mb", max_mb])
    return glb


def sheet(shots, out):
    import cv2
    import numpy as np
    row = lambda p, angles: np.hstack([cv2.imread(str(shots / f"{p}{a}.png")) for a in angles])
    cv2.imwrite(str(out), np.vstack([row("full", (0, 45, 90, 180, 270)), row("head", (0, 35, -35, 180, 90))]))


def run(char, only=None, until=None, force=False, shapes=None, label=None, say=print):
    """Everything up to `until` (or just up to `only`, redoing it with force); finished steps are skipped."""
    t = Turntable(char, shapes)
    last = only or until or "export"
    if last not in t.steps + ["export"]:
        raise MgError(f"step {last} needs a bust section in turntable.json")
    t.prepare()
    for s in t.steps:
        if ORDER.index(s) > ORDER.index(last):
            break
        rec = None if force and s == only else t.done(s)
        say(f"{s:8s} {'reused' if rec else 'running'}")
        if not rec:
            rec = t.run(s)
            say(f"{s:8s} {rec['seconds']:.0f} s  {rec['result']}")
    if last == "export":
        r = t.export(force and only == "export", label)
        say(f"export   {'reused' if r.reused else 'ran'} {r.dir}\n{r.dir / 'sheet.jpg'}\n{r.dir / 'compare.html'}")


def status(char, say=print):
    t = Turntable(char)
    for s in t.steps:
        rec = t.done(s)
        say(f"{s:8s} " + (f"done {rec['seconds']:.0f} s  {rec['result']}" if rec else "to do"))
