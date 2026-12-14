"""Environment, character loading and run folders.

A run folder is runs/<character>/<stage>/<NNN>-<key>/ where key hashes the stage's config, its input files and the
scripts it calls. Same key: the folder is reused (nothing recomputed, nothing overwritten). New key: a new numbered
folder. `latest` points at the newest successful run of a stage; downstream stages read from it.
"""
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "mg" / "scripts"
SCHEMAS = ROOT / "schemas"


class MgError(Exception):
    pass


# ---------------------------------------------------------------- tools
def blender():
    for c in (os.environ.get("MG_BLENDER"), shutil.which("blender"), "/Applications/Blender.app/Contents/MacOS/Blender"):
        if c and Path(c).exists():
            return c
    raise MgError("Blender not found: set MG_BLENDER")


def hunyuan_dir():
    return Path(os.environ.get("MG_HUNYUAN", Path.home() / "personal/gen3d/hunyuan3d-mlx"))


def hunyuan_python():
    p = hunyuan_dir() / ".venv/bin/python"
    if not p.exists():
        raise MgError(f"Hunyuan environment not found at {p}: run setup/hunyuan.sh or set MG_HUNYUAN")
    return str(p)


def py():
    return sys.executable


def script(rel):
    p = SCRIPTS / rel
    if not p.exists():
        raise MgError(f"missing script {p}")
    return str(p)


# ---------------------------------------------------------------- hashing
def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key_of(cfg, files, scripts):
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode())
    for p in sorted(str(x) for x in files):
        h.update(p.encode() if not Path(p).exists() else file_hash(p).encode())
    for s in sorted(scripts):
        h.update(file_hash(SCRIPTS / s).encode())
    return h.hexdigest()[:10]


# ---------------------------------------------------------------- schemas
def schema(name):
    return json.load(open(SCHEMAS / f"{name}.schema.json"))


def validate(obj, name, where):
    v = jsonschema.Draft202012Validator(schema(name))
    errs = sorted(v.iter_errors(obj), key=lambda e: list(e.path))
    if errs:
        msg = "\n".join(f"  {where}: {'/'.join(map(str, e.path)) or '(top)'}: {e.message}" for e in errs[:20])
        raise MgError(f"{where} does not match {name}.schema.json:\n{msg}")


# ---------------------------------------------------------------- character
class Character:
    def __init__(self, ref):
        p = Path(ref)
        if p.is_dir():
            p = p / "character.json"
        elif not p.exists():
            p = ROOT / "characters" / ref / "character.json"
        if not p.exists():
            raise MgError(f"no character config at {p}")
        self.path = p.resolve()
        self.dir = self.path.parent
        self.cfg = json.load(open(self.path))
        validate(self.cfg, "character", str(self.path.relative_to(ROOT)) if ROOT in self.path.parents else str(self.path))
        self.name = self.cfg["name"]
        self.runs = ROOT / "runs" / self.name

    def file(self, rel):
        p = (self.dir / rel).resolve()
        if not p.exists():
            raise MgError(f"{self.name}: missing file {rel} ({p})")
        return p

    def ref(self, key, fallback=None):
        r = self.cfg["refs"].get(key) or (self.cfg["refs"].get(fallback) if fallback else None)
        return self.file(r) if r else None

    def stage_cfg(self, stage):
        return self.cfg.get("stages", {}).get(stage, {})

    def ann(self, key, default=None):
        return self.cfg.get("annotations", {}).get(key, default)

    def override(self, key):
        return self.cfg.get("derived_overrides", {}).get(key)

    def latest(self, stage, required=True):
        link = self.runs / stage / "latest"
        if link.exists():
            return link.resolve()
        if required:
            raise MgError(f"{self.name}: stage '{stage}' has no successful run yet: mg run {self.name} {stage}")
        return None


# ---------------------------------------------------------------- runs
class Run:
    """One stage execution in its own folder; commands and their output are logged."""

    def __init__(self, char, stage, cfg, inputs, scripts, force=False, label=None):
        self.char, self.stage = char, stage
        self.key = key_of({"stage": stage, "cfg": cfg}, inputs, scripts)
        base = char.runs / stage
        base.mkdir(parents=True, exist_ok=True)
        hit = [d for d in base.iterdir() if d.is_dir() and not d.is_symlink() and d.name.endswith(self.key)
               and (d / "run.json").exists() and json.load(open(d / "run.json")).get("status") == "ok"]
        self.reused = bool(hit) and not force
        if self.reused:
            self.dir = sorted(hit)[-1]
        else:
            n = 1 + max([int(d.name.split("-")[0]) for d in base.iterdir()
                         if d.is_dir() and not d.is_symlink() and d.name.split("-")[0].isdigit()] or [0])
            self.dir = base / f"{n:03d}-{label + '-' if label else ''}{self.key}"
            self.dir.mkdir()
        self.cfg, self.inputs, self.scripts = cfg, [str(x) for x in inputs], scripts
        self.t0 = time.time()
        self.log = self.dir / "commands.log"

    def sh(self, cmd, env=None, heavy=False):
        cmd = [str(c) for c in cmd]
        lock = self.char.runs.parent / ".heavy.lock"
        if heavy:
            if lock.exists():
                raise MgError(f"another heavy (inference) step holds {lock}: run one at a time, or delete a stale lock")
            lock.write_text(f"{os.getpid()} {self.char.name} {self.stage}\n")
        e = dict(os.environ, MG_HUNYUAN=str(hunyuan_dir()), **(env or {}))
        t = time.time()
        with open(self.log, "a") as f:
            f.write(f"$ {' '.join(cmd)}\n")
            f.flush()
            try:
                r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e)
            finally:
                if heavy and lock.exists():
                    lock.unlink()
            f.write(r.stdout[-20000:])
            f.write(f"# exit {r.returncode} in {time.time() - t:.1f}s\n\n")
        if r.returncode:
            tail = "\n".join(r.stdout.strip().split("\n")[-15:])
            raise MgError(f"{self.stage}: command failed ({r.returncode}), see {self.log}\n{tail}")
        return r.stdout

    def finish(self, outputs, notes=None):
        rec = {"character": self.char.name, "stage": self.stage, "key": self.key, "status": "ok",
               "date": dt.datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - self.t0, 1),
               "config": self.cfg, "inputs": {p: file_hash(p) for p in self.inputs if Path(p).is_file()},
               "scripts": {s: file_hash(SCRIPTS / s) for s in self.scripts},
               "outputs": {k: str(Path(v).relative_to(self.dir)) for k, v in outputs.items()},
               "output_hashes": {k: file_hash(v) for k, v in outputs.items() if Path(v).is_file()}}
        if notes:
            rec["notes"] = notes
        json.dump(rec, open(self.dir / "run.json", "w"), indent=1)
        link = self.char.runs / self.stage / "latest"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(self.dir.name)
        return rec


def outputs(run_dir):
    rec = json.load(open(Path(run_dir) / "run.json"))
    return {k: Path(run_dir) / v for k, v in rec["outputs"].items()}
