"""Tabletop export of a kitbash: the joined model on its base, shrunk, checked, with a lit sheet.

    python export.py <kitbash.json> <kb dir with color.glb> <out dir>

Reads the config's `export`: name, height_mm (whole model, ground to top), base_mm (number, or [length, width] for an
oval), base_tex, earth_step, face [x, y, z] and eyes [[x, y, z], [x, y, z]] in the donor's coordinates (moved with the
first part), head_r, max_mb. Uses the same build, shrink and check scripts as the turntable export."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "mg" / "scripts"
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
cfg, kb, out = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3])
e, pl = cfg["export"], cfg["place"]
out.mkdir(parents=True, exist_ok=True)
tb = lambda p: [pl["pivot_base"][i] + (p[i] - pl["pivot_donor"][i]) * pl["scale"] for i in range(3)]   # place has no rotation here
assert not any(pl.get(k) for k in ("yaw_deg", "lean_deg", "roll_deg")), "export.py: a rotated placement needs the part's full transform"
sc = pl["scale"]
x, y, z = tb(e["face"])
head = [x, y, z - .09 * sc]                                      # head centre: behind the face
json.dump({k: {"xyz": tb(p)} for k, p in zip(("eye_l_centre", "eye_r_centre"), e["eyes"])}, open(out / "landmarks3d.json", "w"), indent=1)
base = e["base_mm"]
run = lambda cmd: subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout
name = e["name"]
o = run([BLENDER, "-b", "--python-exit-code", "1", "--python", S / "blender/tabletop_build.py", "--", kb / "color.glb", out,
         "--height-mm", e["height_mm"], "--base-mm", "x".join(str(v) for v in base) if isinstance(base, list) else base,
         "--base-tex", e.get("base_tex", "rich"), "--earth-step", e.get("earth_step", .9), "--name", name, "--centre", "ground",
         "--face", f"{x:.4f},{y:.4f},{.085 * sc:.4f},{.095 * sc:.4f}", "--head", f"{head[0]:.4f},{-head[2]:.4f},{head[1]:.4f}",
         "--head-r", e.get("head_r", .26) * sc, "--head-zmin", y - .2 * sc])
print([l for l in o.splitlines() if l.startswith("BUILD")][-1])
glb = out / f"{name}-tabletop.glb"
png = glb.with_name(glb.stem + "-png.glb")
glb.rename(png)
print(run([sys.executable, S / "texture/glb_shrink.py", png, glb, "--max-mb", e.get("max_mb", 4.5)]).strip().splitlines()[-1])
r = subprocess.run([sys.executable, str(S / "verify/verify_glb.py"), str(glb), str(out / "build.json"), str(out / "landmarks3d.json"),
                    str(out / "verify.json"), ",".join(f"{v:.4f}" for v in head), str(e.get("max_height_m", .05))], capture_output=True, text=True)
print(r.stdout + r.stderr)
if "all_pass True" not in r.stdout:
    raise SystemExit("export: verification failed")
