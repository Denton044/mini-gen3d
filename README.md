# mini-gen3d

Reference images of a character in, a textured digital miniature (GLB for cstupi/Tabletop) out. An LLM drives it:
it writes the character's config from the images, places the annotations, and judges every pass from fixed renders.
The `mg` command does the 3D work: Hunyuan3D shape and paint, camera fit, projection of the original art, a
close-up head paint, cleanup in Blender, and an export checked against Tabletop's limits.

- **Agents:** read [`SKILL.md`](SKILL.md) first. It is the process.
- **Why it is built this way:** [`DESIGN.md`](DESIGN.md).
- **Worked example:** the settings in `characters/paladin/`, from the pilot (history in `docs/`).

The reference pictures and generated models are not in this repo. `characters/` holds settings and notes only, as
examples to read: to build something, start a character of your own with your own pictures.

## Setup

Apple silicon Mac, [uv](https://docs.astral.sh/uv/), Blender 5.x.

```sh
uv sync --group dev          # main environment
setup/hunyuan.sh             # Hunyuan3D env for inference (only needed for characters without a cache)
```

Blender is found on `PATH`, at `/Applications/Blender.app`, or through `MG_BLENDER`. The Hunyuan checkout defaults
to `~/personal/gen3d/hunyuan3d-mlx` (`MG_HUNYUAN`).

## Use

```sh
uv run mg new <name>                         # characters/<name>/: put the reference images in refs/
uv run mg annotate <name> [--rect x0,y0,x1,y1]
uv run mg check <name>
uv run mg run <name> all                     # or one stage: shape paint fit project head cleanup export
uv run mg judge <name> [--glb file] [--flat] [--label pass-3]
uv run mg compare <name> a=<judge run> b=<judge run>
uv run mg spin <file.glb> [--out file.mp4]   # turntable video of a finished model (one full turn)
uv run mg turntable <name> [step]            # rebuild from a recording of the model turning
uv run mg status <name>
```

A character can also be rebuilt from a screen recording of its reference model turning: see "Turntable" in `SKILL.md`.
It needs the Hunyuan environment for every step, not only for inference, and three.js for the comparison page
(`MG_THREE`, default `~/personal/tabletop/web/node_modules/three`). Recordings and models stay in `runs/`, outside git.

## Tests

```sh
uv run pytest                                # schemas and derived values (fast)
uv run pytest -m slow -o addopts=""          # rebuild the paladin byte for byte (skipped: its pictures are not here)
```
