# Design

## The idea

The paladin pilot (`docs/paladin-history/`) turned two concept images into a 32 mm Tabletop miniature. Its only
hand work was an LLM looking at images and writing numbers down: 11 landmarks, a face outline, hair polygons, a
head crop, and the settings chosen in each judged pass. The plan's last line asked how much of that "manual
landmark time" a second character would need.

This repo makes that work a designed step instead of a side effect. **The LLM writes the configs; the code does the
maths.** The user provides reference images, a sentence of intent and approval at checkpoints. Everything else the
pipeline needs is written by the LLM in files with schemas, checked by the code, and verified by drawing it back
onto the art or the model before anything depends on it.

| The user | The LLM (files checked by `mg check`) | The code |
|---|---|---|
| reference images, intent | `brief.md`: what must survive, size, measurements | shape and paint inference (Hunyuan3D) |
| approval at checkpoints | `character.json`: annotations, size, per-stage settings | camera fit, projection, masks, head close-up, cleanup |
| | `critique.json` per judged pass, `scores.json` for blind choices | fixed render sheets, flat-colour test, blind shuffling |
| | `decisions.jsonl`: what changed and why | run folders, hashes, Tabletop checks |

`SKILL.md` is the agent's process: stages, checkpoints, the write–overlay–check loop, stop rules, and the plan's
working rules.

## Shape of the code

```
mg/                     the runner (main env: numpy, opencv, trimesh, scipy, pillow, jsonschema)
  cli.py                mg new | annotate | check | run | judge | compare | status
  core.py               tools, character loading + schema check, run folders and hashes
  derive.py             values worked out from the annotations and the fitted mesh
  stages.py             shape, paint, fit, project, head, cleanup, export; judge
  scripts/              the working scripts, each runnable on its own
    hunyuan/            run with the Hunyuan env (setup/hunyuan.sh): hy_run, paint_variant, mps_regression
    blender/            run by Blender in the background: head_sheet, mesh_smooth, thickness, tabletop_build, basekit
    texture/ geometry/  plain Python: projection, masks, transfer, hair fix, texel maps, head cut, camera fit
    annotate/ judge/ verify/
schemas/                character, critique, scores, decision
characters/<name>/      refs/, brief.md, character.json, decisions.jsonl, cache/
runs/<name>/            outputs (git-ignored)
```

**Scripts stay scripts.** Every tool from the paladin run is kept as a standalone command line script (they are
proven: the paladin rebuilds byte for byte through them). The runner builds their arguments from the config. This
keeps each step inspectable and runnable by hand, and lets three Python environments coexist: the main env, the
Hunyuan env (its own dependency pins and Mac workarounds) and Blender's.

**Run folders.** Each stage writes `runs/<name>/<stage>/<NNN>-<key>/`, where the key hashes the stage's config,
its input files and the scripts it calls. Same key: reused, nothing recomputed. Different key: a new folder, never
an overwrite. `latest` points at the newest successful run; downstream stages read from it. `run.json` records the
config, input and output hashes and timings, which replaces the hand-written manifests of the pilot.

**Derived values.** The pilot had paladin numbers baked into five scripts (face crop, face ellipsoid,
decimation protection, neck height, render framing). They are now arguments, computed by `derive.py` from the
landmarks and the fitted mesh. Overrides in `character.json` win and are recorded as such; the paladin's config
carries its historic values so it reproduces exactly. On the paladin the formulas land within 3 px and a few
millimetres of the hand-set values (`tests/test_derive.py`), but a new character's overlays and judging sheets are
the real check.

**Judging is part of the pipeline.** `mg judge` renders a fixed set (six head views, four full views, a 128 px
gameplay proxy) with framing derived per character, so every pass of every character is comparable. `--flat`
renders the model with a flat colour, separating geometry from paint defects (the lesson of Blender round 01).
`mg compare` makes a blind sheet with shuffled letters. Critiques and scores are JSON with schemas, so a judge can
later be a Claude API call without changing the files.

**Inference is optional per stage.** `stages.<stage>.cache` names a GLB to reuse. The paladin's shape, paint and
head close-up were cached in `characters/paladin/cache/` (14 MB), so its rebuild took 90 seconds and needed no GPU
model. Its pictures and cache are no longer in this repo.

## Verified so far

- `mg run paladin all` from the cache reproduces face study variant F's projection, G1's head paint, Blender round
  01 pass 8's texture and the export preview GLB byte for byte (`tests/test_paladin_repro.py`, slow, 90 s).
  Since the `fit_camera.py` outline fix of 2026-12-21 it reproduces its own recorded outputs instead: the camera moved
  slightly (front outline match 0.786 to 0.802, back 0.796 to 0.838); with the old outline code the study files still match.
- The export passes the mirrored Tabletop checks: 39,500 triangles, 3,385,500 bytes.
- `mg annotate`, `mg judge` and `mg compare` produce their sheets for the paladin.
- Shape, paint and head-paint inference through `mg run`, with every derived value computed (no overrides):
  `characters/paladin-front`, the front-only control test (2026-12-14). Export passes all checks.

## Not yet verified

- `setup/hunyuan.sh` was written from the record of the working machine and has not been run on a clean one.
- A second character. The plan's next experiment, and the real test of the derived values and of SKILL.md.
- Oval bases: `basekit` supports them, the export does not pass them through yet.

## Choices made, and why

- **Separate from army-miniatures for now.** That repo builds procedural minis from Army Forge lists; this one
  generates from images. They share the base and the Tabletop target. `basekit.py` is a copy of the base code with
  its origin noted, so either repo can change without breaking the other; merging later means pointing both at one
  copy.
- **No workflow framework.** The pipeline is seven stages in a line. A hash-keyed folder per run gives caching and
  history without a scheduler.
- **No Git LFS.** The paladin cache is 14 MB in a handful of files; plain git is simpler. Revisit if caches grow.
- **TRELLIS left out.** It lost the paladin trial (shattered surface, invented back).
