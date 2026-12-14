> The reviewer's plan for the paladin pilot (2026-12-13), copied unchanged. Its working rules became SKILL.md's.

# Paladin face recovery and Tabletop export

## Claude Code assignment

Continue the December 13 paladin checkpoint on the M3 Max with 36 GB unified memory. Preserve the likeness in the original front artwork, especially the tilted expression, luminous green eyes and mouth. Keep the blonde hair, rear robe and existing pose. Deliver one textured, static digital miniature for cstupi/Tabletop. Printing, rigging and a general army generator are outside this experiment.

**Start with the existing model.** The first objective is a side-by-side comparison on the same mesh without a new diffusion run. Implement the scripts, run them locally and record actual observations. Proceed through the linked tasks in order. Skip conditional trials when the cheaper approach succeeds.

| Order | Task | Evidence needed to continue |
|---|---|---|
| 1 | [Diagnose the face](01-diagnose.md) | Matched head views and a decision on geometry, paint, baking or lighting |
| 2 | [Recover likeness](02-recover-likeness.md) | A comparison against the unchanged baseline, with a selected master or a documented failure |
| 3 | [Prepare the Tabletop GLB](03-tabletop-export.md) | Measured export budget, reimported renders and compatibility report |

## Establish the working directory

Run in the user's existing checkout. Read local project instructions and inspect uncommitted work first. The following commands are read-only.

```bash
export ROOT="$HOME/personal/army-miniatures/blood-elves/out-gen3d"
export HY="$HOME/personal/gen3d/hunyuan3d-mlx"
export P="$ROOT/paladin"
export OUT="$P/face-study-01"
cd "$ROOT" || exit 1
git status --short
git -C "$HY" status --short
"$HY/.venv/bin/python" tools/hy_run.py --help
for f in "$P"/inputs/{front,back}.png "$P"/hy-mv-01/shape.glb \
         "$P"/hy-mv-03/{paint.glb,run.json} "$P"/hy-mv-03/debug/view_*.png
do
  test -f "$f" && shasum -a 256 "$f" || echo "Missing $f"
done
```

Use the installed Blender binary or `/Applications/Blender.app/Contents/MacOS/Blender`. Reuse the working environments, wrapper and preview code. Put new scripts under `tools/face_study/` and generated files under `$OUT`. If the directory exists, resume matching work or create a numbered sibling. Preserve all original runs, inputs and local patches. No external uploads, paid inference, pushes or changes to Tabletop.

## What the checkpoint established

- Hunyuan3D-2mv used front and back for shape. The recorded 239,392 faces are a source mesh statistic. Count exported triangles independently.
- The first usable paint, `hy-mv-03`, reused that shape with Paint 2.0, MLX UNet, Metal rasterization, a front-only paint reference and a reported 1024 atlas. Its paint stage took about 280 seconds. Keep it as control A.
- The MPS scheduler fix is local and uncommitted. Earlier noisy paint attempts cannot establish whether two-reference paint works. TRELLIS tr-01 changed the back of the outfit. Keep that render only as a reference.
- The supplied previews suggest identity loss in the paint views. Geometry quality, UV density and the actual local view settings still need measurement.

## Execution rules

Keep a manifest with input hashes, checkout revisions and local diffs relevant to this study, settings, camera transforms, timings, commands, errors and output hashes. Run one memory-heavy process at a time. Stop on sustained critical memory pressure. Record any manual adjustments and time spent. Never overwrite the only working output.

If a debug image is unavailable, flag that comparison and continue on the painted GLB. If the painted GLB is missing, search this project for a matching copy before requesting it. The uploaded preview strips cannot replace a mesh. Do not rerun the earlier 12-cell survey.

Finish with `$OUT/REPORT.md`. Lead with the cause supported by the evidence, the chosen variant, the most visible remaining defect and the paths to the comparison sheet and GLB. Separate measurements from proposed follow-ups. If blocked, give the precise missing item and a resume command.
