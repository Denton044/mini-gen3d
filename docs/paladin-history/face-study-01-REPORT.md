> Historic record, copied unchanged from army-miniatures `blood-elves/out-gen3d/paladin/` on 2026-12-14. Paths and image links point at that folder, not at this repo.

# Paladin face study 01: report

**Result: a textured 32 mm digital miniature on a 25 mm base for cstupi/Tabletop, with the front art's face projected back on.** Current version: **G1** (2026-12-13, second follow-up: a close-up Hunyuan paint run on the head alone, so the generator works at about 5× the face size). It replaced F, which replaced E. The GLB passes every check mirrored from the local Tabletop source and the Khronos validator. Game compatibility is **unverified**: no Godot client or .NET SDK is installed.

| | Before | After |
|---|---|---|
| Triangles | 239,392 (hy-mv-03 paint.glb, no base) | **39,500** including the base (35,384 figure + 4,116 base); pilot cap 40,000 |
| GLB size | 8,251,372 bytes (hy-mv-03 paint.glb) | **3,401,692 bytes (3.24 MiB)**, 36,555 vertices |
| Likeness score (blind, 1-5) | **1** (baseline hy-mv-03) | **4** for master G1 and **4** for the exported GLB; artefacts 5, 128 px read 4 (F: 4 / 3 / 3) |

Deliverables (all under `paladin/face-study-01/`):

- `export/paladin-tabletop.glb` is the final model, SHA-256 `e42dbfe2…13a6`.
- `export/paladin-master.blend` is the editable master: full-resolution mesh and 1024 atlas, packed.
- `export/paladin-tabletop.blend` is the export scene.
- `export/before-after.png` and `export/full-figure.png` are the contact sheets.
- `export/verify.json`, `export/gltf-validator.json` and `export/feet-contact.json` are the validation logs.
- `export/build.json` holds the export statistics.

## What was wrong (task 01, `diagnosis/`)

- **Geometry is fine.** The clay renders show brow, eye sockets, nose, lips and the head tilt. Lighting is not the cause either: the unlit base colour has the same defect.
- **The paint model lost the face during generation.** Eye-centre spacing is 25.8 px in the original art. The 512 px conditioning image still shows the face at 12.9 px. The generated face view, also about 13 px, has one dark smudged eye and no green. Baking copies that view faithfully.
- **The camera order is wrong in one place.** The weight-1 reference camera (index 0) sees the back of the head, and the model painted a skin-coloured face oval there. This caused the skin-toned rear hair.
- **Correcting that camera did not fix the face** (control A1). The falsifier written in `decision.md` fired, and the decision was amended. The likeness loss comes from the generator working at about 13 px between the eyes, not from the camera order.
- **The atlas is not the bottleneck.** The 1024 atlas has 24 texels between the eye centres, about as many as the art has pixels. So a 2048 rebake (C/D) was not run.

## What fixed it (task 02, `selection.md`, `comparison.png`, `scores.csv`)

The selected variant is E, built from the original art. No new inference was used.

- **Face (B-euclidean):** the front art is projected onto the existing atlas.
  - An orthographic camera was fitted to the silhouette: overlap (IoU) 0.786, roll 0.
  - The art was rigidly aligned to the face the paint model generated on this geometry, using ECC (score 0.81).
  - Pixels are kept only where depth confirms the surface is visible, faded where the surface turns away, feathered at the edge and blended in linear light.
- **Rear hair:** the back concept art is projected onto the rear of the head with a fitted back camera (IoU 0.796). The braided bun and blonde hair replace the skin oval.

### Follow-up: variant F (`variants/F/`, `variants/F/blind/`)

F rebuilds the texture from the baseline in three passes, each starting from the previous pass's texture:

1. **Back pass:** the same back-art projection as E, with a wider surface angle (n·view 0.0 to 0.25 instead of 0.2 to 0.5), so the braid and hair reach further round the sides.
2. **Side pass:** the front art's hair strips beside the face are projected onto surfaces that face sideways (n·view 0 to 0.7, fading out on surfaces that face the camera). The ears and the sword hilt behind the shoulder are masked out.
3. **Face pass:** the ellipse is replaced by a hand-placed face outline (`variants/F/outlines.json`: hairline, temples, jaw, down through the neck to the collar), feathered 4 px. Before projecting:
   - The art's neck shadow below the jawline is filled with the chin's skin colour.
   - Broad shading inside the face is evened by 60% at a 6 px scale. Eyes, lips and brows are finer than that and survive.
   - Below the lower lip the art is stretched 1.7× vertically. The model's lower face is longer than the art's, so without the stretch the art's jaw shadow landed on the front of the model's chin. That shadow was the "ragged band", not the mask edge. Variants k = 1, 1.4 and 1.7 were compared in `variants/F/stretch-compare.png`.

Blind E against F: likeness 4 and 4; chin and jaw 2 → 4; sides of head 2 → 3; rear 4 and 4. The cost is slightly softer eyes in F.

### Second follow-up: variant G1, the close-up head paint (`variants/G/`)

This tests the task 01 finding directly: the generator lost the face because it only had about 13 px between the eyes.

- **Head mesh:** the head, ears and hair down to the shoulders were cut out of hy-mv-03 with their UVs (27,567 triangles), using art rectangle x 150–310, y 15–200 mapped through the fitted camera. The same rectangle of `front-src.png` is the reference image.
- **Paint run:** Paint 2.0 runs on the head mesh alone, mirrored front to back as in A1 so the reference camera sees the face (`paint_variant.py --orient zflip`). It took 110 s with 11.4 GB peak resident memory. The pipeline scales the head to fill its 512 px views, so the face is generated at roughly 5× the size. Because the mesh already had UVs, the result bakes straight into the full model's texture layout.
- **Result:** the face camera's view shows glowing green eyes, the smirk, the braided bun and hair strands, and it follows the model's own proportions. The back and side views again invent a face, so only front-facing triangles are taken.
- **Transfer** (`transfer_head.py`): head paint replaces F's texture on head triangles facing the front (normal +Z 0.25 to 0.55, smoothstep). It fades out over 0.04 units at the cut edges and blends in linear light. G2 kept F's projected face inside its mask instead.

Blind F, G1 and G2 (`variants/G/blind/`):

| Variant | Likeness | Artefacts | Sides and 3/4 | 128 px read |
|---|---|---|---|---|
| F | 4 | 3 | 3 | 3 |
| G2 | 4 | 3 | 3 | 3 |
| G1 | 4 | 5 | 4 | 4 |

G1's face is clean and coherent in every front and 3/4 view. It is slightly doll-like, with less head tilt than the art, which is why likeness stays at 4 rather than 5.

Blind scores, written before the key was opened:

| Variant | Likeness | Artefacts | 128 px read |
|---|---|---|---|
| A (baseline) | 1 | 2 | 2 |
| A1 (camera fix, fresh paint run: 300 s, 12.1 GB peak) | 1 | 2 | 2 |
| B-none | 3 | 3 | 3 |
| B-euclidean | 4 | 3 | 3 |
| B-affine | 4 | 3 | 3 |

A1 also painted a ghost face on the back of the head and was rejected. B-affine tied with B-euclidean and was rejected because it shears the art.

## Export (task 03, `export/`)

**Size and placement**

- No army list has a paladin slot, so this is the labelled pilot default: 32 mm from feet to crown on a 25 mm round base.
- Soles sit 0.2 mm into the earth. Median sole-to-earth gap is −0.02 mm (range −0.16 to +0.15 mm), and 73% of sole samples touch.
- No figure geometry lies below 3 mm; the base is the only geometry there.
- The sword overhangs the base by 3.6 mm on one side.

**Base**

- Built from army-miniatures `blender/pipeline/base.py`: `rim()` plus `earth()` at a 0.9 mm step, levelled under both footprints. Slab, rocks and tufts are off.
- It has its own 128 px material, because the figure atlas is 74% full with no free square.

**Reduction**

- Decimate (collapse) with a "protect" vertex group: face 1.0, rest of head with ears and hairline 0.5.
- The weight direction was checked on a test sphere (`export/decimate-weight-test.json`): weight 1 is protected only with `invert_vertex_group`.
- Face-region triangles went from 1,867 to 1,866.
- The mesh is a single connected part, so no debris was removed.
- No normal map was baked: the export renders match the master without one.

**Orientation and material**

- Y up, front +Z, base centre at the origin, base bottom at y = 0.
- After reimport, both eye landmarks lie within 0.07 mm of the surface and on the +Z side of the head centre.
- Base colour is sRGB PNG, chosen because Godot drops JPEGs with ICC profiles. There are no data maps.
- The green eyes and sword stay visible under ordinary lighting. No emission variant was made.

### Checks on the exported bytes

Tabletop target: the plan cites c99c224. The local checkout `~/personal/tabletop` is at **a130baf5**, and its limits were read from that source and match the plan. One addition at a130baf5: `UploadLimits.TextureBytes` = 16 MiB, which applies to texture assets. Embedded images were checked against it anyway.

| Check | Result | How |
|---|---|---|
| GLB 2 header, size ≤64 MiB | pass (3.23 MiB) | mirrored GlbPreflight/GlbHeader logic in Python (`tools/face_study/verify_glb.py`) |
| JSON chunk ≤1 MiB | pass (2.4 KB) | mirrored |
| One internal buffer, no URIs | pass | mirrored |
| Required extensions | pass (none) | mirrored allow-list |
| Images ≤8, ≤4096 px, PNG/JPEG | pass (1024 PNG + 128 PNG) | mirrored |
| Accessors ≤3M elements, ≤64 MiB each, ≤128 MiB total | pass | mirrored |
| Vertices ≤500k / triangles ≤1M / >250k warning | pass (36,555 / 39,500 / no warning) | mirrored: summed per primitive, indices/3 |
| Pilot cap 40,000 drawn triangles (node instances counted) | pass (39,500) | rule self-test: 40,000 passes with no LowDetail reduction; 40,001 fails and LowDetail.Ratio would apply |
| No cameras or lights | pass | |
| Khronos glTF Validator 2.0.0-dev.3.10 (npm, local) | **0 errors, 0 warnings, 0 infos, 0 hints** | `export/gltf-validator.json` |
| Tabletop's own GlbPreflight.Check / GlbHeader.Check | **skipped**: no .NET SDK | mirrored instead (rows above) |
| Godot client at normal and Low settings | **unverified**: no client found | |
| Reimport: face, eyes, hair seams, textures, facing, feet | pass | `export/before-after.png`, `export/full-figure.png`, `export/scorecard/` (blind: master G1 4/5/4, export 4/5/4) |

## Reproduce the winner

From `out-gen3d/`, with `PY=~/personal/gen3d/hunyuan3d-mlx/.venv/bin/python` and `BL=/Applications/Blender.app/Contents/MacOS/Blender`. All scripts are in `tools/face_study/`; their hashes are in `manifest/scripts.sha256`.

```sh
S=paladin/face-study-01/variants
# B: fit the front camera, register, project (landmarks.json is hand-placed, see Manual work)
$PY tools/face_study/fit_camera.py paladin/hy-mv-03/paint.glb paladin/inputs/front-src.png $S/B/landmarks.json $S/B/fit
$PY tools/face_study/register_face.py paladin/hy-mv-03/paint.glb paladin/inputs/front-src.png $S/B/fit $S/B/landmarks.json
$PY tools/face_study/project_face.py paladin/hy-mv-03/paint.glb paladin/inputs/front-src.png $S/B/fit $S/B-euclidean --warp euclidean
$BL -b --python tools/face_study/swap_texture.py -- paladin/hy-mv-03/paint.glb $S/B-euclidean/basecolor.png $S/B-euclidean/paint.glb
# E: back camera and rear-hair projection
$PY tools/face_study/fit_camera.py paladin/hy-mv-03/paint.glb paladin/inputs/back.png $S/E/landmarks.json $S/E/fit --back --box 460,60,650,360
$PY tools/face_study/project_face.py $S/B-euclidean/paint.glb paladin/inputs/back.png $S/E/fit $S/E --back --warp none --ellipse 553,195,62,135 --feather 12
$BL -b --python tools/face_study/swap_texture.py -- $S/B-euclidean/paint.glb $S/E/basecolor.png $S/E/paint.glb
# F: masks, back pass, side pass, face pass
M=$S/F
$PY tools/face_study/make_masks.py paladin/inputs/front-src.png $M/outlines.json $M
$PY tools/face_study/project_face.py paladin/hy-mv-03/paint.glb paladin/inputs/back.png $S/E/fit $M/p1-back --back --warp none --ellipse 553,195,62,135 --feather 12 --nv 0.0,0.25
$PY tools/face_study/project_face.py paladin/hy-mv-03/paint.glb paladin/inputs/front-src.png $S/B/fit $M/p2-side --warp none --mask $M/side-mask.png --nv 0.0,0.15 --nv-top 0.45,0.7 --tex $M/p1-back/basecolor.png
$PY tools/face_study/project_face.py paladin/hy-mv-03/paint.glb $M/src-even.png $S/B/fit $M/p3-face --warp euclidean --mask $M/face-mask.png --tex $M/p2-side/basecolor.png --stretch 124,1.7
$BL -b --python tools/face_study/swap_texture.py -- paladin/hy-mv-03/paint.glb $M/p3-face/basecolor.png $M/paint.glb
# G1: head cut (inline in the session: head.glb, head_face_index.npy, head-cut.json, ref-head-src.png in $S/G), close-up paint, transfer
G=$S/G
$PY tools/face_study/paint_variant.py $G/paint-head --shape $G/head.glb --front $G/ref-head-src.png --orient zflip
$PY tools/face_study/transfer_head.py paladin/hy-mv-03/paint.glb $M/p3-face/basecolor.png $G/paint-head/paint.glb $G/head-cut.json $G/head_face_index.npy $G/G1 --nv 0.25,0.55
$BL -b --python tools/face_study/swap_texture.py -- paladin/hy-mv-03/paint.glb $G/G1/basecolor.png $G/G1/paint.glb
# export and checks
$BL -b --python tools/face_study/tabletop_build.py -- $G/G1/paint.glb paladin/face-study-01/export
$PY tools/face_study/verify_glb.py paladin/face-study-01/export/paladin-tabletop.glb paladin/face-study-01/export/build.json $S/B/fit/landmarks3d.json paladin/face-study-01/export/verify.json
```

Timings: each projection takes seconds, the export build about 3 s, and each Blender render set under 30 s. Inference was used twice, one heavy process at a time: A1 (300 s, 12.1 GB peak resident memory) and the G head close-up (110 s, 11.4 GB).

## Manual work

- **Front landmarks:** 11 points placed by hand on a 10× pixel grid of `front-src.png`, at ±1 px, taking about 5 minutes.
- **Back art:** no landmarks. A box and an ellipse were placed by eye.
- **Projection ellipse (back art):** set by eye.
- **F outlines:** face outline (17 points), jawline (6), two side-hair polygons and two ear exclusions, placed on a 5× grid of the art, about 10 minutes. The 1.7 stretch was chosen by eye from three candidates.
- **Selection:** the variant was chosen by looking at the blind sheet.
- **ECC registration:** first run inline, then saved as `tools/face_study/register_face.py`, which reproduces the same warp matrices exactly. Its crop window and ellipse are fixed to this face, so they need to become arguments before the next character.

## Outstanding checks

- Godot client test at normal and Low settings: deferred by the user on 2026-12-13.
- Run Tabletop's real `GlbPreflight.Check` and `GlbHeader.Check`. This needs a .NET SDK.
- Unit size: replace the 32 mm / 25 mm pilot default once the paladin's army slot is known. The build takes `--height-mm` and `--base-mm`.

## Known limits and the next recommended change

**Limits**

- The face is generated, not copied. It is slightly doll-like, with less head tilt than the art.
- The profiles behind the ears still carry the earlier paint (F's side pass over the baseline), because the close-up run's side views are unusable.
- The head cut was done in an inline script, not a saved tool.
- The base top is a flat dark brown.

**Next change:**

- Save the head cut as a tool with the rectangle as an argument.
- Give the side-view paint its own crop, or reuse the reference camera at ±45°, to fix the profiles.
- Then repeat the scripts on two other characters, as planned.

As the plan says, this pilot stops here. If it is accepted, the next experiment is to repeat these scripts on two other original characters and time the manual landmark work for each.

## Preserved

- All original runs and inputs are untouched, and their hashes are in `manifest/`.
- The local patch to `hunyuan3d-mlx/hy3dgen/texgen/utils/multiview_utils.py` is snapshotted with its diff, and the regression test passes (`diagnosis/mps-regression.json`).
- The first export, before the 0.2 mm sink, is kept in `export/superseded-v1/`. The E and F exports are kept in `export/superseded-v2-E/` and `export/superseded-v3-F/`, with their renders and scorecards.
- Nothing was uploaded, pushed or committed. Tabletop is unchanged.
- The only download was the gltf-validator npm package, into the session scratchpad.
