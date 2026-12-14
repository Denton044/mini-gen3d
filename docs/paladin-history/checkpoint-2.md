> Historic record, copied unchanged from army-miniatures `blood-elves/out-gen3d/paladin/` on 2026-12-14. Paths and image links point at that folder, not at this repo.

# Paladin miniature: checkpoint 2 (2026-12-13)

This picks up from the first checkpoint, `../checkpoint-2026-12-13/CHECKPOINT.md`, which covers the GPU setup and the fix for the noisy painted textures. It covers everything since: the reviewer's three-task plan (diagnose the face, recover the likeness, export for Tabletop) and two rounds of follow-up.

## Where it stands

**A finished, validated game file for cstupi/Tabletop:**

```
/Users/dentonzhao/personal/army-miniatures/blood-elves/out-gen3d/paladin/face-study-01/export/paladin-tabletop.glb
```

| | Start of this phase | Now |
|---|---|---|
| Face likeness (blind, 1–5) | 1 | **4** (artefacts 5, 128 px read 4) |
| Triangles | 239,392, no base | **39,500** including a 25 mm base (Tabletop's Low-quality threshold is 40,000) |
| File size | 8.25 MB | **3.40 MB** |
| Validation | none | All Tabletop limits pass (mirrored from the local source); Khronos glTF Validator reports 0 errors and 0 warnings |

![export before and after](img/06-export-before-after.png)
![full figure: master above, game file below](img/07-export-full-figure.png)

## Goal and constraints (from the reviewer's plan)

**Goal:** one textured, static digital miniature for Tabletop that keeps the front art's likeness: the tilted expression, the glowing green eyes and the mouth. Printing, rigging and an army generator are out of scope.

**Constraints:**
- Run locally only: no uploads, no paid inference, no pushes.
- Run one memory-heavy process at a time.
- Never overwrite the only working output.

**Plan files:** `/Users/dentonzhao/Downloads/paladin-next-steps/` (`00`–`03`).

## Timeline

### Task 01: diagnose why the face was lost
Outputs are in `face-study-01/diagnosis/`; see `decision.md`.

- **The 3D shape is fine.** Untextured renders show brow, eye sockets, nose, lips and the head tilt. Lighting is not the cause either.
- **The paint model loses the face when it generates it.** Eye-centre spacing at each stage:

  | Stage | Eye spacing (px) |
  |---|---|
  | Original art | 25.8 |
  | Paint input, 512 px | 12.9 |
  | Generated face view | ~13 (smudged, one dark eye, no green) |

- **One camera is in the wrong order.** The paint pipeline's main reference camera sees the *back* of the head. It painted a face-coloured oval there, which caused the skin-toned rear hair.
- **The texture is not the bottleneck.** The 1024 texture has 24 texels between the eyes, about as many pixels as the original art has.

![diagnosis sheet](img/01-diagnosis-head-sheet.png)

### Task 02: recover the likeness
Outputs are in `face-study-01/variants/`; see `selection.md`.

- **A1, the camera-order fix, failed.** The face was still crude, and it painted a ghost face on the back of the head. This disproved "camera order is the main cause", and `decision.md` was amended.
- **B projected the original front art onto the texture.** I fitted an orthographic camera to the silhouette (overlap 0.79) and lined the art up with the model's face (ECC alignment, score 0.81). Pixels are kept only where depth confirms the surface is visible, feathered at the edges and blended in linear light. Likeness went from 1 to 4.
- **E added the back art projected onto the rear of the head.** The braided bun replaced the skin-coloured oval.
- **Scoring:** every comparison was scored blind, with rows shuffled and the key opened only after scoring.

![task 02 blind sheet](img/02-task02-blind-A-A1-B.png)

### Task 03: Tabletop export
Outputs are in `face-study-01/export/`.

- **Editable master:** `paladin-master.blend`, packed, with the full-resolution mesh.
- **Pilot size:** 32 mm from feet to crown on a 25 mm base. No army list has a paladin slot, so this is the plan's default.
- **Base:** built with the army repo's own `blender/pipeline/base.py` (rim and earth, levelled under the feet). Soles sit 0.2 mm into the earth, and 73% of sole samples touch it.
- **Reduction:** Blender Decimate with a vertex group protecting the face. A test showed that weight 1 is protected only with `invert_vertex_group`. Face-area triangles went from 1,867 to 1,866.
- **Checks on the exported bytes** (`verify_glb.py` mirrors Tabletop's `GlbPreflight`, `UploadLimits` and `LowDetail` at the local checkout a130baf5; the plan cites c99c224, and the limits match):
  - size, JSON chunk, a single buffer, extensions and images all pass;
  - vertex, triangle and accessor counts pass;
  - the 40,000 / 40,001 triangle rule was tested;
  - orientation is Y up and front +Z, with the base at the origin;
  - the eye landmarks face +Z.
- **Khronos validator:** run locally through npm; clean.

### Follow-up 1: variant F (face outline and side hair)
- **The "ragged chin band" was the art's own jaw shadow, not a mask edge.** The model's lower face is longer than the art's, so the shadow landed on the front of the model's chin.
- **Fixes:**
  - a hand-traced face outline in place of the ellipse;
  - the art's neck shadow filled with chin skin colour;
  - broad face shading evened by 60%;
  - the art stretched 1.7× below the lower lip;
  - a side-hair pass with the ears and sword hilt masked out.
- **Blind result against E:** chin and jaw went from 2 to 4, sides of the head from 2 to 3, and likeness stayed at 4.

![E vs F](img/03-E-vs-F.png)

### Follow-up 2: variant G1, the close-up head paint (current)
- **Method:** I cut the head and shoulders out of the model *with its UVs* and painted them on their own, with the matching crop of the front art as reference. The pipeline scales the head to fill its views, so the face is generated about 5× larger. Because the mesh already had UVs, the paint bakes straight into the full model's texture layout. The run took 110 s and peaked at 11.4 GB.
- **What it produced:** the face view shows glowing green eyes, the smirk and the braided bun. The back and side views invent faces again, so only front-facing triangles were taken (`transfer_head.py`).
- **Blind scores:**

  | Version | Likeness | Artefacts | Sides and ¾ views | 128 px read |
  |---|---|---|---|---|
  | F | 4 | 3 | 3 | 3 |
  | G2 (keeps F's face) | 4 | 3 | 3 | 3 |
  | **G1** | 4 | **5** | **4** | **4** |

- **Export:** the game file was rebuilt from G1. The reduced file scored the same as the full-resolution master blind.

![close-up generated face view](img/04-closeup-generated-face-view.png)
![blind F / G1 / G2](img/05-blind-F-G1-G2.png)

## Key findings worth carrying forward

1. **Resolution is what limits Hunyuan Paint on faces.** Giving it the head alone (about 5× zoom) fixed the likeness. Projecting the art is a decent fallback, but it inherits the art's lighting and proportions.
2. **The paint pipeline invents a face on whichever horizontal view is opposite the reference.** Take only the triangles facing the reference camera from any run.
3. **Cutting the mesh with its UVs lets a partial paint run bake straight into the full model's texture layout**, with no re-unwrapping.
4. **Blender Decimate protects the vertex group only with `invert_vertex_group=True`.**
5. **Hunyuan GLBs re-exported through Blender come out unwelded** (three vertices per triangle). Weld before decimating.

## Files

Base folder: `/Users/dentonzhao/personal/army-miniatures/blood-elves/out-gen3d/`

| What | Path |
|---|---|
| Full report (reproduce commands, all checks) | `paladin/face-study-01/REPORT.md` |
| Game file | `paladin/face-study-01/export/paladin-tabletop.glb` |
| Editable master | `paladin/face-study-01/export/paladin-master.blend` |
| Validation logs | `paladin/face-study-01/export/verify.json`, `gltf-validator.json`, `feet-contact.json` |
| Earlier exports (E, F, pre-sink) | `paladin/face-study-01/export/superseded-*` |
| All variants and blind sheets | `paladin/face-study-01/variants/{A1,B*,E,F,G}` |
| Hashes of outputs and scripts | `paladin/face-study-01/manifest/` |
| Scripts | `tools/face_study/` |

**The scripts:**

| Script | What it does |
|---|---|
| `head_sheet.py` | renders the fixed camera set |
| `fit_camera.py` | fits the orthographic camera |
| `register_face.py` | ECC alignment of the art to the model's face |
| `project_face.py` | projects art onto the texture: masks, surface-angle windows, chaining, stretch |
| `make_masks.py` | builds the masks, neck fill and shading evening |
| `paint_variant.py` | paint-only run, with the orientation fix |
| `transfer_head.py` | copies the close-up paint into the full texture |
| `tabletop_build.py` | builds the base, decimates and exports |
| `verify_glb.py` | mirrors Tabletop's file checks |
| `compare.py` | builds the blind comparison sheets |
| `swap_texture.py` | puts a new texture into a GLB |
| others | `dump_mesh.py`, `uv_coverage.py`, `orient_probe.py`, `mps_regression.py` |

**Local patches still in place:**
- `~/personal/gen3d/hunyuan3d-mlx/hy3dgen/texgen/utils/multiview_utils.py`: the noise fix that keeps the paint step's noise schedule on the GPU. It is uncommitted, and a copy is snapshotted in `manifest/`.
- `tools/hy_run.py`: the `--raster` option.

## Open items

- **Godot client test:** deferred by the user.
- **Tabletop's own `GlbPreflight.Check`:** needs .NET; a Python mirror was used instead.
- **Unit size:** the 32 mm / 25 mm size is a pilot default. Rebuild with `--height-mm` and `--base-mm` once the army slot is known.
- **Sides of the head behind the ears:** still carry the older paint.
- **G1's face:** slightly doll-like, with less head tilt than the art.
- **Head cut:** done in an inline script. Save it as a tool with the crop rectangle as an argument.

## Suggested next steps

1. Save the head cut as a tool.
2. Fix the profiles with a second close-up paint run whose reference camera faces ±45°, again taking only the triangles facing that camera.
3. Repeat the pipeline on two other characters, as the plan recommends, and time the manual work for each. This pilot needed about 15 minutes of hand-placed points: 11 landmarks plus the face and hair outlines.

Nothing was uploaded, committed or pushed, and Tabletop is unchanged. The only download was the gltf-validator npm package.
