> The reviewer's plan for the paladin pilot (2026-12-13), copied unchanged. Its working rules became SKILL.md's.

# 01 · Locate the first loss of likeness

Read [the working agreement](00-start-here.md) for paths. Work in `$OUT/diagnosis/`. This task needs no new model generation.

## Protect the working paint path

1. Inspect the active import path for `hy3dgen/texgen/utils/multiview_utils.py`. Save a local copy of the changed file, its Git diff and the relevant wrapper settings. Record the installed torch, MLX and diffusers versions. Do not reset or upgrade them.
2. Preserve a minimal regression check. On MPS, compare 100 divided by the second entry of a CPU tensor containing [4096, 63.552, 29.043] with the CPU answer. Also test the actual patched scheduler after two calls to set_timesteps. Materialize identical inputs for CPU and device comparisons. Verify several noninitial scale_model_input outputs within a documented floating-point tolerance. Reset scheduler state between trials.
3. The raw reproducer may still fail on this torch build. The patched path must pass before fresh paint inference. Continue cached analysis if it fails. Leave unrelated vendored copies untouched unless the active import resolves there.

## Build a reproducible inspection sheet

Implement a Blender background script using the existing preview conventions. Save camera matrices, focal settings, exposure, lighting and color management once. Use the same framing for all variants and a fixed 1024 × 1024 head crop. Keep the character's head tilt. Inspect hair occlusion before positioning the camera.

| Panel | How to obtain it | Question |
|---|---|---|
| Original | Crop the highest-resolution local front PNG and record native face width and height | Which features actually exist in the source? |
| Paint input | Inspect the locally recentered and resized image when recoverable | Did preprocessing clip an ear, squash the head or erase the eyes? |
| Generated views | Crop the actual front and adjacent debug PNGs before baking | Were eyes and lips already lost during generation? |
| Clay | Render shape.glb and paint.glb with diffuse gray, no textures, no normal maps | Are the eyelids, nose, jaw and mouth geometrically plausible? |
| Base color | Feed the painted base color into an emission shader at strength one for diagnosis | Are defects present without lighting? |
| Lit | Render the untouched original material with soft neutral lights | Are shadows or material channels hiding detail? |
| UV coverage | Highlight facial triangles in UV space and overlay a checker on a copy | How many texels span both eyes? Are islands overlapping or cut across the eyes? |

Use the reference angle, straight-on face, left/right three-quarter and both profiles for the 3D panels. Include a rear hair crop. Keep a separate full-body view at 128 px figure height and 45° elevation as a gameplay proxy. Enlarging a crop aids inspection but adds no source detail.

**Check view indexing explicitly.** The uploaded strip appears to show the back first and the face third. Associate each saved image with its actual camera, normals and position map using visible features. Check left/right orientation and image origin. Compare the actual front weight against the rear weight before changing either. A reversed display order alone does not prove a bake bug.

Log the local reference conditioning size, native generated view dimensions, bake raster size and GLB atlas size independently. Check the saved files and local code before assuming upstream defaults. Track whether the dump occurred before or after resizing.

## Decide which operation to try

| Observation | First action |
|---|---|
| Clay has collapsed or severely displaced features through several angles | Fit and correct the head locally before projection. Use the geometry branch in task 02. |
| Clay is usable but generated face is already wrong | Run the masked projection trial on the baseline mesh. |
| Generated face is good but the unlit GLB is blurry or doubled | Check camera correspondence, blending, UV overlaps and texel density. Run a cached rebake. |
| Unlit face matches but the lit view is dark | Inspect base color space, metallic, roughness, normal strength and shadows individually before replacing texture. |
| Several defects coexist | Fix the earliest confirmed cause first and rerender the same panels. |

Write `head-sheet.png`, `gameplay.png`, `camera-map.json`, `measurements.json` and `decision.md`. State which evidence would change the diagnosis. Then continue to [task 02](02-recover-likeness.md).
