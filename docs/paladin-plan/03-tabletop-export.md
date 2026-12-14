> The reviewer's plan for the paladin pilot (2026-12-13), copied unchanged. Its working rules became SKILL.md's.

# 03 · Protect likeness through Tabletop export

Read [the assignment](00-start-here.md) and use the selected master from [task 02](02-recover-likeness.md). Preserve its full-resolution geometry and maps. Put derivatives under `$OUT/export/`. If the face is unresolved, use a provisional filename and say why.

## Build the digital miniature

1. Save a packed, editable Blender master. Remove only confirmed debris on a duplicate. Preserve the hair, ears, silhouette, negative spaces, chains and robe edges. Avoid global remeshing or watertight repair for this static digital asset.
2. Look up the intended army slot and reuse a suitable base from the local army assets. Keep the shape and diameter configurable. If no unit size is known, use 32 mm feet-to-crown and a 25 mm circular base for a labeled pilot. Include the base once. Keep the origin at bottom center, the feet in contact and the lowest 3 mm clear of stray geometry that would confuse footprint estimation.
3. Export standard glTF metres, Y up and front +Z. Verify a front landmark and actual bounds after reimport. Tabletop applies its own orientation defaults. Do not pre-apply them twice.
4. Count triangulated surfaces including the base. If necessary, protect the eyes, eyelids, lips, jawline, ears and hairline with a vertex group or separate protected region. Verify weight direction on a small test. Reduce broad flat regions first. Preserve UV seams and material boundaries. Aim for 39,500 triangles total and enforce a maximum of 40,000 on the final GLB. Leave a smaller model alone.
5. Transfer original surface detail to the reduced mesh where needed. Bake tangent-space normals only if they improve the comparison. Keep base color in sRGB and data maps in non-color space. Verify the luminous green accent survives ordinary lighting. If experimenting with emission, save a separate variant and check it under the game lighting.
6. Export selected objects only as a self-contained `paladin-tabletop.glb`. Exclude preview geometry, lights, duplicate high-detail meshes, hidden instances and cameras.

## Verify the actual exported bytes

Use the [Tabletop revision reviewed for the pilot](https://github.com/cstupi/tabletop/tree/c99c224a732d6a7398752381f704bfc1356c3529). Record the target checkout SHA and verify limits against it if different.

| Check | Expected result |
|---|---|
| [Conversion](https://github.com/cstupi/tabletop/blob/main/web/src/lib/mesh/convert.ts) and [Low detail](https://github.com/cstupi/tabletop/blob/main/client/src/Core/LowDetail.cs) | Direct GLBs skip the STL converter's 50k target. The pilot uses 40k including the base to avoid the extra Low-quality reduction above that threshold. This is a production choice, not an upload rejection limit. |
| [Upload limits](https://github.com/cstupi/tabletop/blob/main/server/management/Content/Assets/UploadLimits.cs) | At most 64 MiB, 500k vertices, 1M triangles, eight images and 4096 px per side. More than 250k triangles raises a warning. |
| [Client checks](https://github.com/cstupi/tabletop/blob/main/client/src/Core/GlbPreflight.cs) | GLB 2, JSON ≤1 MiB, one internal buffer, no external URIs. Each accessor ≤3M elements and ≤64 MiB, all accessors ≤128 MiB. Use embedded PNGs or JPEGs and standard materials without required compression extensions. |

- Use triangle-list primitives and sum their index counts divided by three, using POSITION counts for nonindexed primitives. Count vertices across all primitives. Check node instances and actual rendered geometry. Test both 40,000 and 40,001 triangles against the pilot rule.
- Run Khronos glTF Validator locally. Save its JSON and inspect warnings. When available run Tabletop's GlbPreflight.Check and GlbHeader.Check using local files. Label checks that were mirrored or skipped.
- Reimport the GLB into a clean scene. Repeat the task 01 camera set and task 02 scorecard. Compare the selected master against the export at full detail and 128 px figure height. Reject visible facial collapse, missing eyes, hair seams, broken textures, reversed facing or floating feet. If optimization caused the regression, use stronger local protection before trying new generation.
- If the local Godot client is available, check normal and Low settings with several copies at gameplay zoom using a local test scene. Confirm the actual mesh appears instead of a proxy. Record any difference in materials or light. Without a client run, report game compatibility as unverified. Do not upload to a live account.

## Final handoff

Deliver the editable master, validated or clearly provisional GLB, before/after contact sheet, export statistics, validation logs and `$OUT/REPORT.md`. Include three numbers up front: original versus final triangles, GLB size and the before/after likeness score. Add commands to reproduce the winner, any manual work, outstanding checks and the next recommended change. Keep these artifacts local.

Stop after this paladin pilot. If it succeeds, the next experiment is to repeat the same scripts on two other original characters and measure manual landmark time per character.
