> The reviewer's plan for the paladin pilot (2026-12-13), copied unchanged. Its working rules became SKILL.md's.

# 02 · Preserve the original face on the existing mesh

Use [task 01](01-diagnose.md) to select the first trial. Keep every variant under `$OUT/variants/<id>/`. Preserve baseline A. Start with a matched comparison and change one factor at a time.

## Trial order

| ID | Change | Compare against | Run when |
|---|---|---|---|
| A | Original hy-mv-03 paint.glb | Source art | Always |
| B | Masked original-face projection at the baseline atlas size | A | Clay geometry is plausible and identity is weak |
| C | Cached rebake at 2048 with the same views, UVs and weights | A | Details disappear during baking or B is texel-limited |
| D | Same projection as B on C | C and B | C can support more face detail |
| E | Rear hair correction on the selected face winner | Face winner | Rear hair still looks skin-colored |

If diagnosis identifies a camera or material bug, save a separate corrected control A1 before applying other changes. When changing geometry, render an unprojected control for the corrected head too. Log the exact parent for each variant.

## B · Direct projection in Blender

1. **Locate the features.** Use the highest-resolution original local PNG. Mark visible inner and outer eye corners, eye centers, nose tip, mouth corners, lower lip, chin and hairline. Store source pixel coordinates, image dimensions and coordinate convention. Record corresponding surface points on the mesh by triangle ID and barycentric coordinates with a mesh hash. Start from a rendered overlay. If automatic matching is uncertain, request one annotated overlay for correction. Never guess a hidden eye position.
2. **Match the camera.** Start with an orthographic fit allowing camera roll, yaw, pitch, scale and translation. Preserve the expression and asymmetric head tilt. Inspect an overlay on the eyes, lips and jaw. Save the transform and residuals. Use a few held-out landmarks to detect overfitting. If the head cannot be aligned without severe distortion, use the geometry branch.
3. **Map visible skin.** Build a skin-only mask excluding hair, ears, jewelry and background. Include the source eyes, eyebrows and lips. Project only the visible face shell using depth testing and surface normals. Reject back-facing, occluded and grazing surfaces. Use a local piecewise affine warp for small residuals only. Reject inverted triangles and obvious stretching.
4. **Blend the patch.** Work in linear color. Match surrounding skin tone using cheek samples while preserving the green eyes and lip contrast. Use a high source weight around the eyes and mouth and feather toward the temples, jaw and hairline. Keep the original side texture where the source offers no reliable coverage. Avoid transferring heavy directional shadows onto the base color.
5. **Bake once.** Write into a copy of the original base-color atlas. Keep the UVs, geometry, normals, roughness and metallic unchanged. Apply island-aware padding. Check that shared UVs cannot overwrite another body region. If UVs must change, give that alteration its own control. Save the source overlay, projection mask, final atlas, difference image and textured GLB.
6. **Check the result in motion through still views.** Inspect both three-quarter angles and profiles for doubled eyes, a mouth painted over the cheek, a visible mask boundary or a flat sticker appearance. Compare base color outside the mask and its padding to confirm no unrelated edits.

## C and D · Test the texture bottleneck

Reuse the highest-resolution cached painted views and the exact camera mapping from task 01. Check whether the same UV coordinates and a repeatable bake are recoverable. First reproduce the 1024 control and compare it to A. If the bake differs materially, compare 1024 and 2048 using the same reconstructed process and label the new control. Do not present an enlarged 1024 atlas as a new bake.

Change only atlas resolution for C. For D apply the same B landmarks and mask at 2048. Measure effective texels across the eyes, output bytes and visible change at gameplay distance. If the view files cannot be recovered, test original-image projection onto a larger atlas with unchanged nonface content. Label it as a projection-only test.

If the face is still starved of pixels, try increasing the facial UV island scale on a separate copy, rebaking all affected maps. Keep it only if the face improves without visible loss elsewhere. Do not allocate a fixed percentage without checking the source detail.

## E · Repair the rear hair independently

Use the original back image to align the bun, braid and hair silhouette. Apply the same visibility-aware approach on a rear hair mask. Exclude neck, armor, shoulders and robe. Inspect both profiles for a seam, verify the front is unchanged and preserve the previous winner if the correction fails.

## Escalation branches

- **Faulty shape.** If the clay nose, brow or jaw is collapsed, use a reversible local sculpt or constrained vertex adjustment on a duplicate, protecting the hairline and neck seam. Compare clay profiles before repainting. If major reconstruction is needed, trial a head-only mesh using a consistent higher-resolution portrait. Check its pose and profile before fitting it to the torso. Preserve the original mesh for rollback.
- **Insufficient source detail.** Look for a true higher-resolution original or matching portrait. A larger crop of the same pixels cannot recover eyelid detail. Treat a generated portrait as a new interpretation and compare its identity to the original before use.
- **Rear projection fails.** Test Paint 2.0 with front and back using the local wrapper's paint-only path only after verifying both references reach the model with correct camera information. Inspect the local code for a hardcoded single reference. Use a fresh directory with a copy of the exact shared shape and confirm no shape generation is triggered. Save both effective inputs and all generated views.
- **Persistent paint failure.** Try a separate head-focused paint pass or Paint 2.1 only if the above evidence warrants it. Confirm the local backend consumes the requested inputs and exports the expected maps. Keep one variable per comparison. Do not retry the memory-heavy PyTorch path simply to cross-check the existing working MLX result.

## Selection rule for this pilot

Shuffle candidate labels. Display the original next to identical unlit and lit head crops, then both three-quarter views and the small gameplay renders. Score each item 0 for lost or broken, 1 for partial, 2 for close to the reference.

| Criterion | Evidence |
|---|---|
| Eyes | Green color, angle, separation and shape |
| Expression | Mouth shape, brows and head tilt |
| Face structure | Jaw, nose and proportion through rotation |
| Integration | No doubled features, visible seam or hair contamination |
| Gameplay | Recognizable color accents and intact silhouette at the fixed zoom |

Suggested acceptance rule: at least 8/10, eyes and integration both 2, and no gameplay regression. Prefer the smallest successful edit. Reject a front-only improvement that breaks either side view. If no candidate passes, identify the best diagnostic result and the remaining blocker. Keep any downstream test export labeled provisional.

Save `comparison.png`, `scores.csv`, `selection.md` and the selected master with its exact settings. Mark agent-only scores provisional. Continue to [task 03](03-tabletop-export.md).
