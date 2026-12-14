> Historic record, copied unchanged from army-miniatures `blood-elves/out-gen3d/paladin/` on 2026-12-14. Paths and image links point at that folder, not at this repo.

# Blender round 01 (2026-12-14): judged passes on the paladin G1 master

Each pass was rendered with `tools/face_study/round_sheet.sh` (head: ref, l34, lprof, rear, rprof, r34; full figure
and 128 px gameplay) and critiqued before the next change. Not blind: the judge (Claude) knew which pass was which.

| Pass | Change | Critique |
|---|---|---|
| 0 | G1 as exported | skin-orange patch over the left skull, pink ear streaks on the right, blocky, bark-like bun, red crown spot |
| 1 | `hair_fix.py`: hair Lab palette, deblock, 3D strand noise | skin patch gone; muddy brown, dark triangle specks, blocks remain |
| 2 | brighter palette, padding, coverage-normalised UV feather | lighter; specks more visible |
| 3 | isolated thin triangles treated as skull | no change: hypothesis wrong |
| 4 | head-only conservative UV raster | no change |
| (test) | flat colour texture | **blocks are geometry**: unwelded mesh, voxel stair-steps; specks are UV-space feathering on small islands |
| 5s/6s | `mesh_smooth.py` (weld, Laplacian 0.5 x 4, face protected) on G1 / pass 4 | shading blocks gone on both |
| 7 | 3D feather (`--feather3d`) | specks gone; hair greyish next to golden front |
| 8 | `--lift 9 --bshift 7 --lcompress 0.4` | golden, matches front; bun shape partly back. **Selected.** |
| export | `tabletop_build.py --base-tex rich` | first try too dark (linear colours stored as sRGB), fixed; dusty mottled earth |

Not done: head tilt (geometry change; offered as optional). Remaining minor: dark spots on the braid band, faint
streaks on the right of the bun.

Reproduce pass 8 + preview export (from out-gen3d/):
```sh
R=paladin/face-study-01/blender-round-01; G=paladin/face-study-01/variants/G
$PY tools/face_study/texel_maps.py paladin/hy-mv-03/paint.glb $R/texel-maps.npz
$PY tools/face_study/texel_maps.py $G/head.glb $R/texel-maps-head.npz --conservative
$BL -b --python tools/face_study/thickness.py -- $G/head.glb $R/head-thickness.npy
# head-thinfrac.npy: share of thin (<0.06) head triangles within 0.02 of each head triangle centroid (inline, cKDTree)
$PY tools/face_study/hair_fix.py $R/texel-maps.npz $G/G1/basecolor.png $G/head_face_index.npy $R/head-thickness.npy \
  paladin/face-study-01/variants/F/p3-face/weight.png $R/pass-8 --pal-pct 70 --smooth 3 --lcompress 0.4 --strand 0.08 \
  --strand-freq 140 --lift 9 --bshift 7 --thinfrac $R/head-thinfrac.npy --head-maps $R/texel-maps-head.npz
$BL -b --python tools/face_study/mesh_smooth.py -- paladin/hy-mv-03/paint.glb $R/pass-8/paint.glb --lambda 0.5 --iter 4 --texture $R/pass-8/basecolor.png
$BL -b --python tools/face_study/tabletop_build.py -- $R/pass-8/paint.glb $R/export-preview --base-tex rich
$PY tools/face_study/verify_glb.py $R/export-preview/paladin-tabletop.glb $R/export-preview/build.json paladin/face-study-01/variants/B/fit/landmarks3d.json $R/export-preview/verify.json
```
Preview export: 39,500 triangles, 3,385,500 bytes, all mirrored Tabletop checks pass. The live export in
`face-study-01/export/` is unchanged.
