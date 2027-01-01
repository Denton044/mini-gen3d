---
name: mini-gen3d
description: Use when the user gives reference images of a character (front, ideally back), a screen recording of a model turning, or a model in an A-pose to recolour and put into other poses, and wants a textured digital miniature (GLB) for Tabletop. The LLM writes the brief and the character config, places the annotations, judges every pass from fixed renders, and stops at the user's checkpoints; the mg commands do the 3D work.
---

# Reference images to a digital miniature

The user brings reference images and a sentence or two of intent. You write everything the pipeline needs to know
(`brief.md`, `character.json`, `decisions.jsonl`, each pass's `critique.json`) and you read the renders it makes.
The code does the geometry, projection, painting, cleanup and export, and checks what you write against
`schemas/`. Nothing you write is trusted until you have looked at it drawn back onto the art or the model.

All commands run from the repo root as `uv run mg ...`. `DESIGN.md` explains why it works this way; `README.md`
has setup.

## Working rules

These come from the paladin plan (`docs/paladin-plan/`) and the paladin's own history.

- **Evidence before the next step.** Each stage ends with something to look at: an overlay, a render sheet, a
  verification report. Look at it, say what it shows, then decide.
- **One change per pass.** When fixing, change one setting in `character.json`, rerun that stage, judge it against
  the previous pass. Say which defect the change targets.
- **Never overwrite.** Run folders are never reused for a different config. The user's delivered file is replaced
  only after the user approves.
- **Write it down.** Every change to `character.json` and every selection is one line in `decisions.jsonl`
  (`schemas/decision.schema.json`), with the evidence. A choice the user has not approved has status `proposed`.
- **Never guess what is not visible.** A landmark you cannot see is `"hidden"`. A cause you have not shown with
  evidence is "unknown": test it before changing anything.
- **Your scores are provisional.** Say when judging was not blind. Use `mg compare` when choosing between
  variants.
- **One heavy process at a time** (inference uses up to 29 GB). Local only: no uploads, no paid inference.
- **Palette before models** (user's request, 2026-12-22). Before any step that generates or repaints a model's
  colour, show the user a colour palette preview image and wait for their approval. Nothing is built from an
  unapproved palette.
- **Stop when it stops helping.** At most 8 passes per stage, or stop after 2 passes without a gain. Report the
  best result and the remaining defect rather than pressing on.

## Work clock (user's request, 2026-12-17)

Time every build: the user wants the build's own working time, not the time spent waiting for them.

- `uv run mg clock <name> start "<note>"` as soon as the user hands over the references, before reading them.
- `mg clock <name> pause "<what you asked>"` right before every message that stops for the user: a checkpoint,
  a question, a request for approval. Pause last, after all your tool work for that turn.
- `mg clock <name> resume "<what they said>"` as the first command when the user answers.
- `mg clock <name> stop "delivered"` once the approved GLB has been delivered.
- `mg clock <name> report` lists each working span and the totals (active time, time waiting on the user). Give
  the active time, plus the time taken by heavy steps (each step's seconds are in `mg turntable --status`), at every
  checkpoint and in the final summary.

The log is `runs/<name>/clock.jsonl`. A background step still running while you wait for the user counts as work:
pause only when nothing of yours is running.

## Process

The order is fixed. Stop at every **checkpoint** and show the user the files named there. A model in an A- or T-pose
that the user wants recoloured or in other poses has its own order: "One figure in many poses".

### 1. Intake

The examples in `characters/` are settings and notes only: their pictures and models are not in this repo.

1. `uv run mg new <name>`, copy the user's images into `characters/<name>/refs/` unchanged, and record their sha256
   in `refs/SOURCES.sha256`.
2. Look at every image. Work out which is the front and which the back. Then
   `uv run mg cutout <name> <image> [--as back]`: it writes `refs/front-src.png` (source resolution, original RGB +
   cut-out alpha: projection and the camera fit read it, and the fit needs the alpha) and `refs/front.png` (1024 px,
   centred: the shape model's input), and sets `refs` in `character.json`. An image that already has transparency
   keeps its own alpha. Look at `runs/<name>/cutout/cutout-front.png` (figure over magenta) before going on: check
   thin parts (weapons, crown spikes) survived and no background is left. Name the user's file anything but
   `front.png` / `front-src.png` (the command refuses to overwrite it).
3. Measure the face: eye-centre spacing in pixels on the `front` image. The paint model sees the figure at 512 px,
   so spacing below about 20 px there means the face will be lost and the close-up head paint is needed (it was
   13 px on the paladin).
4. Write `brief.md`: what must survive into the miniature (from the user's words and the images), the target size
   (the army slot if known, otherwise 32 mm on a 25 mm base, labelled as a pilot default), and the measurements.
5. No back image: ask whether a back or side view exists, even a rough one. If not, say in the brief and at the
   checkpoint that the back will be invented (see "Front-only characters", the default for one picture). Use
   "Single image: the full-detail route" only when the user asks for the detailed version.
6. Palette preview: `uv run python mg/scripts/annotate/palette.py characters/<name>/refs/front-src.png
   runs/<name>/palette/palette.png --json runs/<name>/palette/palette.json`. It groups the figure's colours and
   draws shadow, mid and light swatches with hex codes and where each group sits. In the brief, name each group
   as a material (which parts of the figure it paints) and say what colour the unseen sides and back will get.

**Checkpoint:** the user confirms the brief and approves the palette preview (`runs/<name>/palette/palette.png`)
before any model is generated.

### 2. Annotate

1. `uv run mg annotate <name>` gives the full image with a coarse grid. Pick a rectangle around the face, then
   `uv run mg annotate <name> --rect x0,y0,x1,y1` for an 8x grid with labels every 10 px.
2. Read coordinates off the grid into `character.json` → `annotations` (`schemas/character.schema.json`):
   - `front_landmarks.points`: eye corners and centres, nose tip, mouth corners, lower lip, chin. The image-left
     eye is the figure's right eye: name points by the figure's side and say so in `notes`. Put two or three in
     `held_out` (they measure the camera fit). Set `verified: false`.
   - `outlines`: `face` (skin from hairline through the neck to the collar), `side` (hair beside the face),
     `exclude` (ears, jewellery, hilts), `jaw` (a polyline, for the neck-shadow fill).
   - `head_rect_px`: head, ears and hair down to the shoulders (crown and helm included).
   - Closed helm or mask: mark only what is visible (often just the eye glow) and draw `face` round the faceplate.
     When the visible points lie on one line, `derive.py` takes the face height from the `face` outline and frames
     the head views from `head_rect_px` (its `how` says so); no overrides needed. Check the head sheet framing.
   - `back.box_px` (the figure in the back image) and `back.ellipse_px` (the rear hair) if there is a back image.
3. `uv run mg annotate <name>` again and look at `runs/<name>/annotate/overlay-front.png` (and `-back`). Check each
   point and edge against the art. Fix and redraw, at most two rounds. Then set `verified` to
   `{"by": "<you>", "how": "overlay on an 8x grid", "date": "..."}`.
4. `uv run mg check <name>`.

### 3. Shape and paint

`uv run mg run <name> shape` (about 13 minutes), then `paint` (about 5 minutes). Skip inference by naming a GLB
in `stages.<stage>.cache`. Then `uv run mg run <name> fit`: check the IoU and landmark residuals it prints
(paladin: IoU 0.79, residuals 7 to 8 px; much worse means the landmarks or the shape are wrong) and the derived
values in `runs/<name>/fit/latest/derived.json`.

`uv run mg judge <name> --glb runs/<name>/paint/latest/paint.glb` and `--flat` on the same file. Judge the shape
from the flat-colour sheet: blocks and dark facets there are geometry, not paint.

**Checkpoint:** the user sees the shape and the raw paint.

### 4. Face and head

`uv run mg run <name> project`, then `head`. Judge after each (`uv run mg judge <name> --glb ...` on the stage's
texture swapped in, or run `cleanup` with hair off and judge its master). Projection inherits the art's lighting
and proportions; the head close-up paint follows the model's own proportions. Compare them blind with
`mg compare` when unsure.

### 5. Cleanup passes

1. Start from the flat-colour test (`mg judge --flat`): fix geometry (smoothing) before paint.
2. Each pass: change one setting under `stages.cleanup`, `uv run mg run <name> cleanup --label pass-N`,
   `uv run mg judge <name> --label pass-N`, then write `critique.json` beside the sheets from
   `critique.template.json` (`schemas/critique.schema.json`), and add a line to `decisions.jsonl`.
3. Look at all six head views, the 128 px gameplay view and `sheet-game.png` every time. A front-only gain that breaks
   a side view is a regression. `sheet-game.png` is Tabletop's opening camera (52 deg from above) from four sides: extra
   limbs and unpainted tops show there and not from the front (two of four paladin-front shapes had an extra arm or leg,
   one of them with the best front IoU, 2026-12-22).

### 6. Selection and export

1. Choosing between candidates: `uv run mg compare <name> a=<judge run> b=<judge run>`, score
   `comparison.png` into `scores.json` (`schemas/scores.schema.json`) before opening `comparison-key.json`.
   Acceptance: total 8/10 or more, eyes 2, integration 2, no gameplay regression.
2. `uv run mg run <name> export`: it must end `all_pass True` (Tabletop's limits, mirrored). Judge the exported
   GLB too (`mg judge <name> --glb runs/<name>/export/latest/<name>-tabletop.glb`: frames follow the export's
   scaling): decimation must not collapse the face.
3. File size: every export (both routes) caps the GLB at `max_mb` (default 4.5; `stages.export.max_mb` or the
   turntable's `export.max_mb`). Blender's lossless file is kept as `<name>-tabletop-png.glb`; `texture/glb_shrink.py`
   writes the deliverable `<name>-tabletop.glb` (the one verified): WebP textures (`EXT_texture_webp`, colour q85 at
   full size, normal map q90 at 1024 px) and `KHR_mesh_quantization` (int16 positions under the mesh node's
   translation and scale, int8 normals, uint16 UVs). Topology is unchanged. Over the cap it steps quality and size
   down, and fails if nothing fits. Tabletop allows both extensions (client `GltfQuantization.cs`, server
   `GlbPositions.cs` reads positions through node transforms); `verify_glb.py` decodes the same way.
   Orc 9.7 to 1.36 MB, paladin 8.7 to 1.20 MB with no visible change in close-ups (2026-12-17). Measured on the orc:
   WebP alone 3.1 to 2.0 MB; quantization about 0.4 MB, invisible; normal map 2048 to 1024 about 0.6 MB, invisible;
   colour 1024 softens the teeth and eyes; dropping the normal map flattens the brow (both rejected).
   `--format jpeg --no-quant` gives plain JPEG for a viewer without those extensions. For a GLB delivered before this:
   `uv run python mg/scripts/texture/glb_shrink.py in.glb out.glb`, then `verify_glb.py` on the result.
4. Turntable video, when the user asks to see the model turn: `uv run mg spin <file.glb> [--out F.mp4]`. It takes any GLB,
   the delivered one included, and writes one full turn (6 s, 1080 px, fixed lights) as `<file>-turntable.mp4` beside the
   GLB; give `--out runs/<name>/turntable/<name>-turntable.mp4` to keep it out of a delivery folder. `--still 1` (front) or
   `--still 73` (back) renders one frame in seconds as a test; `--clay` shows it unpainted. The script is
   `mg/scripts/blender/spin.py`. Do not write another one. `mg turntable` is something else: it rebuilds a model from
   a recording.

**Checkpoint:** the user approves before the export is delivered. Mark the decision `approved`.

## Scenic base: scatter on the export's base (sorceress, 2026-12-18)

When the user wants more than the plain earth top (a basing product they link, "add skulls", snow, rubble), use
`mg base <name>` with `characters/<name>/base.json` (`schemas/base.schema.json`). Worked example:
`characters/sorceress/base.json` (Black Forest flock basing with skulls). It runs after the export of either route
and never changes it: it reads an export run's `<name>-tabletop.blend` (the latest, or `--export RUN`), leaves the
figure alone, replaces the base's hidden earth top with a soil skin and scatters the recipe's layers on it.

1. **Read the reference.** Open the user's links or images and write what you see into the recipe: `style` in their
   words, `sources`, the soil colours, then one `scatter` layer per material. Colours are sRGB hex read off the
   reference in normal light. Kinds: `grit` (soil crumbs), `chips` (bark or slate flakes), `tufts` (flock clumps of
   fine granules), `strands` (moss or grass fibres), `rocks`, `crystals` (translucent), `skulls`. Skulls, rocks and
   crystals are placed first and keep clear of each other and of the feet. A shop page that refuses plain fetches
   (429) usually opens in the browser.
2. **Choose the detail.** `"detail": "capped"` is the default to propose: grit, chips, tufts and strands are painted
   into the ground texture, only skulls, rocks and crystals are geometry, and the model stays under the 40,000
   triangle cap (the step fails if it does not: fewer skulls or rocks, or lower `tris` on the skulls).
   `"detail": "full"` makes every piece geometry in lean shapes, about 60,000 more triangles: it fails Tabletop's
   pilot cap, so use it only when the user says the budget may grow, and record that in `decisions.jsonl`.
   A layer's own `"as": "geometry"` or `"paint"` overrides the default (one layer of real chips on a capped base).
3. `uv run mg base <name> --preview` (about a minute, CPU). Look at `sheet.jpg` (front, three-quarter, back) and
   `base.jpg` (close-up and top-down) in the `base-preview` run. The preview is the build without the GLB: what the
   user approves is what they get. Change one thing per pass (`seed` reshuffles everything).

**Checkpoint:** the user approves the preview before the build.

4. `uv run mg base <name>`: the `base` run holds `<name>-tabletop.glb` (shrunk and verified like an export), the
   lossless `-png.glb`, the `.blend`, the same sheets and `base-build.json` (triangles per layer). Capped must
   verify `all_pass`; full may fail `pilot_cap_40000` only, and the run's notes say so. Deliver from this run; the
   plain export stays as it was.

Limits and lessons:

- Round synthetic bases only. An export that kept the recording's own base (`merge.scenic_base`) is refused.
- Counts are per base, not per area: the sorceress recipe (32 mm) on the paladin's 25 mm base came out crowded and
  at 39,942 triangles. Scale counts by the area ratio. Rocks, crystals and skulls scale with the base diameter.
- Painted flock looks flat from low angles; that is the price of the cap. Say so at the preview.
- First build was 220,759 triangles and 15.3 MB (20-triangle granules, bevelled curve strands, full skulls, flat
  shading); the lean shapes here gave the same look in close-ups at 97,000 and 2.0 MB. Do not go back.
- Cycles bakes on the Metal GPU ran out of memory and left skulls and rocks black: the step renders on the CPU.
- Crystals use `KHR_materials_transmission` (not required): a viewer without it shows them glossy and opaque.
- Not built: glow or UV effects, snow drifts, water, tall grass tufts, anything on an oval base.

## Front-only characters

Tested on the paladin with its back image removed (`characters/paladin-front`, its `decisions.jsonl` has the evidence):

- Every stage runs without a back image: the back camera fit and rear-hair projection are skipped.
- Front, three-quarter views and the face come out as well as the two-view run (front IoU 0.83 vs 0.79).
- The back is invented, and wrong in the same way every time: the paladin lost its long hair down the back and its
  closed robe, and the paint model dressed the open shape in a different costume (bodice, short skirt).
- The cause is the shape, not the paint: paint uses the front only in both cases (check with `mg judge --flat`).
- More shape seeds (7, 42, 123) and the single-image model (`stages.shape.preset: "single"`) did not fix it. The
  single-image model fits the front best but is flatter and smudges the face. Do not spend runs on either.
- Only a back view fixes it. Without one, deliver with the back marked "invented" in the brief and the critique,
  and judge rear views for plausibility, not likeness. A back view generated by the local image model and approved by
  the user does fix it: that is part of "Single image: the full-detail route", used only when the user asks for it.

## Single image: the full-detail route (be-rogue-daggers-apart, 2026-12-22)

**Only when the user asks for it** ("detailed", "full detail", "best quality", or by name). The default for one
picture is the normal process with `mg run` ("Front-only characters"); never switch to this route on your own, and if
it is unclear which one the user wants, ask before starting.

The default is quicker and rougher: it invents the back, loses the face and blurs whatever a cape hides. The idea
here is **build in parts**: weapons, body
and head are each shaped alone, large in frame, then joined; each side and each covered part gets its own paint.

Worked example: `characters/be-rogue-daggers-apart`, run folder `runs/be-rogue-daggers-apart/` (**R** below),
delivered 2026-12-22 from `R/head2/final-09`. It took 4 h 12 min of active time, about 2 h 50 min of that in heavy
runs. Tell the user it is a job of hours before starting.

**What is proven and what is not.** Every step below ran on the rogue, but not in this order: the head, the legs and
the shading were redone after the user found faults in a whole-figure build. The order below puts them where they
belong and has not been run from start to finish. It is one character; expect to adapt it. Most of the scripts in R
hold coordinates read off this figure: copy them into the new run folder and replace the numbers, never edit them in
R.

| Heavy step (one at a time) | Measured |
|---|---|
| side views, 2 sides x 3 seeds | 30 min (4 to 6.5 min an image) |
| weapon shape (single-image model) | 7 min |
| body shape, four views | 17 min |
| head: views, then shape | about 15 min, then 19 min |
| body paint, one run per side | 6 to 7 min each, 4 runs |
| close-up paint (head, hips, boots) | 3 to 5 min each, 9 runs |
| leg views (back and one side) | 14 min |

Every heavy script takes `runs/.heavy.lock`, waits while it exists and removes it on exit (`R/head2/run_shape.sh` is
the pattern). Memory peaks: views 21 to 29 GB, body and head shape about 15 GB, whole-figure paint up to 33 GB.

### 1. Intake and plan

Do Process step 1 (cut-out, brief, palette), and add to the brief:

- **The parts list.** What is built alone: every held weapon, the head, and every part that something else covers
  (legs behind a cape, a hip behind a hand). Props cause most of the disagreement between side views.
- **Every garment edge and every bare patch**, limb by limb ("bare upper arm from the shoulder armour to the elbow,
  lace band, glove from the elbow down"). The view prompts need it. The rogue's first side views had plated arms
  because the prompt never mentioned the bare skin, and the user caught it, not you.
- **Palette options.** Measure how much of the art is near black (31 % on the rogue): that reads as murk at 32 mm.
  Show A, the art's own colours, and B, lifted (`R/paint4/lift.py`: gamma 0.66 on Lab lightness; black lace stays
  black).

**Checkpoint:** brief, parts list and palette.

### 2. The missing views

Qwen-Image-Edit runs locally: `R/head2/run_views.sh <jobs.json> <out dir> <log>` (it calls
`~/personal/gen3d/qwen-edit/scripts/run2.sh`). A job is a name, the input pictures, a prompt and
seeds; start from `R/qwen-views/jobs.json`.

1. Erase the weapons from the front first (`R/daggers/prep.py`), and fill what was behind them.
2. Make the back from the front. Then make the sides from **front and back together** (Picture 1, Picture 2), 3 seeds.
3. Prompt for her left side: "right side view", 90 degrees, "her face and body pointing to the left edge of the
   image". For her right side, mirror both inputs, use the same prompt and flip the result: asking for the other side
   directly mostly faces the wrong way.
4. Say what is there (bare skin, garment edges, empty fists) and what is not (no weapons, no train, no brim).
5. Check every view against the front **and** the back, limb by limb: skin or armour, where gloves and boots end,
   which way the toes point, extra ears or straps. Repair by erasing in the cut-out; a second edit redraws the whole
   figure.

Each generated view also adds its own mistakes as geometry. On the paladin a second side made the shape worse; on the
wide, flat-posed rogue the sides gave the depth. Compare in clay before keeping one.

**Checkpoint:** the user approves the views, shown side by side with the front and back.

### 3. Weapons alone

Cut one weapon out of the full-size art, redraw what the hand hides (grip, pommel) and shape it with the single-image
model: `hy_run.py <out> --front <weapon.png> --shape-preset single --skip-paint --seed 42`. Two matching weapons are
one model used twice. `R/daggers/place.py` finds the placement from the front art. If the model fails,
`R/daggers/extrude.py` inflates the outline into a blade.

### 4. Body without weapons

- Put the four weapon-free pictures in `refs.shape_front`, `shape_back`, `shape_left` and `shape_right`; `front` stays
  the full art. Then `uv run mg run <name> shape` (side views switch on the low-memory attention by themselves).
- The model recentres each view on its outline. After erasing a part, hold the old bounding box with alpha-1 pixels in
  the corners, or the views slide against each other. Line left and right up on something both show (the rock).
- Look in clay, from the front, the sides and the game camera, for extra limbs and doubled parts. A front match proves
  little: the paladin variant with the best front IoU had extra limbs. An ear drawn at two heights gives two ears
  (`R/join-02/remove_ear.py`).
- Join the weapons with `mg/scripts/kitbash/join.py <kitbash.json> <out dir>` (example `R/join-03/kitbash.json`). It
  must come out as one closed piece. Its `parts.png` says which source each spot of the colour map came from: step 8
  needs it.

**Checkpoint:** the unpainted figure, all round and from the game camera.

### 5. Head alone

The biggest gain of the whole route. The body's own head had no lips and weak eye sockets.

1. **Level it.** Crop the head at source size, take out the tilt (16 degrees here), and paint out thin brows, ears and
   ponytail (`crop.py`, `level.py`, all in `R/head2/`). Thin parts come back later as parts of their own.
2. **One good profile.** Generate large close-ups of one side, pick one, and mirror it for the other side. Generate
   the back from the front and that profile (`jobs-views.json`, `jobs-back.json`).
3. **Same heights in every view.** Stretch the views until eyes, nose, mouth and chin sit on the same rows
   (`shape_views.py` draws the rows on its sheet). This decides whether the face works.
4. **Shape** with `run_shape.sh <views dir> <out dir> <log>`, all four views, seed 42.
5. **Place and swap.** `place_head.py` fits it to the art; `attach.py` cuts the old head off and joins the new one
   with exact mesh booleans. The distance-field join is too coarse for lips.
6. **Thin parts as parts:** brows as blades traced from the art (`brows.py`), hair as strands (`locks.py`). Hair must
   start **under** the hood or hairline and run unbroken, or it seems to grow out of the face. Small corrections such
   as a sharper nose move the sculpt's own points (`nose.py`).

**Checkpoint:** the unpainted head beside the art: front, both sides, both three-quarter views, brows included.

### 6. Shape corrections, before paint

Look at the clay from behind and from low down with the cape hidden (`R/legs/body_only.py`). Parts the cape covered
come out flat or tube-like. Reshape the finished sculpt with a smooth displacement (`R/legs/shape.py`): no model run,
minutes a round. Print the distance to the cape and other neighbours each time, and check the sculpt is still closed.

If the shape changes after painting, look the colours up on the old shape (`shape.npz`, `R/legs/unshape.py`) and put
the moved points into the final file; nothing is repainted.

### 7. Paint

Use `mg/scripts/hunyuan/paint_variant.py <out> --shape part.glb --front ref.png --orient zflip --yaw V`, with yaw 0
front, 180 back, 90 her left, -90 her right. Without `zflip` the reference is painted on her back.

- **One run per side, and keep only the side the reference shows** (`debug/view_00.png`). The other views of a run are
  invented. `R/paint4/combine2.py` projects each picture onto the texture.
- **Close-ups for the head and every covered or thin part**, as meshes of their own with the cover removed
  (`R/legs/chunks.py`, `run_paint.sh`). On the legs this gave about 540 pixels per unit instead of 178; the blur the
  user saw was exactly this. Check that each paint's outline matches its mesh (0.93 or better; the script stops
  below).
- **The art itself on the front**, warped onto the sculpt with matched points (20 on the face). The user prefers the
  art's eyes to generated ones.
- Bring generated references to the approved palette before painting (`R/paint4/match_views.py`). Where views
  disagree, use colour rules based on position (skin, cape, rock).
- Draw corrections on the flat paints (stray straps, wrong patches) before projecting them (`R/legs/fix_paints.py`).

### 8. One light

The art, each generated view and each paint carry their own light, so a figure stitched from them looks blotchy even
when every patch is sharp. `R/legs/shade.py` evens out the slow light changes per material and paints back one soft
light from above, worked out from the shape: warm shadows on skin, drawing kept on leather. The rogue got this on hips
and legs only; do it for the whole figure next time.

**A model built from two or more components (rider and horse, a kitbash, a weapon from elsewhere) gets a light
examination before the user sees it.** Each component keeps the light it was painted or captured with, and the preview
lamp hides that they are at odds. The user had to point it out on a mounted elf: her armour was lit from above, while
the captured horse under her stayed dark along its back.

    uv run python mg/scripts/judge/light_check.py <name>-tabletop-png.glb <out dir> --parts parts.png --names rider,horse

- `parts.png` is a picture in the layout of the colour map whose grey level is the component's number.
  `kitbash/join.py` writes it (1 the base, 2 the donor, 3 and up the extra donors); in a build of your own, paint it
  from the pieces.
- Look at `light.png`: the colours, and beside them the painted light alone. All components must look like one plaster
  cast under one lamp. The numbers only stop what is plainly wrong (exit code 1).
- By eye, because no number can tell a dark brown from a brown in poor light: leather against leather, black against
  black, metal against metal. That horse was also about one stop darker than its rider in the same materials.
- To mend it, do not make the whole component brighter or darker. Give each of its materials one main colour and light
  it again from the shape, by the rule the other component follows (gain under open sky, loss in shade), with a little
  of the captured drawing kept. Run the check again with `--before <old>-png.glb` to see old above new.

### 9. Game mesh and export

`R/head2/low.py` (about 36,000 triangles, most detail on the face, face enlarged in the texture layout), then
`R/legs/finish.sh <sculpt dir> <final dir>`: 2048 px relief bake, Tabletop export, shrink and all checks in seconds.
It copies `export.sh` and `landmarks3d.json` from `final-03`: set the new figure's size, base, face and head numbers
there. For a figure on a rock use `--centre ground`: the feet guess reads the rock and jumped 6 mm sideways. Check 0
open edges.

### 10. Look before you show

The user found the odd brows, the blurry legs, the loose hair and the covered arms before the builder did. Before
every checkpoint look at, and say what you saw in:

- the head close up from the front, both sides and both three-quarters: brows, eyes, where the hair starts;
- the figure from behind, behind-left, behind-right and **from low down behind**, with and without the cape;
- each limb against the brief's garment list;
- the game camera, all four sides;
- with two or more components, `light.png` of the light examination (step 8);
- old against new at the user's own angles (`R/legs/compare.sh`), including the parts that should not have changed.

**Find the cause before fixing a mark.** Look at the same spot in the colour map, in the coloured model without
relief, and in a render with shadows off. Two fixes were wasted on dark patches that were only the preview light's
shadows. Stop a chain of commands at the first failure, or old pictures pass for new ones.

**Checkpoint:** the export beside the art and the current model. On a yes, keep the old file under a dated name next
to the new one, compare both copies byte for byte, and mark the decision `approved`.

Traps met on the way:

- Exact booleans hang on coplanar faces: join the strands first, then clip once, not strand by strand.
- Clearing cloth, lace or skin colours by colour alone spills onto neighbours: limit each rule to a region.
- An export is in metres: cameras set in figure units miss it. Convert with the numbers in `build.json`.
- `mg judge` frames a quantized export wrongly: judge `<name>-tabletop-png.glb`.

## Turntable: rebuilding from a recording

When the user has a screen recording of the reference model turning through at least one full turn, use it: every
side is real, nothing is invented. The route is `mg turntable <name>` with `characters/<name>/turntable.json`
(`schemas/turntable.schema.json` explains the fields). Worked example: `characters/paladin/turntable.json`.

The character needs `character.json` as well (its `size` sets height and base). Keep the recording out of git, under
`runs/<name>/`, and put its sha256 in the config.

Figure coordinates in the config: y up, the figure faces +z, x towards the image right in the front frame, the whole
figure about 2 units tall. Steps write to `runs/<name>/tt/data/`, logs to `tt/steps/`. Finished steps are skipped, so
an interrupted build resumes: rerun the same command. `--status` lists what is done.

1. **Masks and camera.** Set `video`, `frames` (a little more than one turn), `camera.turn_frames` (count it roughly)
   and `centre_y` (half the frame height). Run `mg turntable <name> --until camera`.
   - `masks.jpg`: thin parts (chains, ears, sword tip) must be inside the outline, the floor shadow outside.
   - The log prints which frames match one turn apart. Fix `turn_frames` if the match sits at the end of its range.
   - `fronts.jpg`: read `front_deg` off the frame where the torso faces the camera.
2. **Hull and views.** `--until views`. A hull IoU under about 0.93 means the camera or the masks are wrong: stop
   there, nothing later repairs it. Look at `v4/sheet.jpg` and `bust4/sheet.jpg`. Check the order (front, left, back,
   right) and that nothing is cut off.
3. **Shape models (heavy).** `--until bust`: two runs of about 16 minutes, 14 GB each, one at a time. Tell the user
   before starting, and check free memory first (Docker may hold a lot; never stop the user's containers).
   The belt-up `bust` run is what gives a real face. A head-only run tore the nose and lips.
4. **Fit and merge.** `--until merge`. Look at `solid.ply` in clay, not in colour, from all sides. Body and bust IoU
   should be about 0.94. Then set the character's own values:
   - `merge.seam`: where the bust takes over, normally chest height; `torso` softens it across the chest.
   - `merge.keep_body`: regions above the seam that must stay with the body (long hair behind, a held book).
   - `merge.hull_parts`: thin hanging parts (chains), taken from the hull. Read their x and z off `hull.ply`.
   - `merge.level` and `floor_y`: feet on one floor.
5. **Low-poly, texture, export.** Set `lowpoly.face.centre` and `export.eyes_px` (eye pixels in the front frame), then
   run without `--until`. `texcheck.jpg` shows footage above, model below. The export run holds the GLB, `sheet.jpg`
   and `compare.html` (recording, old model, new model turning together).

**Checkpoint:** the user approves from `compare.html` before the GLB is delivered.

`--runs runs/<trial>` builds in another folder; `--shapes DIR` takes `shape.glb` and `bust.glb` from an earlier run
instead of running the models. An export becomes `latest`: build trials of a delivered character with `--runs`.

Lessons (sorceress and paladin, 2026-12-16):

- `centre_y` cannot be solved from the tracks; left free, the camera drifts.
- The loop never closes exactly. The angles are stretched evenly; forcing closure inside the solve made a kink (hull
  IoU 0.88 against 0.95).
- A free warp fits the outline better (0.952 against 0.941) and crushes the face and book. Keep the stiff fit.
- Judge shape in clay. Good texture hides bad geometry.
- Estimate the face centre from the eye pixels, not from the middle of the head: the fringe pulls it off.
- Old art does not line up with the recording's pose: take texture from the frames only.
- `export.centre: "torso"` (the default) puts the body over the base centre; the midpoint of the feet looks off-centre
  in a wide stance.
- Parts the recording's frame cuts off (hems, soles) are filled in. Tell the user which.
- The scripts are for a grey or dark plain background and a camera that only orbits.

Lessons (orc, 2026-12-17: two axes held wide, scenic base in frame):

- A sculpted base in the footage drags the hull IoU down (its dark rim drops out of the side masks). Judge the
  hull above the base before blaming the camera: the orc scored 0.76 whole and 0.958 above the base.
- Wide props make the belt-up `bust` views as wide as the whole figure, so the face gains nothing. Set
  `bust.view_half_x` (figure units around the axis) to keep head and shoulders; the bust fit then keeps the body's
  geometry outside that box, and `merge.keep_body` planes keep the props (|x| beyond the box) with the body.
- `merge.feet` removes a scenic base: below `below` only the boot footprint ellipses stay; below `ref` each boot
  is its own outline at `ref` extruded down (base flanges go, gouges fill). Read the ellipses off horizontal
  sections of `body.ply`, at the ankle and just above the base.
- Settings copied from the paladin are in figure units: a figure that is smaller in frame (the orc was 1.3 units
  tall, the paladin 2.1) needs the face, head and weight regions scaled down.
- Check `foot_max_radius_mm` in `build.json`: a wide stance can overhang the base (the orc moved to 32 mm).

Lessons (zombie, 2026-12-17: rock slab beside a foot, feet at two heights):

- A scenic prop that rises above `merge.feet.below` (a rock slab to the knee) is removed with `merge.feet.cut`:
  tilted ellipse columns `[x, z, rx, rz, angle_deg, y0, y1]`. Read them off horizontal sections of `body.ply`.
- A foot standing on a mound higher than the other foot: put the mound inside that foot's `keep` ellipse and
  set `ref` just above the lower sole. The mound becomes a small stepping stone, and the leg is not stretched.
- The hull IoU with the base in frame was 0.897; above the base (`y > -0.45`) it was 0.950.
- Better still, ask whether to keep the recording's base. `merge.scenic_base` keeps the sculpted top above the rim
  and puts it on a clean synthetic rim, because the black rim drops out of the masks. The export then scales by the
  base diameter and adds no base of its own. The user chose this for the zombie: on a flat cut, uneven ground left
  the feet looking wrong.
- Timed with `mg clock`: masks 3 min, camera 1.5 min, hull 5.5 min, the two shape runs 38 min, fits 6 min,
  merge, texture and export about 2 min.

Lessons (zombie-pair, 2026-12-17: two unpainted sculpts on one turntable, paint and base from the zombie):

- **Grey sculpts.** The camera solve starts tracks on coloured pixels; on an unpainted model it finds none. Set
  `camera.features: "background"` (tracks start where the frame differs from `bg.png`). Median error 1.08 px.
- **Several figures.** Make one shared character (here `zombie-pair`) for masks, camera and a hull with
  `hull.keep: "all"` and a box round both. Then one character per figure with `figure.from` (the shared one),
  `figure.piece` (x, z of its hull piece in the shared coordinates) and `figure.offset` (that point turned by
  `front_deg`: `off = R(front_deg) @ piece`, with R as in `ttlib.project`). Its masks are the shared masks inside its
  piece's outline; where the other figure stands in front its pixels stay in, so the hull is too big there, never cut.
  Per-figure hull IoU about 0.93, minimum about 0.83 in the overlapping frames: expected.
- Leave the hidden side out of the shape model: `shape.views` / `bust.views` (a subset of front, left, back, right).
- Object Capture on the same frames found both figures and all 115 poses but came out blobby (no faces, hands or
  rags) at this resolution: use it only for the layout, not the shape.
- **Base from another character.** `runs/zombie-pair/base/make_base.py` lifts a run's scenic base into `base.npz`
  (heights on a grid with the old feet filled in, the rock's true top kept, coloured surface points).
  `merge.base` (`npz`, `scale`, `rot_deg`, `at`, `dy`) joins it under the figure, `scenic_base` makes the rim.
  `place.py` searches rotation and offset for even ground under both soles with the rock clear of them.
  A height map cannot overhang: the rock's sides show faint vertical ridges.
- **Paint from another figure.** The `paint` step (`paint.py`) keeps the footage only as shading: brightness ranked
  within each region picks a colour from that region's colours on the source figure (`palette.npz`), mixed with a
  two-octave noise (`mottle`, `mottle_scale`), soft `blotches`, `shade` for recesses, `edge_wobble` for ragged
  hems. Regions are ellipsoids and boxes read off a gridded render of `solid.ply`; first match wins. Base texels
  take the nearest source base colour. Judge it side by side with the source model under the same light: on
  the paintcheck render alone the first passes looked fine and were far too flat.
- The palette and base files are in the paint and merge keys: editing them reruns those steps.
- Editing `ttlib.py` or `common.py` while a shape run is going changes every key: rekey finished steps whose
  output the edit cannot change, or the 16 minute runs repeat.

Lessons (zombie-d, 2026-12-18: a painted model with no base, set on the zombie's base):

- `paint.keep_figure: true` keeps the footage texture on the figure and colours only the borrowed base
  (`merge.base`); `regions` can be empty. Scale the base to the stance: sole radius over 0.36 gives `merge.base.scale`.
- `paint.grey` (with `keep_figure`) repaints cloth grey: `shapes` where dark texels are cloth, `always` where every
  texel is, `keep` for belt, hair, bare chest; `smooth` averages brightness over neighbours so dirt on skin stays skin.
- `place.py` does not keep the rock behind the figure: filter its results by the rock's z.

Rendered turntable instead of a recording (deepwood-scout, 2026-12-17: a Hero Forge character):

- When the model lives in a web viewer, render it yourself rather than recording the screen. Hero Forge is
  three.js: walk `HF.summonCircle` up to the Scene, wrap `onBeforeRender` on any mesh to catch the renderer and
  camera, drag the view once. Then hide the environment except the lights, clear `camera.view` (they zoom with a
  view offset), `renderer.setSize(1600, 1600, false)`, place the camera on an orbit round a fixed look-at point,
  render and `toDataURL` in the same task. Orbit the camera: setting the character's rotation does not move its
  skinned body. Chrome blocks posting to localhost from the page, so the PNGs go out as one zip download (ask
  the user first).
- `turntable.json` then has `renders` in place of `video`: folder, file pattern with `{az}`, `step_deg`,
  `fov_deg`, `elev_deg`, `dist`, background colour and one sha256 over the files (`mg.turntable.renders_sha`).
  `renders.py` writes the frames, masks (difference from the flat background, with enclosed gaps of exactly that
  colour removed) and `calib.npz` straight from the camera numbers. `frames` is 0..n-1, step 1;
  `camera.front_deg` is read off `fronts.jpg` as usual.
- Use `hull.rank` 1 or 2 with exact masks (the default 5 is slack for noisy footage). Hull IoU was 0.984.
- Only one elevation goes in: the camera model has a single `e`. Keep other rings for checking.
- The region under a base is never carved when every view looks down: the hull runs to the bottom of its box
  there. `merge.floor_y` and `scenic_base` cut it off.

Lessons (scholar, 2026-12-18: a dark trident held out beside a cloaked figure, dark background):

- isnet dropped the dark trident in the back views, and the background-difference rescue only looks within 25 px
  of the isnet mask, so the trident was carved out of the hull (IoU 0.923, the body itself fine). Find such gaps by
  rendering the hull against the masks for the worst frames. `frames.grow_above` (an image row above the floor
  shadow) lets background-difference pixels (df > 12; background noise was 2-6) that touch the mask join it: hull
  IoU 0.949, trident in every frame.
- `size.height_mm` scales the overall height. A prop above the head (trident tip) shrinks the figure: set height_mm
  to 32 x (top - floor) / (crown - floor) for 32 mm feet-to-crown (36.3 mm here).
- A prop inside the bust views pulls the bust IoU down (0.89); the face was still good in clay.

## Draft mode: faster turntable builds, lower quality (depth-horror, reaver, 2026-12-18)

**Only when the user asks for it.** The full pipeline above is the default; never switch to draft on your own.

| | Normal (default) | Draft | Draft, no bust |
|---|---|---|---|
| shape model | mv, 30 steps | `preset: "mv-turbo"`, `steps: 8` | same as Draft |
| `octree` | 256 | 192 | 192 |
| `bust` run | yes, mv | yes, same turbo settings as `shape` | no `bust` key |
| `hull.h` | 0.0045 | 0.006 | 0.006 |
| `fit.iters` | 1800 | 900 | 900 |
| `frames.step` | 3 | 6 | 6 |
| active time | about 56 min (zombie-d) | about 17 min (reaver 002) | about 12 min (reaver 001) |

"Draft" means the middle column. Use "Draft, no bust" only when the user says so: the face is softer and long hair
comes out as a lumpy mass with holes; the bust run fixes both for about 5 minutes. Draft is only `turntable.json`
values; everything else (front angle, merge box, face centre, eyes, clay look, export checks) is done as in a full
build. Skip no look.

- Turbo weights download once (`tencent/Hunyuan3D-2mv`, folder `hunyuan3d-dit-v2-mv-turbo`, fp16 safetensors only,
  4.6 GB; do not also take the `.ckpt`). FlashVDM (the turbo decoder) is not used: it needs another download and
  decoding is about 1.4 min at octree 192.
- Turbo at 8 steps: diffusion 1:42 (12.8 s a step, no guidance pass) plus decoding 1:25, so about 4.7 min a run against
  about 16.5 min. In clay the reaver showed no loss against full builds.
- Without turbo, octree 192 alone does not speed up the shape step: the 30 diffusion steps (about 13 min) are the cost
  (depth-horror: 27 min with no bust, shape 1004 s).
- **Adding the bust after a no-bust build** (to compare): the `bust` key is in the views step's key, so `shape` and
  `fit` would rerun. Hash `v4/*.png`, back up `tt/steps/*.json`, rerun `--until views` (2 s), check the body views are
  byte-identical, then set `shape.json` and `fit.json` `key` to `Turntable(Character(name)).key(step)` (note the old
  key in the record). Only the bust, its fit and merge onward run.
- The bust needs `bust.view_cut_y`, `bust.view_half_x`, `fit.bust_from_y` and `merge.seam` as in a full build
  (reaver: 0.2, 0.32, 0.27, seam y 0.35).

Lessons (abyssal, 2026-12-18: Draft with the bust on a hunched gnome, head low and off the axis, tentacle arch):

- A head off the turn axis: `bust.view_centre` [x, z] moves the bust box (views and bust fit). Read the head off
  the hull's front projection (front-most block).
- A narrow head box that cuts through a prop (the tentacle) made the bust model build a large flat wall at the
  cut, and the merged head broke. `bust.view_feather_px` (fading the side cuts) did not stop it. What worked: no
  side cut at all (drop `view_half_x`), the whole upper figure above `view_cut_y`, cut below the beard. Bust IoU
  0.963, but the face gained little over the body run in clay: the head is small in that box.
- The front frame is `nearest(0)` among the sampled frames (every `frames.step`-th): measure `eyes_px` there,
  not on a frame read off `fronts.jpg` (6 frames is about 4.6 degrees here).
- Holes in a thin sheet that lies on the head (the hat brim over an eye) can come from the merge, not the shape
  model: compare `bustfit.ply` with `solid.ply` in clay close up. `merge.inflate` (centre, r, by 0.004) thickens
  the sheet there and closed them; `merge.close` did nothing. Merge onward is about 2 minutes, no shape runs.
- Changing the bust views rekeys views, so shape and fit show as to do: hash `v4/*.png` before and after
  (unchanged here) and rekey them as above.

Worked examples: `characters/reaver` (Draft; export 001 is the no-bust version, 002 has the bust and was approved) and
`characters/depth-horror` (the first trial: no bust, normal model, 27 min).

## Extra views: side and three-quarter images (sorceress, 2026-12-16)

`stages.head.views` paints more reference views after the front close-up and blends each in, in order, only on
the surfaces facing it (`nv`, measured along `nv_az`, default `yaw`) and inside a `sphere` (cx,cy,cz,r[,fade] in
glTF units). Each view crops `ref` to `rect` (the same part of the figure as the model cut, seen from that view),
optionally cuts a smaller part of the model (`cut_rect`, front-art pixels), and paints it from `yaw` (inference,
or `cache`). Cut the image out first: `annotate/cutout.py <image> refs side-a runs/<name>/cutout` (hunyuan python)
writes `refs/side-a-src.png`. `unpink` clears saturated magenta (magic effects) from the crop.

- Finding the yaw: `geometry/fit_view.py` fits azimuth/elevation from landmarks (front names, plus `front_extra`
  points lifted onto the mesh, `points3d` for points found on the mesh directly, `scale` from a fit of the same
  image). Check it on the front image first (it must give az 0). On the sorceress it worked for a near-profile
  head (81) but not for a three-quarter head: the generated face is flat, so a turned head and a foreshortened
  front fit equally well (see `rms_by_az`). Ears in the art were higher and longer than the mesh's. When the fit
  cannot decide, estimate by eye and judge the result.
- Art views are often a different pose (the sorceress's side-a head is turned further than its torso): fit and
  paint the head and the chest as separate views.
- Painting a side view over the whole head put hair-coloured blotches on the temple and jaw. Limited to a
  cheek/jaw sphere (r 0.10) with `nv` 0.8-1.0 it scored blind 8 vs 7. Expect a small gain, not a fix; side renders
  of the exact same pose (camera moved, nothing else) are the input that would allow whole-face views.
- Hidden parts give nothing: her hands cover the chest in side-b, so that side has no chest view.

## One figure in many poses (2026-12-23)

**When the user has a model standing in an A- or T-pose and wants it recoloured or in other poses.** Prepare the
figure once: cut into pieces, joints measured, colour stored on the A-pose. Each pose then only moves the pieces, so
poses and palettes combine freely.

**What is proven and what is not.** It ran on one figure in one palette: two poses on foot, each with its own weapon,
and one on a galloping horse. A second palette and a second figure have not been tried. The scripts are not in the
repo: `runs/*/fig/README.md` (sculpt) and `runs/*/paint/README.md` (colour and export) list them in order. They hold
numbers read off that figure: copy them into the new run folder and replace the numbers, never edit them there.

No image or shape model runs in it. The longest computation, the surface from the capture, took about 4 minutes.

| Part | Working time |
|---|---|
| palette, and every pose on a plain body | 36 min |
| capture, pieces and joints, first pose in clay | 94 min |
| second pose in clay, with its own weapon | 19 min |
| mounted pose in clay, with the horse captured too | 60 min |
| colour, light and export of all three | 48 min |
| giving the horse the rider's light, and the light check | 31 min |

### 1. Choose the baseline

- Arms clear of the body, legs apart, empty hands, and a licence that allows changes (CC0 here).
- **Look for what the A-pose hides and what cannot bend.** Hard plates carry over as they are. Long hair, skirt and
  hanging panels, hands, collar, upper back and ankles had to be rebuilt. Tied-up hair and little cloth should save
  much of that work (not tried yet).
- Ask what to take from each pose reference: the pose only, or also its weapon, cape or helmet.

### 2. Every pose on a plain body first

Before any capture, put a plain body with the figure's own limb lengths and heel height into every pose. A stand-in
horse and simple weapons are enough.

- Mark the joints on eight views of the reference, 45 degrees apart, and one from above. Solve them in 3D with one
  shared camera.
- Take over the direction of each limb, not its position. Put both feet on the floor and close the hands round the
  grip.
- **The reference is a guide.** Work out what each joint has to do: the sword arm copied exactly would have twisted
  the forearm by about 143 degrees, so the elbow came down by 20 (106 now). Where a robe hides the hips, choose the
  stance and tell the user.
- Measure the footprint: the wide stances (20 to 22 mm across) went onto 32 mm bases instead of 25.

**Checkpoint:** the palette ("Palette before models"), and each pose beside its reference from the same camera.

### 3. Capture and take apart, once

- The free web viewer's own frames were enough (see "Rendered turntable instead of a recording"): rings about level,
  40 degrees above and 25 below, and a closer one round the head, 224 frames in all. Use the grey view for the shape,
  the unlit colour view for the paint and the metal view for the materials. `runs/*/capture/capture-steps.js` has the
  browser steps. If the user has the model file, start from that instead (not tried).
- Draw a frame counter and known colour patches into every frame. Chrome writes BT.709 and OpenCV reads BT.601: undo
  that exactly, and check it on the patches.
- Bend the outline hull until its renders match every frame.
- Cut the surface into one piece per plate: strokes on each plate that grow until a crease or another material stops
  them.
- Fit a plain jointed body (CC0) inside the figure in its A-pose. It gives the joints and limb lengths, and replaces
  the bare skin and the hands.

### 4. First pose in clay

- Plates move rigidly with their bone, skin bends. Then turn hip plates and gauntlets until they clear their
  neighbours.
- **The weapon on its own**, traced from the reference flattened along the weapon's axis, with a grip made for this
  figure's hand. Slim parts read better about 10 % thicker.
- **Cloth** is draped over the legs while they move: the skirt first, then the hanging panels.
- **Hair** is separate closed locks laid on the armour. Bending the captured hair made lumps, and draped sheets of
  hair slid off.
- Join everything into one closed solid and keep the piece's number for every point: the paint needs it.
- Check: closed, one piece, centre of mass over the feet, hands touching the grip.

**Checkpoint:** the clay all round, close up and from the game camera, beside the reference.

### 5. More poses

New per pose: the pose file, the weapon, the drape, the placing of the plates and the hair. Put every change behind
the new pose's name, then rerun an approved pose: it must give the identical file.

On a mount:

- Capture it without a rider, the same way. Solve the seat, knees and shoes against its real surface: the legs opened
  by up to 9 degrees.
- Take off its captured reins and stirrups and build new ones for this rider: the reins hung to nobody's hand, and the
  stirrups were too small for the shoes.
- Hair and cloth follow the movement: hair hanging straight looked still beside a flying mane.
- Join rider, mount, weapon and tack with an exact union in Blender. Level the hooves before the export. If the rider
  looks aside, give the facing check in `verify_glb.py` the mount's eyes.

**Checkpoint:** each new pose in clay.

### 6. Colour on the A-pose

- Every texel knows its piece and its place on the A-pose, and takes the captured colour from there. One set of rules
  paints every pose. Each colour is a ramp (shadow, main, light) from the approved palette, so another palette means
  other ramps.
- **Limit each rule to a piece and a region.** Rules on colour alone spilled every time.
- **Paint small features by position.** Stones, circlet and ears were blurred or misread in the capture and came out
  speckled. Fit their outlines once on the A-pose, left and right together, and paint inside them.
- Paint a dark under-suit into the gaps that open at knees and ankles.
- **Captured colour brings its own light, the mount's too.** Use it only to tell materials apart and for the fine
  drawing. Shadow and light come from the ramps and one light from above, worked out on the posed sculpt. Then run the
  light examination ("One light").
- Export with `mg/scripts/turntable/bake.py`, `mg/scripts/blender/tabletop_build.py` (`--centre ground`),
  `mg/scripts/texture/glb_shrink.py` and `mg/scripts/verify/verify_glb.py`. Then "Look before you show".

**Checkpoint:** all finished poses side by side.

Lessons:

- Plain body, then clay, then colour, each with a yes: no approved sculpt had to be redone.
- **A new check must first fail on a model you know is bad.** The first versions of the light check passed the faulty
  rider.
- Keep pymeshlab and torch in separate processes.
- One statement per line in build scripts: a comment dropped into a packed line cut off the rest of it and broke three
  builds.

## Lessons from the lich-king (first character from scratch, 2026-12-14)

- Painted key art with a background: `mg cutout` with `isnet-general-use` was clean round crown, sword and cape;
  feet buried in snow give a soft bottom edge and ragged shards on the cape hem.
- A closed helm has no skin face: projection carries only a faint glow; the head close-up paint gave a stronger,
  more even glow (blind-ish 6 vs 5) but neither gives two clean eyes.
- `cleanup` has only smooth and hair settings: crown spikes fused by the shape model, a thin torn cape shell and a
  very dark paint are not cleanup problems. Report them rather than spending passes.

## Lessons from the paladin (check these, do not rediscover them)

- The paint model loses faces it sees small: give it the head alone (`head` stage) and keep only triangles facing
  its reference camera; it invents faces on the opposite views.
- Generated meshes come unwelded with voxel stair-steps: `cleanup.smooth` welds and smooths. Blocky shading is
  geometry; check with `--flat` before repainting anything.
- Never feather or blur weights in UV space: small UV islands pick up their neighbours. `hair_fix` feathers in 3D.
- Colours written into 8-bit images are sRGB. Choose them in linear light only if you encode them.
- Blender Decimate protects a vertex group only with `invert_vertex_group` (handled in `tabletop_build.py`).
- A shadow in the art projected onto a longer model jaw becomes a dark band on the chin: `project.face.stretch`.

## Files

| File | Who writes it |
|---|---|
| `characters/<name>/refs/*` | the user (copied unchanged) |
| `characters/<name>/brief.md`, `character.json`, `turntable.json`, `base.json`, `decisions.jsonl` | you |
| `runs/<name>/<stage>/<NNN>-<key>/` | mg (run.json: config, input and output hashes, timings) |
| `runs/<name>/tt/` | mg turntable |
| `runs/<name>/turntable/<name>-turntable.mp4` | mg spin (with `--out`) |
| `runs/<name>/base-preview/`, `runs/<name>/base/` | mg base |
| `runs/<name>/judge/*/critique.json`, `runs/<name>/compare/*/scores.json` | you |
