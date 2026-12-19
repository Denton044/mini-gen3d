# abyssal

Source: screen recording of a painted model turning (2026-12-18, 736x698, 56.4 fps, 757 frames, about 1.6 turns;
one turn about 480 frames). No base, plain dark background.

Hunched gnome-like creature: tall red pointed hat, white beard, glowing red eyes, pointed ears, ragged green-brown
rags, bare clawed hands held forward, boots; a large purple tentacle with pink suckers rises from the back and loops
up beside the head and down to the floor.

Intent (user, 2026-12-18): "include the bust pass in the fast draft mode". **Draft** (middle column of the skill's
table): mv-turbo 8 steps for both shape and bust, octree 192, hull h 0.006, fit iters 900, every 6th frame.
Proposed, not confirmed: 32 mm tall, 25 mm base; texture from the footage; plain base.

Build (2026-12-18): Draft with the turbo bust. Front at 300 deg (frame 192). Hull IoU 0.966, body IoU 0.959,
bust IoU 0.963 (wide box: whole upper figure above y -0.22; a head-only box cut the tentacle and the model built a
flat wall). Export 001: the figure reads well; the face is soft in clay and the face texture doubles slightly up
close (draft geometry). Awaiting the user's approval from compare.html.

Full build (2026-12-18, after the user rejected Draft export 001: the face looked distorted). Normal column: mv 30
steps for shape and bust, octree 256, hull h 0.0045, fit iters 1800, every 3rd frame. Built in `runs/abyssal-full`
(the Draft stays in `runs/abyssal/tt`). Camera median error 0.93 px, hull IoU 0.973 (min 0.954), body IoU 0.959,
bust IoU 0.964. Front still frame 192, eyes unchanged. In clay the face now has eye sockets, a nose and an open
mouth (the Draft had a ragged lump); the hat brim edge still has small holes. Texture: the doubled nose and mouth
are gone and the eye on the open side is clean; the eye under the hat brim is still split by a torn flap, and
cracks remain along the brim. Export `runs/abyssal-full/export/001-turntable-b5351d7a0b`. Comparison sheets and the
clay scripts: `runs/abyssal-full/peek/`. Awaiting the user's approval from compare.html.

Pass 2 (2026-12-19, user asked for one more pass on the brim-side eye). Cause: the bust fit's hat brim is a thin
sheet lying on the head, closed in `bustfit.ply`, and the merge grid punched holes in it over the eye (20 403 of
401 464 bust surface samples above y 0 were more than 0.005 from `solid.ply`; one cluster at (-0.22, 0.25, 0.38)).
`merge.close` (ball 0.009) changed nothing. New option `merge.inflate` (moves the surface out by `by` inside a
sphere): centre [-0.23, 0.25, 0.38], r 0.14, by 0.004. In clay the holes over the eye are closed, face features
intact; two small holes remain lower on the brim towards the ear. Texture: the brim-side eye is one eye again, no
torn flaps; a thin crack line (the brim edge) still crosses its outer corner. No shape runs were needed. Built in
`runs/abyssal-full-p2` (a copy of `runs/abyssal-full`), export `002-turntable-c2669f5cd2`. Awaiting approval.

Pass 3 (2026-12-19, user's screenshot: defect in the brim-side eye of export 002 seen from the figure's right).
From that side the bust's brim hangs over the eye as a loose flap with a pocket behind it: the eye was a red band in
a slot with holes at the brim edge. The body run's head has a clean brim. Trial: `merge.seam.y` 2.0 (the body
model everywhere, the bust unused), no `merge.inflate`. The brim-side eye is one clean oval from the side and the
front, the brim has no holes. Cost: a coarser face in clay (broader nose and cheeks, shallower eye sockets), a
faint crease from the brim edge across the brow, and a slight smear above the other eye in the three-quarter
view. Built in `runs/abyssal-full-p3`, export `003-turntable-67b5153d9a`. The pass 2 config is kept at
`runs/abyssal-full-p3/peek/turntable.p2.json`. Awaiting approval.

**Approved** (user, 2026-12-19): pass 3, export 003 (the body model's head). Copied to
`runs/abyssal/export/003-turntable-67b5153d9a`, which `latest` now points at; the build data stays in
`runs/abyssal-full-p3`. The rejected Draft export 001 is kept beside it. Size (32 mm, 25 mm base) was not discussed.
