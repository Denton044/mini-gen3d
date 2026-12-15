# lich-king, brief

**Reference:** one painted key-art image, `refs/front-src.webp` (1000x1275, user's file `~/Documents/LK.webp`,
copied unchanged; `front-src.png` is a lossless PNG conversion for projection). Three-quarter front view, not
straight on; full snow and sky background. No back or side view.

**Shape cut-out:** `refs/front.png` (1024x1024 RGBA) made with rembg `isnet-general-use` from the hunyuan3d-mlx
venv, cropped to the figure (alpha > 128) and centred with a 5% margin. u2net gave a near-identical mask.
Known cut-out weaknesses: the boots sink into snow and the bottom edge is soft snow mist; the cape's trailing
lower-right edge is wispy.

**Must survive into the miniature:**
- Tall spiked crown/helm, the tallest point of the silhouette.
- Shadowed face under the helm with two glowing blue eyes (no visible skin face).
- Massive pauldrons and the skull ornaments: shoulders, belt buckle, knee/greave, bracer.
- The runeblade held low across the body, point down to the right, with its glowing blue edge.
- Heavy cape sweeping down and out to the figure's left (image right) to the ground.
- Fur-wrapped legs, wide planted stance.
- Palette: dark steel blue-black armour, frosted highlights, ice-blue glow.

**Target:** 32 mm tall on a 25 mm base (pilot default, no army slot known). The cape and wide stance may need a
larger base (32 mm or oval): unconfirmed.

**Source measurements:**
- Figure bounding box in the source: 894 x 1027 px (x 36-929, y 129-1155).
- Glowing eye centres (272, 273) and (305, 274) after annotation: spacing 33 px in the source, about 16 px once the
  figure is scaled to 512 px for the paint model. Below 20 px, so the close-up head paint is needed.
- There is no skin face: nose, mouth and chin are hidden in shadow and will be marked `"hidden"`. Landmarks
  available: the two eyes, the helm brow and the helm/crown outline.

**Front-only:** the back will be invented by the shape and paint models (see SKILL.md "Front-only characters").
On the paladin the invented back lost hair and robe; here the back is mostly cape, which may hide the problem or
come out wrong. Rear views will be judged for plausibility only.
