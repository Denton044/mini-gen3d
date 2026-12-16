# sorceress, brief

**Reference:** three character renders supplied by the user (screenshots, copied unchanged, hashes in
`refs/SOURCES.sha256`):
- `refs/ref-front.png` (604x809): straight front view. Used as the front.
- `refs/ref-back.png` (676x813): straight back view, same pose (feet slightly closer). Used as the back.
- `refs/ref-34.png` (754x812): three-quarter view, slightly different pose. Not used by the pipeline (it takes
  front + back only); kept as a reference for judging side and three-quarter views.
All three are dark grey studio backgrounds with soft floor shadows.

**Shape cut-outs:** `mg cutout` with `isnet-general-use`: `refs/front.png`, `refs/back.png` (1024x1024 RGBA,
5% margin). Both are clean: the tendrils, claws, bell sleeves and heels survived and no background is left.

**Must survive into the miniature:**
- Wide planted stance, both arms out to the sides with the elbows bent and the hands raised, open and clawed.
- Snarling face with the mouth wide open, angry brows, long swept-back elf ears.
- Long straight black hair down past the shoulder blades (the back view shows it clearly).
- Off-the-shoulder dark purple gown: fitted bodice with a sweetheart neckline, a choker with a pendant, bell sleeves.
- Skirt as a long front panel and back panel with slits to the hip on both sides, so the legs show.
- Thigh-high dark stockings with frilled tops, heeled ankle boots, wrist gloves with claws.
- Brown belt with a round gem buckle, plus a second slanted strap.
- Magenta magic tendrils curling above both shoulders: the biggest risk. They float free of the body in the art,
  so the shape model may drop them, fuse them into a blob or leave loose pieces. Judged as their own item.
- Palette: dark purple cloth, pale skin, black hair, brown leather, gold trim, glowing magenta.

**Target:** proposed, unconfirmed: 28 mm tall on a 32 mm base, to match the blood-elves army (spear-a is 27.8 mm
on 32 mm) and fit the wide stance and the tendrils. The pipeline's pilot default is 32 mm on 25 mm.

**Source measurements:**
- Figure bounding box in the front source: 464 x 755 px (x 96-559, y 23-777); back source: 455 x 779 px.
- Eye centres in the front source are about (324, 95) and (356, 95): spacing about 32 px in the source, about 39 px
  in `front.png` and about 20 px once the paint model sees the figure at 512 px. That is the borderline, so the
  close-up head paint is planned (`stages.head` on).
- The face is skin and fully visible, so the eye corners, nose, mouth corners, lower lip and chin can be annotated.
  The mouth is wide open, which may confuse the mouth-corner landmarks and the head paint.

**Back view:** a real back image exists, so the back should not be invented, unlike paladin-front and the lich-king.
