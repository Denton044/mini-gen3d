# Deepwood Scout, brief

**Reference:** the user's Hero Forge character "Deepwood Scout" (heroforge.com/load_config=522925923), rendered
straight from Hero Forge's three.js viewer on 2026-12-17: 44 images at 1600 x 1600 on flat grey (#808080), no
environment, fixed lights, camera orbiting. `runs/deepwood-scout/renders/` (out of git; also in army-miniatures
`blood-elves/ref/deepwood-scout/`). The build uses the 24-image ring at 10 degrees elevation (every 15 degrees);
the 35-degree ring and head close-ups are for checking. `refs/front.png` is ring10_az000. Every side is real;
nothing is invented.

**Must survive into the miniature:**
- the face: green eyes, parted lips, pointed elf ears;
- blonde hair blown sideways across the face and out to her right in long strands;
- the green hooded cloak billowing wide behind her, darker red-brown lining;
- dark leather corset armour with bronze trim, pauldron with a rivet, white long gloves, green skirt, belt;
- the quiver of arrows at her hip, the bow held point-down at her left side with a thin string;
- the pose: left foot on the ground, right foot raised on a tree stump;
- the scenic base: moss, red spotted mushrooms, pine cones, the stump, a gold Greek-key rim.

**Base:** the renders' own scenic base is kept (`merge.scenic_base`): the stump carries her raised foot, so the
figure cannot stand on a plain base. The rim is rebuilt as a clean cylinder; its pattern comes from the texture.

**Target:** one textured, static digital miniature for Tabletop at Hero Forge's own scale (proposed): 25 mm base,
about 34 mm to the top of the hood. At most 40,000 triangles. Printing and rigging are out of scope.

**Likely weak spots:** bowstring and the thinnest hair strands (a pixel or two at the model's resolution), the
cloak's thin edge, the gaps between the cloak and the body.

**Timing:** `mg clock deepwood-scout report`.
