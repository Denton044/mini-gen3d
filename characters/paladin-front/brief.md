# paladin-front: front-only control test

**Question:** what does the pipeline lose when the user gives only a front image?

Same character, front art, 2D annotations (already verified on the paladin) and seed as `paladin`, but:

- no back image: shape generation sees the front only, no back camera fit, no rear-hair projection;
- no derived overrides: every derived value comes from `derive.py`, as it would for a new character;
- no inference caches: shape, paint and head paint run through `mg run` (first test of that path);
- no jaw stretch (it was tuned to the two-view mesh).

The back of the figure is invented by the shape and paint models. Rear views are judged for plausibility and
consistency with the front, then against the paladin's real back art, which only this control test has.

Not tested here: intake and annotation (the annotations are reused).
