# Printing: one master, a screen build and a print build (2026-12-29)

What a 32 mm figure needs before it goes to a resin printer, learned on one figure in two poses.
**Nothing here has been printed, sliced or sent to a print service yet.**
The thin-wall limits come from published minimums, not from a print.

## The two builds

| | Tabletop | Print |
|---|---|---|
| Triangles | 40,000 at most | about 4.8 million, never reduced for the one-colour file |
| Detail | colour and relief map | real depth, or it is gone |
| Hair | fine strands | locks at least 0.36 mm where they hang free |
| Heels | as sculpted (0.16 to 0.24 mm) | a post inside each, 0.62 mm |
| Base | scenic | plain, 3 mm thick, soles sunk 0.15 mm |
| Dark outlines | painted | only on a colour print |

Make both from one painted master. Decide what only the print gets, and keep it out of the Tabletop file.

## Order

1. **Get the look approved on the Tabletop build.** Print files take minutes and are wasted on every change.
2. **Print-only changes:** thicker heels, stouter hair, a plain base.
3. **Join everything into one solid** (exact union in Blender) and write the STL in mm, z up, base on z = 0.
4. `uv run mg print check <file.stl> --base 3`. Closed, one body, balanced, and where it is thin.
   `--fix` parts edges where the solid touches itself. It does not fill holes.
5. **Colour print:** `uv run mg print colour <file.stl> <painted.npz> --slim 800000 --base 3` writes a 3MF and an OBJ zip,
   reads both back and compares them. `--slim` needs `uv sync --group print`.
6. **Look at it**, painted and in bare grey, from all sides. Reopen the finished file, not the one it was made from.
7. Not done yet, and needed before paying for a print: a slicer preview with supports, and a test print.

`painted.npz` holds `v`, `f` and `col` (linear RGB per point) in the STL's own place.
Make it from the same master as the STL, after the same scaling and pose.

## Numbers (32 mm figure)

| | Gentle | Sword pose |
|---|---|---|
| Size with base | 28.7 x 25 x 36.1 mm | 32 x 32 x 45.2 mm |
| Triangles, STL / colour | 4,826,848 / 1,304,346 | 4,807,930 / 1,338,594 |
| Under 0.4 mm / under 0.3 mm | 9.2% / 2.2% | 8.0% / 2.3% |
| Centre of mass inside the feet by | 1.61 mm | 1.27 mm |

- About half of the thin surface is the skirt at 0.39 mm, just under the limit: thicken the cloth a little next time.
- The weakest place is the sword grip, 0.55 mm by design. In the gentle pose a 19 mm blade hangs from it.
- Swords want about 1.5 mm by the sources; ours are far below that. Expect breakage until a test print says otherwise.

## Lessons

- **Measure the finished file.** Heels were measured on the resting foot and reported as 0.35 mm; in the file they were
  0.16 to 0.24. Balance measured before the thicker heels came out 0.26 mm off.
- **A file check does not see colour.** One build came out black and passed everything. `mg print colour` stops on it.
- **One colour per triangle needs small triangles at the borders.** A flat blade with large ones had a jagged edge glow.
- **Read the STL as the slicer does.** Corners with equal numbers become one point, and two parts that touch along an
  edge become a bad edge that the 3D program never showed.
- **Small faces need exaggeration.** Shrunk to 32 mm, a 75 mm bust's eyes and lips nearly vanished (simulated). Carving moved
  by at most 0.11 mm out and 0.18 mm in: eyes 16 to 20% larger, thick upper lids, a brow ridge, a deeper lip line. Eyes
  42% taller looked surprised.
- **Paint decides whether a face looks right.** Hand-made face paint changed the colours by 20 (mean Lab distance), the
  harder carving by 3. Carrying the bust's own colours over fixed the face.
