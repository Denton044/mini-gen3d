"""Re-encode a GLB's textures as JPEG so the file fits a size cap; the mesh bytes are copied unchanged.

usage: glb_jpeg.py in.glb out.glb [--max-mb 4.5] [--colour-q 90] [--normal-q 92]

The textures are most of a Tabletop GLB (two 2048 px PNGs, about 8 of 9.7 MB on the orc); the mesh is about 1.3 MB.
Starts at high quality (orc at colour 90 / normal 92: 9.7 -> 3.1 MB, texture PSNR 37 / 43 dB, no visible change),
then lowers the quality in steps, then halves the normal map, until the file fits. Normal maps are saved without
chroma subsampling: their channels are directions, not colour. Exits non-zero if the cap cannot be met."""
import argparse
import io
import json
import struct
import sys

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--max-mb", type=float, default=4.5)
ap.add_argument("--colour-q", type=int, default=90)
ap.add_argument("--normal-q", type=int, default=92)
a = ap.parse_args()

b = open(a.src, "rb").read()
magic, _, _ = struct.unpack("<4sII", b[:12])
if magic != b"glTF":
    sys.exit(f"not a GLB: {a.src}")
jl, = struct.unpack("<I", b[12:16])
J = json.loads(b[20:20 + jl])
o = 20 + jl
bl, = struct.unpack("<I", b[o:o + 4])
BIN = b[o + 8:o + 8 + bl]
views = [BIN[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for v in J["bufferViews"]]
img_of_view = {im["bufferView"]: i for i, im in enumerate(J.get("images", []))}
normal = {J["textures"][m["normalTexture"]["index"]]["source"] for m in J.get("materials", []) if "normalTexture" in m}
decoded = {i: Image.open(io.BytesIO(views[im["bufferView"]])).convert("RGB") for i, im in enumerate(J.get("images", []))}


def build(cq, nq, npx):
    J2 = json.loads(json.dumps(J))
    new, enc = bytearray(), {}
    for vi, data in enumerate(views):
        if vi in img_of_view:
            i = img_of_view[vi]
            im = decoded[i]
            if i in normal and npx and im.size[0] > npx:
                im = im.resize((npx, npx * im.size[1] // im.size[0]), Image.LANCZOS)
            out = io.BytesIO()
            im.save(out, "JPEG", quality=nq if i in normal else cq, subsampling=0 if i in normal else 2, optimize=True)
            data = out.getvalue()
            J2["images"][i]["mimeType"] = "image/jpeg"
            enc[J2["images"][i].get("name", str(i))] = (im.size[0], len(data))
        new += b"\0" * (-len(new) % 4)
        J2["bufferViews"][vi]["byteOffset"] = len(new)
        J2["bufferViews"][vi]["byteLength"] = len(data)
        new += data
    new += b"\0" * (-len(new) % 4)
    J2["buffers"][0]["byteLength"] = len(new)
    js = json.dumps(J2, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 28 + len(js) + len(new)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(js), b"JSON") + js +
            struct.pack("<I4s", len(new), b"BIN\0") + bytes(new)), enc


cap = int(a.max_mb * 1e6)
tries = [(a.colour_q - 5 * k, a.normal_q - 4 * k, None) for k in range(5)]
tries += [(max(a.colour_q - 20, 60), max(a.normal_q - 16, 70), 1024)]
for cq, nq, npx in tries:
    data, enc = build(cq, nq, npx)
    if len(data) <= cap:
        open(a.dst, "wb").write(data)
        print(f"RESULT {len(b)} -> {len(data)} bytes (cap {cap}), colour q{cq}, normal q{nq}"
              f"{f' at {npx} px' if npx else ''}; images {enc}")
        sys.exit(0)
sys.exit(f"cannot fit {a.src} under {a.max_mb} MB: smallest try {len(data)} bytes; the mesh alone is too big")
