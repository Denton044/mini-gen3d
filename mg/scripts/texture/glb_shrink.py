"""Shrink a Tabletop GLB under a size cap: WebP textures and quantized vertex data. Topology unchanged.

usage: glb_shrink.py in.glb out.glb [--max-mb 4.5] [--format webp|jpeg] [--no-quant]

Default (orc, 2026-12-17: 9.7 MB lossless -> 1.36 MB, no visible change in close-ups):
- textures as WebP (EXT_texture_webp, required): colour q85 at full size, normal map q90 at 1024 px;
- KHR_mesh_quantization: positions as normalized int16 under the mesh node's translation and scale, normals as
  int8, UVs as uint16 (only when they lie in 0..1). Tabletop's client registers the extension (GltfQuantization.cs)
  and its server reads positions through node transforms (GlbPositions.cs).
If the file is still over the cap it lowers the quality, then shrinks the textures, and fails if nothing fits.
Positions are quantized only for a file with one mesh node and no transform on it; otherwise they stay float.
--format jpeg keeps JPEG textures (colour q90, normal q92, full size) for a viewer without WebP."""
import argparse
import io
import json
import struct
import sys

import numpy as np
from PIL import Image

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NORM = {5120: 127., 5121: 255., 5122: 32767., 5123: 65535.}


def load(path):
    b = open(path, "rb").read()
    if b[:4] != b"glTF":
        sys.exit(f"not a GLB: {path}")
    jl, = struct.unpack("<I", b[12:16])
    J = json.loads(b[20:20 + jl])
    o = 20 + jl
    return J, b[o + 8:o + 8 + struct.unpack("<I", b[o:o + 4])[0]], len(b)


def view(J, BIN, i):
    v = J["bufferViews"][i]
    return BIN[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]


def read(J, BIN, acc):
    """Accessor values as float (normalized integers divided out), shape (count, components)."""
    A = J["accessors"][acc]
    n, dt = NC[A["type"]], np.dtype(CT[A["componentType"]])
    stride = J["bufferViews"][A["bufferView"]].get("byteStride", n * dt.itemsize)
    raw = view(J, BIN, A["bufferView"])[A.get("byteOffset", 0):]
    x = np.ndarray((A["count"], n), dt, raw, 0, (stride, dt.itemsize)).copy()
    if A.get("normalized"):
        return np.maximum(x / NORM[A["componentType"]], -1.)
    return x


def pack(J, BIN, cq, nq, cpx, npx, fmt, quant):
    J = json.loads(json.dumps(J))
    out, views, accs, used = bytearray(), [], [], set()

    def add_view(data, stride=None, target=None):
        nonlocal out
        out += b"\0" * (-len(out) % 4)
        v = {"buffer": 0, "byteOffset": len(out), "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        if target:
            v["target"] = target
        out += data
        views.append(v)
        return len(views) - 1

    def add_acc(x, ctype, typ, normalized=False, minmax=None, target=34962):
        n, dt = NC[typ], np.dtype(CT[ctype])
        x = np.asarray(x).astype(dt).reshape(-1, n)
        size = n * dt.itemsize
        stride = (size + 3) // 4 * 4 if target == 34962 else size    # vertex attributes: 4-byte aligned elements
        if stride != size:
            pad = np.zeros((len(x), stride), np.uint8)
            pad[:, :size] = x.view(np.uint8).reshape(len(x), size)
            data = pad.tobytes()
        else:
            data = x.tobytes()
        A = {"bufferView": add_view(data, stride if stride != size else None, target), "componentType": ctype,
             "count": len(x), "type": typ}
        if normalized:
            A["normalized"] = True
        if minmax is not None:
            A["min"], A["max"] = [float(v) for v in minmax[0]], [float(v) for v in minmax[1]]
        accs.append(A)
        return len(accs) - 1

    mesh_nodes = [n for n in J["nodes"] if "mesh" in n]
    qpos = quant and len(mesh_nodes) == 1 and not any(k in mesh_nodes[0] for k in ("matrix", "translation", "rotation", "scale"))
    prims = [p for m in J["meshes"] for p in m["primitives"]]
    if qpos:
        P = np.concatenate([read(J, BIN, p["attributes"]["POSITION"]) for p in prims])
        centre, half = (P.min(0) + P.max(0)) / 2, float((P.max(0) - P.min(0)).max() / 2 * 1.0001)
        mesh_nodes[0]["translation"], mesh_nodes[0]["scale"] = [float(c) for c in centre], [half] * 3
    for p in prims:
        for key, acc in list(p["attributes"].items()) + [("indices", p.get("indices"))]:
            if acc is None:
                continue
            x, A = read(J, BIN, acc), J["accessors"][acc]
            if key == "indices":
                x = x.ravel().astype(np.int64)
                new = add_acc(x, 5123 if x.max() < 65535 else 5125, "SCALAR", target=34963)
            elif key == "POSITION" and qpos:
                q = np.round((x - centre) / half * 32767).clip(-32767, 32767)
                new = add_acc(q, 5122, "VEC3", True, (q.min(0) / 32767, q.max(0) / 32767))
                used.add("KHR_mesh_quantization")
            elif key == "NORMAL" and quant:
                x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                new = add_acc(np.round(x * 127).clip(-127, 127), 5120, "VEC3", True)
                used.add("KHR_mesh_quantization")
            elif key.startswith("TEXCOORD") and quant and x.min() >= 0 and x.max() <= 1:
                new = add_acc(np.round(x * 65535), 5123, "VEC2", True)
                used.add("KHR_mesh_quantization")
            else:
                flt = A["componentType"] == 5126 or A.get("normalized")
                new = add_acc(x, 5126 if flt else A["componentType"], A["type"],
                              minmax=(x.min(0), x.max(0)) if key == "POSITION" else None)
            if key == "indices":
                p["indices"] = new
            else:
                p["attributes"][key] = new

    normal = {J["textures"][m["normalTexture"]["index"]]["source"] for m in J.get("materials", []) if "normalTexture" in m}
    sizes = {}
    for i, im in enumerate(J.get("images", [])):
        img = Image.open(io.BytesIO(view(J, BIN, im["bufferView"]))).convert("RGB")
        px = npx if i in normal else cpx
        if px and img.size[0] > px:
            img = img.resize((px, max(1, px * img.size[1] // img.size[0])), Image.LANCZOS)
        buf = io.BytesIO()
        q = nq if i in normal else cq
        if fmt == "webp":
            img.save(buf, "WEBP", quality=q, method=6, use_sharp_yuv=True)
        else:
            img.save(buf, "JPEG", quality=q, subsampling=0 if i in normal else 2, optimize=True)
        im["bufferView"], im["mimeType"] = add_view(buf.getvalue()), f"image/{fmt}"
        sizes[im.get("name", str(i))] = (img.size[0], len(buf.getvalue()))
    if fmt == "webp":
        for t in J.get("textures", []):
            src = t.pop("source", None)
            src = t.get("extensions", {}).get("EXT_texture_webp", {}).get("source", src)
            t.setdefault("extensions", {})["EXT_texture_webp"] = {"source": src}
        used.add("EXT_texture_webp")
    out += b"\0" * (-len(out) % 4)
    J["accessors"], J["bufferViews"], J["buffers"] = accs, views, [{"byteLength": len(out)}]
    if used:
        J["extensionsUsed"] = sorted(set(J.get("extensionsUsed", [])) | used)
        J["extensionsRequired"] = sorted(set(J.get("extensionsRequired", [])) | used)
    js = json.dumps(J, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 28 + len(js) + len(out)
    return (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(js), b"JSON") + js +
            struct.pack("<I4s", len(out), b"BIN\0") + bytes(out)), sizes, qpos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-mb", type=float, default=4.5)
    ap.add_argument("--format", choices=("webp", "jpeg"), default="webp")
    ap.add_argument("--no-quant", action="store_true")
    a = ap.parse_args()
    J, BIN, n0 = load(a.src)
    if a.format == "webp":   # colour q, normal q, colour px, normal px
        ladder = [(85, 90, None, 1024), (80, 85, None, 1024), (75, 80, None, 1024), (80, 85, 1024, 1024), (70, 75, 1024, 512)]
    else:
        ladder = [(90, 92, None, None), (85, 88, None, None), (80, 84, None, 1024), (80, 84, 1024, 1024)]
    cap = int(a.max_mb * 1e6)
    for cq, nq, cpx, npx in ladder:
        data, sizes, qpos = pack(J, BIN, cq, nq, cpx, npx, a.format, not a.no_quant)
        if len(data) <= cap:
            open(a.dst, "wb").write(data)
            print(f"RESULT {n0} -> {len(data)} bytes (cap {cap}): {a.format} colour q{cq}{f' {cpx} px' if cpx else ''}, "
                  f"normal q{nq}{f' {npx} px' if npx else ''}, quantized "
                  f"{'nothing' if a.no_quant else 'normals/UVs' + (' + positions' if qpos else '')}; images {sizes}")
            return
    sys.exit(f"cannot fit {a.src} under {a.max_mb} MB: smallest try {len(data)} bytes")


if __name__ == "__main__":
    main()
