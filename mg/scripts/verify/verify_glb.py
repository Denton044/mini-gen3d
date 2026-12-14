"""Check an exported GLB against Tabletop's limits (mirrored from the local checkout) and the pilot rules.

    python verify_glb.py <file.glb> <build.json> <landmarks3d.json> <out.json>

Mirrors client/src/Core/GlbPreflight.cs and server/management/Content/Assets/UploadLimits.cs at the recorded SHA:
header, JSON chunk size, one buffer, no URIs, images (count, side, PNG/JPEG readable, JPEG ICC note), accessor counts
and bytes, vertices and triangles summed over every primitive (indices/3 for mode 4, POSITION count if non-indexed).
Also: node instances (triangles actually drawn), the pilot cap (40,000 on the final GLB, tested at 40,000 and 40,001),
LowDetail.Ratio (reduction above 40,000), bounds (metres, base bottom y = 0, centred), front +Z via the eye landmarks.
"""
import json
import struct
import sys

import numpy as np

glb, buildp, lmp, outp = sys.argv[1:5]
b = open(glb, "rb").read()
res = {"file": glb, "bytes": len(b), "checks": {}}
C = res["checks"]


def ok(name, cond, detail=""):
    C[name] = {"pass": bool(cond), "detail": detail}


magic, ver, length = struct.unpack_from("<III", b, 0)
ok("glb_header", magic == 0x46546C67 and ver == 2 and length == len(b), f"magic {magic:#x} version {ver} length {length}")
jl, jt = struct.unpack_from("<II", b, 12)
J = json.loads(b[20:20 + jl])
binoff = 20 + jl
bl, bt = struct.unpack_from("<II", b, binoff)
BIN = b[binoff + 8: binoff + 8 + bl]
ok("size_64MiB", len(b) <= 64 << 20, f"{len(b)} bytes")
ok("json_chunk_1MiB", jl <= 1 << 20, f"{jl} bytes")
ok("one_buffer_no_uri", len(J.get("buffers", [])) == 1 and "uri" not in J["buffers"][0], str(J.get("buffers")))
req = J.get("extensionsRequired", [])
allowed = {"KHR_mesh_quantization", "KHR_texture_transform", "KHR_materials_unlit", "KHR_materials_emissive_strength",
           "EXT_texture_webp"}
ok("required_extensions_allowed", set(req) <= allowed, f"required {req}, used {J.get('extensionsUsed', [])}")
imgs = []
for im in J.get("images", []):
    v = J["bufferViews"][im["bufferView"]]
    data = BIN[v.get("byteOffset", 0): v.get("byteOffset", 0) + v["byteLength"]]
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        kind, icc = "png", None
    elif data[:2] == b"\xff\xd8":
        kind, icc = "jpeg", b"ICC_PROFILE" in data[:65536]
        i, w, h = 2, None, None
        while i < len(data) - 9:
            if data[i] == 0xFF and data[i + 1] in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                break
            i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0] if data[i] == 0xFF else 1
    else:
        kind, w, h, icc = "unknown", None, None, None
    imgs.append({"name": im.get("name"), "kind": kind, "w": w, "h": h, "bytes": v["byteLength"], "uri": "uri" in im,
                 "jpeg_icc": icc})
ok("images", len(imgs) <= 8 and all(i["kind"] in ("png", "jpeg") and not i["uri"] and i["w"] and max(i["w"], i["h"]) <= 4096
                                   for i in imgs), json.dumps(imgs))
ok("texture_16MiB_each", all(i["bytes"] <= 16 << 20 for i in imgs), "UploadLimits.TextureBytes applies to texture assets; "
   "embedded images checked anyway")
csize = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
acc_bytes = [a["count"] * csize[a["componentType"]] * ncomp[a["type"]] for a in J["accessors"]]
ok("accessors", all(a["count"] <= 3_000_000 for a in J["accessors"]) and max(acc_bytes) <= 64 << 20 and
   sum(acc_bytes) <= 128 << 20, f"max count {max(a['count'] for a in J['accessors'])}, total bytes {sum(acc_bytes)}")
verts = tris = 0
prims = []
for mi, m in enumerate(J["meshes"]):
    for p in m["primitives"]:
        pc = J["accessors"][p["attributes"]["POSITION"]]["count"]
        same = all(J["accessors"][a]["count"] == pc for a in p["attributes"].values())
        drawn = J["accessors"][p["indices"]]["count"] if "indices" in p else pc
        mode = p.get("mode", 4)
        t = drawn // 3 if mode == 4 else max(0, drawn - 2) if mode in (5, 6) else 0
        verts += pc
        tris += t
        prims.append({"mesh": mi, "mode": mode, "positions": pc, "triangles": t, "attributes": sorted(p["attributes"]),
                      "material": J["materials"][p["material"]]["name"] if "material" in p else None,
                      "attribute_counts_match": same})
ok("triangle_lists", all(p["mode"] == 4 for p in prims), "")
ok("vertices_500k", verts <= 500_000, str(verts))
ok("triangles_1M", tris <= 1_000_000, str(tris))
res["warn_over_250k"] = tris > 250_000
inst = {}
for n in J["nodes"]:
    if "mesh" in n:
        inst[n["mesh"]] = inst.get(n["mesh"], 0) + 1
drawn = sum(p["triangles"] * inst.get(p["mesh"], 0) for p in prims)
res.update(vertices=verts, triangles=tris, triangles_drawn_with_instances=drawn, primitives=prims,
           node_count=len(J["nodes"]), mesh_instances=inst, cameras=len(J.get("cameras", [])),
           lights=len(J.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])),
           materials=[m["name"] for m in J["materials"]], images=imgs)
pilot = lambda n: n <= 40_000
low_ratio = lambda n: 40_000 / n if n > 40_000 else None
ok("pilot_cap_40000", pilot(drawn), f"{drawn} drawn triangles")
res["pilot_rule_self_test"] = {"40000": {"passes_cap": pilot(40_000), "LowDetail.Ratio": low_ratio(40_000)},
                               "40001": {"passes_cap": pilot(40_001), "LowDetail.Ratio": low_ratio(40_001)}}
ok("pilot_rule_self_test", pilot(40_000) and not pilot(40_001) and low_ratio(40_000) is None and low_ratio(40_001) is not None)
ok("no_cameras_lights", res["cameras"] == 0 and res["lights"] == 0)
# bounds from POSITION accessors (node transforms: identity expected)
mins = np.min([J["accessors"][p["attributes"]["POSITION"]]["min"] for m in J["meshes"] for p in m["primitives"]], 0)
maxs = np.max([J["accessors"][p["attributes"]["POSITION"]]["max"] for m in J["meshes"] for p in m["primitives"]], 0)
nodes_identity = all(not any(k in n for k in ("matrix", "translation", "rotation", "scale")) or
                     (n.get("scale", [1, 1, 1]) == [1, 1, 1] and n.get("translation", [0, 0, 0]) == [0, 0, 0])
                     for n in J["nodes"])
res["bounds_m"] = {"min": mins.tolist(), "max": maxs.tolist(), "size_mm": ((maxs - mins) * 1000).round(2).tolist()}
ok("bounds_metres_base_at_origin", nodes_identity and abs(mins[1]) < 1e-5 and 0.03 < maxs[1] < 0.05 and
   abs((mins[0] + maxs[0]) / 2) < 0.005 and abs((mins[2] + maxs[2]) / 2) < 0.005,
   f"y from {mins[1]:.5f} to {maxs[1]:.5f} m; base bottom at y = 0; nodes identity {nodes_identity}")
# front landmark: eyes from the fit (master glTF coords) -> export metres; must face +Z relative to the head centre
build = json.load(open(buildp))
T = build["transform_master_to_mm"]
lm = json.load(open(lmp))


def to_export(g):  # master glTF (x, y, z) -> blender (x, -z, y) -> mm -> metres -> glTF (x, z, -y)
    bx, by, bz = g[0], -g[2], g[1]
    k, off = T["scale"], T["offset_before_scale"]
    mx, my, mz = (bx + off[0]) * k, (by + off[1]) * k, (bz + off[2]) * k + T["z_add_mm"]
    return np.array([mx, mz, -my]) / 1000


eyes = [to_export(lm[k]["xyz"]) for k in ("eye_l_centre", "eye_r_centre") if lm.get(k, {}).get("xyz")]
head = to_export([-0.06, 0.80, -0.0865])  # head centre (blender x, y, z = -0.06, 0.0865, 0.80)
pos_acc = J["accessors"][prims[0]["positions"] and J["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
bv = J["bufferViews"][pos_acc["bufferView"]]
P = np.frombuffer(BIN, np.float32, pos_acc["count"] * 3, bv.get("byteOffset", 0) + pos_acc.get("byteOffset", 0)).reshape(-1, 3)
near = [float(np.min(np.linalg.norm(P - e, axis=1)) * 1000) for e in eyes]
res["front_landmark"] = {"eyes_export_m": [e.tolist() for e in eyes], "head_centre_export_m": head.tolist(),
                         "nearest_vertex_mm": near}
ok("front_plus_z", all(e[2] > head[2] for e in eyes) and all(d < 0.5 for d in near),
   f"eye z {[round(e[2] * 1000, 2) for e in eyes]} mm > head centre z {head[2] * 1000:.2f} mm; nearest surface {near} mm")
res["all_pass"] = all(v["pass"] for v in C.values())
json.dump(res, open(outp, "w"), indent=1, default=float)
for k, v in C.items():
    print(("PASS " if v["pass"] else "FAIL ") + k, "|", v["detail"][:150])
print("triangles", tris, "drawn", drawn, "vertices", verts, "bytes", len(b), "all_pass", res["all_pass"])
