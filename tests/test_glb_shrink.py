"""glb_shrink.py: WebP textures and quantized vertices round-trip to the original geometry within quantization error."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "mg/scripts/texture/glb_shrink.py"
spec = importlib.util.spec_from_file_location("glb_shrink", SCRIPT)
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)


def world_positions(J, BIN):
    node = next(n for n in J["nodes"] if "mesh" in n)
    t, s = np.array(node.get("translation", [0, 0, 0])), np.array(node.get("scale", [1, 1, 1]))
    return np.concatenate([gs.read(J, BIN, p["attributes"]["POSITION"]) * s + t
                           for p in J["meshes"][node["mesh"]]["primitives"]])


def test_round_trip(tmp_path):
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.012)
    m.vertices += [0.003, 0.012, -0.001]
    uv = (m.vertices[:, :2] - m.vertices[:, :2].min(0)) / np.ptp(m.vertices[:, :2], 0)
    img = Image.fromarray((np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8))
    m.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
    src, dst = tmp_path / "in.glb", tmp_path / "out.glb"
    m.export(src)
    out = subprocess.run([sys.executable, SCRIPT, src, dst, "--max-mb", "1"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    J0, B0, _ = gs.load(src)
    J1, B1, n1 = gs.load(dst)
    assert n1 < src.stat().st_size
    assert set(J1["extensionsRequired"]) == {"KHR_mesh_quantization", "EXT_texture_webp"}
    assert all(im["mimeType"] == "image/webp" for im in J1["images"])
    assert all("source" not in t and "EXT_texture_webp" in t["extensions"] for t in J1["textures"])
    P0, P1 = world_positions(J0, B0), world_positions(J1, B1)
    assert np.abs(P1 - P0).max() < 0.024 / 32767 * 1.5           # int16 over the 24 mm extent
    p0, p1 = J0["meshes"][0]["primitives"][0], J1["meshes"][0]["primitives"][0]
    assert np.array_equal(gs.read(J0, B0, p0["indices"]).ravel(), gs.read(J1, B1, p1["indices"]).ravel())
    uv0, uv1 = gs.read(J0, B0, p0["attributes"]["TEXCOORD_0"]), gs.read(J1, B1, p1["attributes"]["TEXCOORD_0"])
    assert np.abs(uv1 - uv0).max() < 1 / 65535
    for v in J1["bufferViews"]:                                   # vertex attributes 4-byte aligned
        if v.get("target") == 34962:
            assert v["byteOffset"] % 4 == 0 and v.get("byteStride", 4) % 4 == 0


def test_jpeg_without_quantization_keeps_float_positions(tmp_path):
    m = trimesh.creation.box(extents=(0.02, 0.03, 0.02))
    m.visual = trimesh.visual.TextureVisuals(uv=np.random.default_rng(1).random((len(m.vertices), 2)),
                                             image=Image.new("RGB", (64, 64), (200, 40, 40)))
    src, dst = tmp_path / "in.glb", tmp_path / "out.glb"
    m.export(src)
    subprocess.run([sys.executable, SCRIPT, src, dst, "--format", "jpeg", "--no-quant"], check=True, capture_output=True)
    J, B, _ = gs.load(dst)
    assert "extensionsRequired" not in J
    assert J["accessors"][J["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["componentType"] == 5126
    assert J["images"][0]["mimeType"] == "image/jpeg"
    assert json.dumps(J["nodes"]).count("scale") == 0
