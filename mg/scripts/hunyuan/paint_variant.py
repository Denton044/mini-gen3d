"""Paint-only run on the existing shape with an orientation correction (control A1 of the face study).

    <hunyuan venv python> paint_variant.py <out_dir> --shape <shape.glb> --front <front.png> [--back <back.png>]
        [--orient asis|zflip] [--paint-refs front|front,back] [--texture-size 1024] [--raster mtl]

Same settings as hy_run.py --paint-only (Paint 2.0, MLX UNet, mtl raster, seed handled inside the pipeline), plus:
--orient zflip  reflects the mesh front-to-back (z -> -z, winding reversed) before painting so the camera the
                model treats as the reference viewpoint (index 0, weight 1.0) sees the face with the reference's
                handedness, then reflects the textured result back, so the output sits exactly where shape.glb does.
--yaw DEG      turns the mesh about the vertical axis first (before any zflip) so the reference camera sees the
                view a head_sheet.py camera at azimuth DEG sees (e.g. -45 = l34, 45 = r34); undone afterwards.
Never runs shape generation. Writes paint.glb, run.json, debug/control_*.png, debug/view_*.png, debug/input_*.png.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HY = Path(os.environ.get("MG_HUNYUAN", Path.home() / "personal/gen3d/hunyuan3d-mlx"))  # set by mg (config tools.hunyuan)
sys.path.insert(0, str(HY))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def reflect(mesh):
    m = mesh.copy()
    v = np.array(m.vertices)
    v[:, 2] *= -1
    m.vertices = v
    m.faces = np.ascontiguousarray(np.array(m.faces)[:, ::-1])
    return m


def yaw(mesh, deg):
    m = mesh.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(deg), [0, 1, 0]))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--shape", required=True)
    ap.add_argument("--front", required=True)
    ap.add_argument("--back")
    ap.add_argument("--orient", default="zflip", choices=["asis", "zflip"])
    ap.add_argument("--paint-refs", default="front")
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--raster", default="mtl", choices=["mtl", "cr"])
    ap.add_argument("--yaw", type=float, default=0.0)
    a = ap.parse_args()

    import torch
    global trimesh
    import trimesh
    from PIL import Image
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    from hy3dgen.texgen.differentiable_renderer import mesh_render

    out = Path(a.out)
    (out / "debug").mkdir(parents=True, exist_ok=True)
    images = {"front": Image.open(a.front).convert("RGBA")}
    if a.back:
        images["back"] = Image.open(a.back).convert("RGBA")
    refs = [images[v] for v in a.paint_refs.split(",")]

    mesh = trimesh.load(a.shape, force="mesh")
    if a.yaw:
        mesh = yaw(mesh, -a.yaw)
    if a.orient == "zflip":
        mesh = reflect(mesh)

    _init = mesh_render.MeshRender.__init__

    def _init_raster(self, *args, **kw):
        kw["raster_mode"] = a.raster
        _init(self, *args, **kw)
    mesh_render.MeshRender.__init__ = _init_raster

    t0 = time.time()
    painter = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2", subfolder="hunyuan3d-paint-v2-0",
                                                     diffusion_backend="mlx", mlx_weights_path=None)
    painter.config.texture_size = a.texture_size
    painter.render.set_default_texture_resolution(a.texture_size)
    load_s = time.time() - t0

    mv = painter.models["multiview_model"]
    _call = type(mv).__call__
    dbg = out / "debug"

    def _dump_call(self, inputs, controls, cams):
        for i, im in enumerate(inputs):
            im.save(dbg / f"input_{i:02d}.png")  # after recenter, before the 512 resize inside the call
        for i, c in enumerate(controls):
            c.save(dbg / f"control_{i:02d}.png")
        res = _call(self, inputs, controls, cams)
        for i, m in enumerate(res):
            m.save(dbg / f"view_{i:02d}.png")
        return res
    type(mv).__call__ = _dump_call

    t0 = time.time()
    textured = painter(mesh, image=refs)
    paint_s = time.time() - t0
    if a.orient == "zflip":
        textured = reflect(textured)
    if a.yaw:
        textured = yaw(textured, a.yaw)
    textured.export(out / "paint.glb")
    log = {"shape": str(Path(a.shape).resolve()), "front": str(Path(a.front).resolve()),
           "back": str(Path(a.back).resolve()) if a.back else None, "orient": a.orient,
           "paint_refs": a.paint_refs, "yaw": a.yaw, "texture_size": a.texture_size, "raster": painter.render.raster_mode,
           "paint_preset": "2.0", "paint_backend": "mlx", "paint_load_s": round(load_s, 1),
           "paint_s": round(paint_s, 1), "torch": torch.__version__,
           "camera_azims": painter.config.candidate_camera_azims,
           "camera_elevs": painter.config.candidate_camera_elevs,
           "view_weights": painter.config.candidate_view_weights}
    (out / "run.json").write_text(json.dumps(log, indent=2))
    print(f"paint {paint_s:.1f}s orient={a.orient} -> {out / 'paint.glb'}", flush=True)


if __name__ == "__main__":
    main()
