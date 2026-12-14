"""Hunyuan3D-2 on this Mac: multiview shape from any subset of front/left/back/right, then Paint 2.0.

Thin wrapper around hunyuan3d-mlx (the CLI insists on exactly front+left+back). Run with that repo's venv:

  $MG_HUNYUAN/.venv/bin/python hy_run.py OUT_DIR --front F.png --back B.png \
      [--shape-preset mv] [--paint-preset 2.0] [--seed 42] [--skip-paint] [--paint-only]

Rasterizer: --raster mtl (default, GPU via mtldiffrast; needs Xcode 26+ Metal Toolchain) or --raster cr (CPU build: setup/custom_rasterizer_cpu, installed by setup/hunyuan.sh).
Writes OUT_DIR/shape.glb, OUT_DIR/paint.glb and OUT_DIR/run.json (settings and timings).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HY = Path(os.environ.get("MG_HUNYUAN", Path.home() / "personal/gen3d/hunyuan3d-mlx"))  # set by mg (config tools.hunyuan)
sys.path.insert(0, str(HY))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SHAPE = {"mv": ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv"),
         "mv-turbo": ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"),
         "single": ("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0")}  # single image: front only
PAINT = {"2.0": ("tencent/Hunyuan3D-2", "hunyuan3d-paint-v2-0"),
         "2.0-turbo": ("tencent/Hunyuan3D-2", "hunyuan3d-paint-v2-0-turbo")}
VIEWS = ("front", "left", "back", "right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    for v in VIEWS:
        ap.add_argument(f"--{v}")
    ap.add_argument("--shape-preset", default="mv", choices=SHAPE)
    ap.add_argument("--paint-preset", default="2.0", choices=PAINT)
    ap.add_argument("--paint-backend", default="mlx", choices=["mlx", "pytorch"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--octree", type=int, default=256)
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--raster", default="mtl", choices=["mtl", "cr"], help="mtl = Metal GPU, cr = CPU")
    ap.add_argument("--skip-paint", action="store_true")
    ap.add_argument("--paint-only", action="store_true", help="reuse OUT/shape.glb")
    ap.add_argument("--paint-refs", default="front", help="comma list of views given to Paint (2.0 expects one)")
    ap.add_argument("--dump", action="store_true", help="save control maps and generated views to OUT/debug")
    a = ap.parse_args()

    import torch
    import trimesh
    from PIL import Image

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    views = {v: Path(getattr(a, v)).resolve() for v in VIEWS if getattr(a, v)}
    if not views:
        sys.exit("give at least --front")
    images = {v: Image.open(p).convert("RGBA") for v, p in views.items()}
    log = {"views": {v: str(p) for v, p in views.items()}, "seed": a.seed,
           "shape_preset": a.shape_preset, "paint_preset": a.paint_preset, "paint_backend": a.paint_backend,
           "steps": a.steps, "octree": a.octree, "texture_size": a.texture_size, "torch": torch.__version__}

    shape_path = out / "shape.glb"
    if a.paint_only:
        mesh = trimesh.load(shape_path, force="mesh")
    else:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        repo, sub = SHAPE[a.shape_preset]
        t0 = time.time()
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_path=repo, subfolder=sub, device="mps", use_safetensors=True, variant="fp16")
        log["shape_load_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        if a.shape_preset == "single" and set(images) != {"front"}:
            sys.exit("--shape-preset single takes --front only")
        mesh = pipe(image=images["front"] if a.shape_preset == "single" else images, num_inference_steps=a.steps, octree_resolution=a.octree,
                    num_chunks=12000, generator=torch.manual_seed(a.seed), output_type="trimesh")[0]
        log["shape_s"] = round(time.time() - t0, 1)
        log["shape_faces"] = int(len(mesh.faces))
        mesh.export(shape_path)
        print(f"shape {log['shape_s']}s, {len(mesh.faces)} faces -> {shape_path}", flush=True)
        del pipe
        torch.mps.empty_cache()

    if not a.skip_paint:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
        from hy3dgen.texgen.differentiable_renderer import mesh_render
        # Force the chosen backend ('auto' would pick mtl when available and never fall back).
        _init = mesh_render.MeshRender.__init__

        def _cr_init(self, *args, **kw):
            kw["raster_mode"] = a.raster
            _init(self, *args, **kw)
        mesh_render.MeshRender.__init__ = _cr_init
        repo, sub = PAINT[a.paint_preset]
        t0 = time.time()
        painter = Hunyuan3DPaintPipeline.from_pretrained(repo, subfolder=sub, diffusion_backend=a.paint_backend,
                                                         mlx_weights_path=None)
        painter.config.texture_size = a.texture_size
        painter.render.set_default_texture_resolution(a.texture_size)
        log["paint_load_s"] = round(time.time() - t0, 1)
        log["raster"] = painter.render.raster_mode
        t0 = time.time()
        refs = [images[v] for v in a.paint_refs.split(",")]
        log["paint_refs"] = a.paint_refs
        if a.dump:
            dbg = out / "debug"
            dbg.mkdir(exist_ok=True)
            mv = painter.models["multiview_model"]
            _call = type(mv).__call__

            def _dump_call(self, inputs, controls, cams):
                for i, c in enumerate(controls):
                    c.save(dbg / f"control_{i:02d}.png")
                res = _call(self, inputs, controls, cams)
                for i, m in enumerate(res):
                    m.save(dbg / f"view_{i:02d}.png")
                return res
            type(mv).__call__ = _dump_call
        textured = painter(mesh, image=refs)
        log["paint_s"] = round(time.time() - t0, 1)
        textured.export(out / "paint.glb")
        print(f"paint {log['paint_s']}s ({log['raster']} raster) -> {out / 'paint.glb'}", flush=True)

    (out / "run.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
