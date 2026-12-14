> Historic record, copied unchanged from army-miniatures `blood-elves/out-gen3d/paladin/` on 2026-12-14. Paths and image links point at that folder, not at this repo.

# Paladin image-to-3D pipeline checkpoint

Dec 13, 2026

## Goal and context

The pipeline now produces a usable textured 3D model of the blood-elf paladin from two reference images, after a PyTorch GPU bug that had turned every Hunyuan paint run into noise was found and fixed. The end goal is a miniature: images to textured mesh, then into Blender.

**Inputs:** two concept images of the same figure, front and back (`~/Documents/be_paladin_multiview.png`, `~/Documents/be_paladin_multiview_back.png`). Cleaned copies live in `paladin/inputs/` as `front.png` and `back.png`.

**Machine:** Apple M3 Max, 36 GB unified memory. macOS 27.2.1, Xcode 27.2 (build 27B52). Blender 5.3.0.

**Repos and environments:**

| Repo | Path | Python env | Role |
| --- | --- | --- | --- |
| hunyuan3d-mlx | `~/personal/gen3d/hunyuan3d-mlx` | `.venv`, Python 3.14, torch 2.11.0, mlx 0.31.2, diffusers 0.37.1 | Hunyuan3D-2mv shape and Paint 2.0 texture; MLX port of the paint UNet |
| trellis2mlx | `~/personal/gen3d/trellis2mlx` | `.venv`, Python 3.11, mlx 0.32.5 | TRELLIS.2 single-image to GLB, pure MLX |
| army-miniatures | `~/personal/army-miniatures` | none | Project folder; paladin runs in `blood-elves/out-gen3d/paladin/` |

Runs are driven by `blood-elves/out-gen3d/tools/hy_run.py`, a thin wrapper over hunyuan3d-mlx that accepts any subset of front/left/back/right views and writes `shape.glb`, `paint.glb` and `run.json`.

## Starting state (runs from the night of 2026-12-12)

Before this session no run had produced a model fit for Blender: Hunyuan made a good shape but could not texture it, and TRELLIS invented the back of the figure.

| Run | Model and inputs | Time | Result |
| --- | --- | --- | --- |
| `tr-01` | TRELLIS.2 (trellis2mlx), front image only | 132 s | Textured GLB, 1.29M raw faces. Front is plausible; back is invented (bare legs and shorts, no red robe). |
| `hy-mv-01` shape | Hunyuan3D-2mv, front + back, 30 steps, octree 256, seed 42 | 772 s | Good shape, 239,392 faces. |
| `hy-mv-01` paint | Paint 2.0, MLX UNet backend, CPU rasterizer | 265 to 338 s | Texture unusable: all six generated multiview images were pure colour noise, with one or two reference images. |
| `hy-mv-01-pt` | Same shape, Paint 2.0 with the PyTorch UNet backend | crashed | MPS error `Invalid buffer size: 22.50 GiB`. |

`hy_run.py` forced the CPU rasterizer (`custom_rasterizer`, built in `tools/custom_rasterizer_cpu`) because the repo's Metal libraries needed a newer Metal toolchain than the machine had. That prompted the suggestion to upgrade macOS and Xcode so the GPU path could be used.

![TRELLIS tr-01 render, five angles: the back shows invented bare legs instead of the robe](tr-01-render.png)

## Step 1: macOS, Xcode and the Metal Toolchain

The Metal shader compiler is now installed and works, after a version-pinning workaround.

1. macOS was upgraded from 26.5.1 to 27.2.1. Only the old standalone Command Line Tools (15.3) were present, with no Xcode and no `metal` compiler.
2. Xcode 27.2 (build 27B52) was installed from the App Store and selected with `xcode-select`.
3. `xcodebuild -downloadComponent MetalToolchain` failed: `Failed fetching catalog for assetType (com.apple.MobileAsset.MetalToolchain), serverParameters ({ RequestedBuild = 27B52; })`. Apple's catalog has no entry for that Xcode build.
4. `xcodebuild -showComponent MetalToolchain` showed that Xcode expects toolchain build **27B47**. Pinning it worked:

```
xcodebuild -downloadComponent MetalToolchain -buildVersion 27B47 -exportPath <dir>
```

The 839 MB download installed directly. `xcrun metal --version` reports Apple metal 32023.922, target `air64-apple-darwin27.2.0`, and a test kernel compiled to a `.metallib`. A re-importable copy was exported to `/private/tmp/claude-501/s/262927038571/scratchpad/mtc/MetalToolchain-27B47.exportedBundle`. That scratch folder can be wiped, so the bundle should be moved somewhere permanent.

## Step 2: Metal libraries built and validated

All four Metal-backed libraries now build and load, and 63 Metal-related tests pass.

Each was installed into the hunyuan3d-mlx venv with `uv pip install --python .venv/bin/python --no-build-isolation -e libraries/<name>`:

| Library (package) | Path | Build time |
| --- | --- | --- |
| mtlbvh | `hunyuan3d-mlx/libraries/mtlbvh` | 20 s |
| mtldiffrast | `hunyuan3d-mlx/libraries/mtldiffrast` | 28 s |
| cumesh (from mtlmesh) | `hunyuan3d-mlx/libraries/mtlmesh` | 34 s |
| flex-gemm (from mtlgemm) | `hunyuan3d-mlx/libraries/mtlgemm` | 10 s |

None of them had been installed before, which confirms the missing Metal compiler was the blocker.

**Checks:**

- `trellmlx.source_metal_remesh.load_backend()` loads and selects the Metal mesh, BVH and remeshing classes.
- 63 tests pass: `test_source_metal_remesh.py`, `test_metal_decoder_block0_simdgroup_gemm_probe.py`, `test_source_metal_mtlmesh_postprocess_witness.py`, `test_source_metal_cuda_qem_cost_witness.py`.
- Not run: `scripts/source_metal_remesh_smoke.py` needs a Greenroom harness, a backend manifest and a clean git revision, and the trellis2mlx folder is not a git repo.

**Shoe validation run (trellis2mlx `generate.py`, `assets/shoe_input.png`):**

| | Recorded baseline | This session |
| --- | --- | --- |
| Machine | M2 Pro, 16 GB, macOS 26.5.1 | M3 Max, 36 GB, macOS 27.2.1 |
| Wall time | 1265 s | 328 s |
| Peak RSS | 6.75 GB | 11.0 GB |
| Sparse voxels / HR tokens | 2,977 / 12,043 | 1,697 / 7,115 |
| Output | 200k faces | 200k faces, 11.1 MB GLB |

The render shows a clean red shoe with sole, laces and logo. The 3.9× speedup is not evidence that the upgrade helped: the hardware differs, and the run sampled fewer voxels from stage 1 onward. The log also reports metallic ≈ 1.0 and roughness ≈ 1.0 everywhere, which looks wrong for a shoe; the baseline docs do not record these values. The `generate.py` path does not use the Metal remesh libraries.

![Shoe validation render on macOS 27](shoe-macos27.png)

## Step 3: Painting moved to the GPU rasterizer

Painting now rasterizes on the GPU through mtldiffrast, but that alone changed neither speed nor quality.

`hy_run.py` gained a `--raster mtl|cr` flag, defaulting to `mtl` (Metal GPU); `cr` keeps the CPU build. The renderer (`hy3dgen/texgen/differentiable_renderer/mesh_render.py`) already supported `mtl`. A backup of the old script is at `tools/hy_run.py.bak`.

| Run | Rasterizer | Paint time | Generated views |
| --- | --- | --- | --- |
| `hy-mv-01` (paint2) | CPU (`cr`) | 265 s | pure noise |
| `hy-mv-02` | GPU (`mtl`) | 330 s | pure noise |

The rasterized normal and position control maps were correct on the GPU. The noise therefore came from the diffusion step that generates the views, upstream of the rasterizer. The UNet's 30 steps take about 90 s (3 s each), so roughly 240 s of the paint time is spent elsewhere (model loading, delighting, VAE decode, baking, inpainting). That split has not been profiled.

![hy-mv-02 before the fix: top row the six generated views (pure noise), bottom row the correct GPU-rasterized normal maps](hy-mv-02-views.png)

## Step 4: Paint noise traced to a PyTorch MPS bug and fixed

The noise came from a PyTorch 2.11 bug on Apple GPUs (MPS) that made the diffusers scheduler use the starting sigma, 4096, on every step. The MLX UNet, the Metal libraries and the OS upgrade were not involved.

**Investigation, in order:**

1. **MLX UNet vs PyTorch UNet.** Captured the real inputs to the first UNet call and ran them through the original PyTorch UNet on CPU in fp32, avoiding the 22.5 GB MPS allocation. At step 1, cosine similarity was 0.94 to 0.99 per view. At step 15, relative error was 0.1 to 0.2% on every view. The MLX port is correct.
2. **Latent scale per step.** The model input at step 15 had std 31 where the scheduler normally scales it to about 1. A trace of all 30 Euler Ancestral steps showed latent std 4090 at step 0, 63 after it, then flat near 70 to the end, where it should fall with sigma (29, 18, 13 … 0). The latents were never denoised.
3. **Splitting one step.** The deterministic part of each step matched a CPU recomputation. The drawn noise was fine (std 1.0, uncorrelated with the latents). But from step 1 on, the scheduler's GPU result differed from the CPU result by up to 245.
4. **Standalone reproduction.** The scheduler alone with random tensors reproduced it: CPU latent std 63.6, 29.0, 18.2, 12.8; MPS 63.6, 67.7, 68.9, 69.4.
5. **Isolating the op.** Each operation was correct on its own. The trigger was how sigma is read: diffusers keeps `scheduler.sigmas` on the CPU and uses `self.sigmas[self.step_index]`, a 0-dim CPU *view* with a storage offset. Combined with an MPS tensor, MPS reads storage element 0 instead.

**Minimal reproduction:**

```
sig = torch.tensor([4096.0, 63.552, 29.043])   # CPU
a = torch.full((4,), 100.0, device='mps')
a / sig[1]          # returns 0.0244 (100/4096); expected 1.5735
a / sig[1].clone()  # correct
```

The model uses v-prediction with zero-terminal-SNR betas, so `sigmas[0]` is 4096. Dividing by 4096 at every step makes the derivative about 0, so the latents never shrink.

**Fix:** `hunyuan3d-mlx/hy3dgen/texgen/utils/multiview_utils.py` gains `_keep_scheduler_sigmas_on_device()`. On MPS it wraps the scheduler's `set_timesteps` so `sigmas` is moved to the MPS device after each call; MPS-resident views read correctly. It covers every paint preset. The change is uncommitted. The vendored copy under `hy3d_mlx_comfyui/vendor/` has the same bug and is not patched.

**Shape stage checked:** the Hunyuan shape scheduler (`hy3dgen/shapegen/schedulers.py`) is not affected. It builds sigmas on the pipeline device and computes `sigma_next - sigma` first, which produces a fresh scalar rather than a view. TRELLIS is pure MLX and does not use this code.

## Current results

`paladin/hy-mv-03` is the first good textured Hunyuan model: the `hy-mv-01` shape (239,392 faces) repainted with the fix, Paint 2.0 MLX UNet, GPU rasterizer, front image as the only paint reference, 1024 texture.

| Measure | Value |
| --- | --- |
| Paint time | 280 s (290 s wall) |
| Peak RSS (paint) | about 12 GB |
| UNet step time | about 3.0 s per step, 30 steps |
| Output | `paladin/hy-mv-03/paint.glb` |

The six generated views show the paladin correctly: red and gold tabard, shoulder armour, blonde hair, green sword. The Blender render (5 angles, `tools/preview.py`) shows a coherent figure from every side, with the real robe and hair on the back. That is a clear improvement over TRELLIS `tr-01`, whose back was invented.

![hy-mv-03 after the fix: the six generated multiview images](hy-mv-03-views.png)

![hy-mv-03 textured model rendered in Blender from five angles](hy-mv-03-render.png)

**Known weaknesses:**

- Parts of the back of the hair are painted skin-toned.
- The face is murky and low-detail.
- The sword and fine armour edges are soft at the 1024 texture size.
- Painting used only the front image. Paint 2.0 is built around one reference, so the back view's colours are inferred. An earlier two-reference attempt (`paint-2refs-noise.glb`) failed only because of the same bug and has not been retried.
- The model has not yet been taken into Blender for the miniature step (scale, base, cleanup, print preparation).

## Files and paths

All paths are absolute. `P` = `/Users/dentonzhao/personal/army-miniatures/blood-elves/out-gen3d/paladin`. Files under `/private/tmp/...` are in a scratch folder that can be wiped on reboot. Copies of all images in this document are in `P/checkpoint-2026-12-13/`.

| What | Path |
| --- | --- |
| Best textured model | `P/hy-mv-03/paint.glb` |
| Its render | `P/renders/hy-mv-03.png` |
| Its generated views | `P/hy-mv-03/debug/view_00.png` … `view_05.png` |
| Its log and settings | `P/hy-mv-03-paint.log`, `P/hy-mv-03/run.json` |
| Hunyuan shape (shared by all paint runs) | `P/hy-mv-01/shape.glb` |
| TRELLIS model and render | `P/tr-01/raw.glb`, `P/renders/tr-01.png` |
| Noisy views before the fix | `P/checkpoint-2026-12-13/hy-mv-02-views.png` |
| Views after the fix | `P/checkpoint-2026-12-13/hy-mv-03-views.png` |
| Shoe validation GLB, render, log | `/private/tmp/claude-501/s/262927038571/scratchpad/shoe-macos27.{glb,png,log}` |
| Debug scripts (capture, compare, scheduler trace, MPS repro) | `/private/tmp/claude-501/s/262927038571/scratchpad/unetdiag/` |
| The fix | `/Users/dentonzhao/personal/gen3d/hunyuan3d-mlx/hy3dgen/texgen/utils/multiview_utils.py` |
| Run wrapper (`--raster` flag) and backup | `/Users/dentonzhao/personal/army-miniatures/blood-elves/out-gen3d/tools/hy_run.py`, `hy_run.py.bak` |
| Blender preview script | `/Users/dentonzhao/personal/army-miniatures/blood-elves/out-gen3d/tools/preview.py` |

**Commands to reproduce the current result** (run from `.../blood-elves/out-gen3d`):

```
~/personal/gen3d/hunyuan3d-mlx/.venv/bin/python tools/hy_run.py paladin/hy-mv-03 \
  --front paladin/inputs/front.png --back paladin/inputs/back.png \
  --paint-only --raster mtl --dump
blender --background --python tools/preview.py -- paladin/hy-mv-03/paint.glb paladin/renders/hy-mv-03.png
```

## Open questions and candidate next steps

The pipeline is unblocked; the open choice is whether to polish the texture or move the current model into Blender first. These candidates are for assessment, not decided.

**Candidate next steps:**

1. **Take `hy-mv-03/paint.glb` into Blender** for the miniature: scale to the army's base size, mount on a base, clean up and decimate, check it is watertight for printing. Reuse the existing assets in `army-miniatures/assets/` (humanoid and horse base meshes).
2. **Retry two-reference painting** (front + back) now that the bug is fixed, to fix the skin-toned back of the hair. `hy_run.py --paint-refs front,back` exists. Paint 2.0 expects one reference, so the result is uncertain.
3. **Try Paint 2.1 PBR** (`hunyuanpaintpbr`, MLX profile `paint-pbr-2.1`), which adds a DINO image encoder and multi-view attention and may handle the back better. Untested on this machine.
4. **Raise texture resolution** from 1024 to 2048 for sharper face and armour detail, at more paint time.
5. **Profile the paint stage.** About 240 of 280 s is outside the UNet; finding what runs on CPU would cut iteration time.
6. **Commit the fix** in hunyuan3d-mlx, also patch `hy3d_mlx_comfyui/vendor/`, and consider reporting the MPS bug upstream to PyTorch.
7. **Re-run the PyTorch paint backend** with the fix as a cross-check; it previously died with a 22.5 GB MPS allocation, so it may need attention slicing.

**Open questions:**

- Is a printed miniature the target (needs watertight, solid geometry and the texture only as a painting guide), or a textured digital model?
- Does the texture matter for a miniature that will be hand-painted, or is shape quality the priority? If shape matters most, compare the Hunyuan shape (`hy-mv-01`) against TRELLIS shapes, checking whether trellis2mlx can take more than one view.
- The trellis2mlx shoe run reported metallic ≈ 1.0 and roughness ≈ 1.0 everywhere. Is that a decoder or channel-order bug?
- Should the Metal remesh path in trellis2mlx (now buildable) replace the default `generate.py` cleanup? Its smoke test needs a git checkout and a backend manifest.
