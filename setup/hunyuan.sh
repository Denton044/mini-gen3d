#!/bin/sh
# Build the Hunyuan3D environment mini-gen3d calls for shape and paint inference (Apple silicon, macOS 27).
#
#   setup/hunyuan.sh            clone (if needed) to $MG_HUNYUAN (default ~/personal/gen3d/hunyuan3d-mlx), patch, venv
#
# Written from the record of the working machine (paladin checkpoints, 2026-12-13): M3 Max 36 GB, macOS 27.2.1,
# Xcode 27.2 with the Metal Toolchain pinned to build 27B47. It has not been run on a clean machine yet.
# Steps:
#  1. hunyuan3d-mlx at commit 27b277e (github.com/shivampkumar/hunyuan3d-mlx).
#  2. patches/hunyuan-mlx-mps-noise-schedule.patch: torch 2.11 on MPS used sigma 4096 on every scheduler step,
#     so every paint run was noise; the patch keeps the scheduler sigmas on the device.
#  3. .venv with Python 3.14 and the exact package versions in hunyuan-freeze.txt (unpinned transformers breaks the
#     shape model's image encoder; OpenCV 5 has no macOS wheel).
#  4. The four Metal libraries (mtlbvh, mtldiffrast, mtlmesh, mtlgemm) if `xcrun metal` works; otherwise the CPU
#     rasterizer in custom_rasterizer_cpu (then use raster "cr" in character.json).
#     Metal Toolchain: xcodebuild -showComponent MetalToolchain names the build Xcode expects; if
#     `xcodebuild -downloadComponent MetalToolchain` fails, add -buildVersion <that build>.
#  5. The MPS regression check (mg/scripts/hunyuan/mps_regression.py) must pass before any paint inference.
# Model weights download from Hugging Face (tencent/Hunyuan3D-2mv, tencent/Hunyuan3D-2) on first use.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
HY=${MG_HUNYUAN:-$HOME/personal/gen3d/hunyuan3d-mlx}
COMMIT=27b277eced5770a0c859206728fbbbe9f6f330cb
if [ ! -d "$HY/.git" ]; then
  git clone https://github.com/shivampkumar/hunyuan3d-mlx.git "$HY"
  git -C "$HY" checkout -q $COMMIT
fi
HEAD=$(git -C "$HY" rev-parse HEAD)
[ "$HEAD" = "$COMMIT" ] || echo "warning: $HY is at $HEAD, expected $COMMIT"
if git -C "$HY" apply --check "$HERE/patches/hunyuan-mlx-mps-noise-schedule.patch" 2>/dev/null; then
  git -C "$HY" apply "$HERE/patches/hunyuan-mlx-mps-noise-schedule.patch"; echo "patch applied"
elif git -C "$HY" apply --reverse --check "$HERE/patches/hunyuan-mlx-mps-noise-schedule.patch" 2>/dev/null; then
  echo "patch already applied"
else
  echo "error: the noise-schedule patch neither applies nor is applied: check $HY by hand"; exit 1
fi
[ -x "$HY/.venv/bin/python" ] || uv venv --python 3.14 "$HY/.venv"
uv pip install --python "$HY/.venv/bin/python" -r "$HERE/hunyuan-freeze.txt"
if xcrun metal --version >/dev/null 2>&1; then
  for lib in mtlbvh mtldiffrast mtlmesh mtlgemm; do
    uv pip install --python "$HY/.venv/bin/python" --no-build-isolation -e "$HY/libraries/$lib"
  done
  echo "Metal libraries built: raster 'mtl' (GPU) available"
else
  echo "no Metal compiler: building the CPU rasterizer; set raster \"cr\" in character.json stages"
fi
uv pip install --python "$HY/.venv/bin/python" --no-build-isolation "$HERE/custom_rasterizer_cpu"
MG_HUNYUAN="$HY" "$HY/.venv/bin/python" "$HERE/../mg/scripts/hunyuan/mps_regression.py" "${TMPDIR:-/tmp}/mg-mps-regression.json" \
  && echo "MPS regression check passed" || { echo "MPS regression check FAILED: do not run paint inference"; exit 1; }
