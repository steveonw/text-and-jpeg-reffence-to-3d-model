#!/usr/bin/env bash
# Fetch the two things too big to keep in git:
#   - Depth Anything V2 Small as ONNX (99 MB, Apache-2.0), used by the depth step
#   - cpu3d (github.com/alparn/cpu3d), the JavaScript software renderer, pinned to the commit we used
# Run from the repo folder:  bash tools/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p models vendor
M=models/depth_anything_v2_small.onnx
if [ ! -f "$M" ]; then
  echo "Downloading Depth Anything V2 Small (ONNX)..."
  curl -L --fail -o "$M.part" https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
  mv "$M.part" "$M"
fi
want=afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c
got=$(sha256sum "$M" | cut -d' ' -f1)
[ "$got" = "$want" ] && echo "depth model OK" || echo "WARNING: depth model checksum differs from the one used here ($got)"

if [ ! -d vendor/cpu3d ]; then
  git clone https://github.com/alparn/cpu3d vendor/cpu3d
  git -C vendor/cpu3d checkout 122de8a
fi
echo "cpu3d at $(git -C vendor/cpu3d rev-parse --short HEAD)"
# rembg downloads its small u2netp cut-out model (about 4.6 MB) on first use.
