#!/usr/bin/env bash
# Fetch the optional depth model for carving. Rendering alone needs neither download.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--node" ]; then
  mkdir -p vendor
  if [ ! -d vendor/cpu3d ]; then
    git clone https://github.com/alparn/cpu3d vendor/cpu3d
    git -C vendor/cpu3d checkout 122de8a48c802065fd8a606f075f2939429d155e
  fi
  echo "Reference cpu3d at $(git -C vendor/cpu3d rev-parse --short HEAD)"
  exit 0
fi
if [ "$#" -ne 0 ]; then
  echo "Usage: bash tools/setup.sh [--node]" >&2
  exit 2
fi

mkdir -p models
M=models/depth_anything_v2_small.onnx
if [ ! -f "$M" ]; then
  echo "Downloading Depth Anything V2 Small (ONNX)..."
  curl -L --fail -o "$M.part" https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
  mv "$M.part" "$M"
fi
want=afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c
got=$(sha256sum "$M" | cut -d' ' -f1)
[ "$got" = "$want" ] && echo "depth model OK" || echo "WARNING: depth model checksum differs from the one used here ($got)"

# rembg downloads its small u2netp cut-out model (about 4.6 MB) on first use.
