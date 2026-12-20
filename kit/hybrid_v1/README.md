# CPU3D Hybrid v1.0 portable utilities

Dependency setup (Python 3.10+): pip install numpy scipy Pillow vtk. Install a C++17 compiler available as c++ (Linux/macOS compatible) and FFmpeg with libx264. VTK is required for carving, not previewing. No GPU is needed. The original raster is compiled into a temporary shared library. The scripts expect static triangle GLB 2.0 with embedded buffers/images and no required extensions, skinning, morph targets, or compressed primitives.

Run a quick original fixture check:

    python kit/hybrid_v1/smoke.py --out /tmp/cpu3d-hybrid-test

Preview your own GLB:

    python kit/hybrid_v1/preview.py model.glb --out preview --frames 72

Hero, side, rear, clay PNGs, 8-second MP4 and audit.json are written to the output directory. --frames 0 saves stills only. --mode unlit is the original RGB raster; shaded adds simple directional shading. No PBR/transparency/animation. The source file is unchanged.

Use parts.py from a design-specific Python script (grp, add, tube, lathe_rows, ellipsoid, capsule, etc.). RGB values are 0–255 sRGB; input geometry uses Z-up and export is glTF Y-up. Each named group becomes an editable mesh node; overlapping solids are not automatically united. carve.py builds a mesh from a local positive-inside field with padded axes and positive-inside cutters. See smoke.py for a worked example. These helpers do not autonomously make a model from a prompt. The full artistic workflow is described in [CPU3D Hybrid v1.0](../../docs/CPU3D_HYBRID_V1.md).
