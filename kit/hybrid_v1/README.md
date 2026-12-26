# CPU3D Hybrid portable utilities (compatible directory name)

**Current agent workflow: v1.6.** The four construction utilities and original raster remain unchanged. Read the [canonical skill repository](https://github.com/steveonw/cpu3d-ai-skill-and-workflow) and [v1.6 handoff](../../docs/CPU3D_HYBRID_V1_6.md). Optional standalone helpers: orientation.py, uv_local.py, character_refine.py, garment_drape.py and hair_locks.py (Claude's contributed layered hair and braid code). Run each directly with Python for its self-test (drape and filling require VTK). v1.6 retains integrated facial relief, feathered texture, shaped palms, local digit root blending, reference-relative wrist roll and supported drape; adds view-scale checking, support-fit trim, and an optional second targeted repair. Original vertex-color exporter and Studio preview unchanged.

Dependency setup (Python 3.10+): pip install numpy scipy Pillow vtk. Install a C++17 compiler available as c++ (Linux/macOS compatible) and FFmpeg with libx264. VTK is required for carving, optional supported drape and hair filling, not previewing. Layered FastCut requires system GEOS >= 3.10 (libgeos_c.so.1 with constrained Delaunay triangulation); row shells require NumPy only. No GPU is needed. The original raster is compiled into a temporary shared library. The scripts expect static triangle GLB 2.0 with embedded buffers/images and no required extensions, skinning, morph targets, or compressed primitives.

Run a quick original fixture check:

    python kit/hybrid_v1/smoke.py --out /tmp/cpu3d-hybrid-test

Run the new four-method fixture (with VTK and GEOS available):

    python kit/hybrid_v1/smoke_four_methods.py --out /tmp/cpu3d-four-method-smoke

Preview your own GLB:

    python kit/hybrid_v1/preview.py model.glb --out preview --frames 72

Hero, side, rear, clay PNGs, 8-second MP4 and audit.json are written to the output directory. --frames 0 saves stills only. --mode unlit is the original RGB raster; shaded adds simple directional shading. No PBR/transparency/animation. The source file is unchanged.

Use parts.py from a design-specific Python script (grp, add, tube, lathe_rows, ellipsoid, capsule, etc.). RGB values are 0–255 sRGB; input geometry uses Z-up and export is glTF Y-up. Each named group becomes an editable mesh node; overlapping solids are not automatically united. carve.py builds a mesh from a local positive-inside field with padded axes and positive-inside cutters. See smoke.py for a worked example. These helpers do not autonomously make a model from a prompt. The added loft.py supplies radial cross-section profiles and curved elliptical sweeps. fastcut.py supplies real layered planar cuts and two-surface row relief. Choose locally; retain original SDF for complex 3D cavities. See [four-method construction](four-method-construction.md) and [CPU3D Hybrid v1.1](../../docs/CPU3D_HYBRID_V1_1.md). The [v1.0 checkpoint](../../docs/CPU3D_HYBRID_V1.md) remains available.
