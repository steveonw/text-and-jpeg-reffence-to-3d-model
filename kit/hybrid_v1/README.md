# CPU3D Hybrid portable utilities (compatible directory name)

Current production skill: [CPU3D Hybrid v1.9.6](https://github.com/steveonw/cpu3d-ai-skill-and-workflow), with [release/test notes](https://github.com/steveonw/cpu3d-ai-skill-and-workflow/blob/8e5357efa75fc2f30b817a087ab2a1f091d8f52d/docs/CPU3D_HYBRID_V1_9_6.md). This portable historical kit is not the canonical current skill and is unchanged.

**Current agent workflow: v1.8.** The four construction utilities and original raster remain unchanged. Read the [canonical skill repository](https://github.com/steveonw/cpu3d-ai-skill-and-workflow), [v1.8 handoff](../../docs/CPU3D_HYBRID_V1_8.md), [v1.7 handoff](../../docs/CPU3D_HYBRID_V1_7.md), and [face hybrid guide](face-hybrid.md). Optional orientation.py, uv_local.py, character_refine.py, garment_drape.py and hair_locks.py remain available. Optional Claude-contributed face_kit.py, textured.py, preview_uv.py and raster_uv.cpp support donor anatomy, mixed embedded image and vertex-color modules, and per-pixel base-color preview. Choose the likeness-first grafted sculpt or topology-preserving donor when useful; retain better originals. Optional ring_fit.py provides softened registered multi-view curvature for existing cross-section lofts; see [multi-view rings](multi-view-rings.md). No new acceptance gates; use at most two purposeful local repairs. Original vertex-color exporter and Studio preview unchanged.

Dependency setup (Python 3.10+): pip install numpy scipy Pillow vtk. Install a C++17 compiler available as c++ (Linux/macOS compatible) and FFmpeg with libx264. VTK is required for carving, optional supported drape and hair filling, not previewing. Layered FastCut requires system GEOS >= 3.10 (libgeos_c.so.1 with constrained Delaunay triangulation); row shells require NumPy only. No GPU is needed. The original raster is compiled into a temporary shared library. The scripts expect static triangle GLB 2.0 with embedded buffers/images and no required extensions, skinning, morph targets, or compressed primitives.

Run a quick original fixture check:

    python kit/hybrid_v1/smoke.py --out /tmp/cpu3d-hybrid-test

Run the new four-method fixture (with VTK and GEOS available):

    python kit/hybrid_v1/smoke_four_methods.py --out /tmp/cpu3d-four-method-smoke

Optional donor/texture fixtures and per-pixel check:

    python kit/hybrid_v1/face_kit.py /tmp/face-fixture.glb
    python kit/hybrid_v1/textured.py /tmp/texture-fixture.glb
    python kit/hybrid_v1/preview_uv.py --selftest

Optional registered ring fit check:

    python kit/hybrid_v1/ring_fit.py

Preview your own GLB:

    python kit/hybrid_v1/preview.py model.glb --out preview --frames 72

Hero, side, rear, clay PNGs, 8-second MP4 and audit.json are written to the output directory. --frames 0 saves stills only. --mode unlit is the original RGB raster; shaded adds simple directional shading. No PBR/transparency/animation. The source file is unchanged. For fine embedded base-color texture detail only, run `python kit/hybrid_v1/preview_uv.py model.glb --out uv-preview --frames 0` (optional, separately labeled).

Use parts.py from a design-specific Python script (grp, add, tube, lathe_rows, ellipsoid, capsule, etc.). RGB values are 0–255 sRGB; input geometry uses Z-up and export is glTF Y-up. Each named group becomes an editable mesh node; overlapping solids are not automatically united. carve.py builds a mesh from a local positive-inside field with padded axes and positive-inside cutters. See smoke.py for a worked example. These helpers do not autonomously make a model from a prompt. The added loft.py supplies radial cross-section profiles and curved elliptical sweeps. fastcut.py supplies real layered planar cuts and two-surface row relief. Choose locally; retain original SDF for complex 3D cavities. See [four-method construction](four-method-construction.md) and [CPU3D Hybrid v1.1](../../docs/CPU3D_HYBRID_V1_1.md). The [v1.0 checkpoint](../../docs/CPU3D_HYBRID_V1.md) remains available.
