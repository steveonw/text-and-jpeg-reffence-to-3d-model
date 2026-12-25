# CPU3D Hybrid v1.1 — four-method stable production workflow

2026-12-25 | Project creator approved production promotion; prior v1.0, evidence-led research and renderer runtime preserved.

## Decision

Build original useful, editable static 3D assets and scenes using one inspected visual reference per new artistic build (supplied first; otherwise generated or permitted). One overview may guide a scene; extra views are optional. Preserve accepted references and versions. Named parts remain primary. Pick methods by module, not one approach for the whole object:

| Method | Use |
|---|---|
| Parts | Discrete assemblies, hardware, limbs, wings, teeth, props and scene construction |
| Cross-section lofts | Continuous organic forms, curved/elliptical sweeps, tapered hulls and section-defined carriers |
| FastCut | True 2.5D through-cuts, shallow recesses, planar profiles and repeated armor/details; fit and conform to carriers |
| Original local SDF carving | Complex 3D recesses, expressive organic irregularities, face masks, cavities and fine precision |

No requirement to use every method. FastCut and cross-section lofts complement, not replace, the original carver. GEOS is optional for the layered profile method (requires system libgeos_c.so.1 with constrained Delaunay triangulation, GEOS >=3.10); if unavailable or unsuitable, use parts or local SDF. VTK is needed only for SDF. Neither loft nor FastCut is a general-purpose 3D boolean solver. Retain real 3D geometry and named modules; overlapping solids and intentional open sheets are acceptable for visual assets.

Use unchanged parts.py, carve.py, native.py, raster.cpp and preview.py. New reusable loft.py (straight radial sections and curved Sweep), fastcut.py (layered planar cuts and row-shell relief), smoke_four_methods.py, and [construction guide](../kit/hybrid_v1/four-method-construction.md) live beside the previous portable helpers. The established kit directory name remains for compatibility. These are authoring utilities, not automatic prompt-to-mesh neural inference.

Preview the actual GLB with the original deterministic Studio CPU raster. Inspect recognizable anatomy, reference match, contacts/clearances, and hidden angles where useful. One bounded correction and delivery; no research gate escalation for routine art. Serious export failure must be fixed or disclosed. For explicit measured reconstruction, preserve original recommendation on failed required evidence gates, and label artistic alternatives. No new H/NS milestone.

## Evidence from isolated experiments

All timings are local execution of already-authored procedural code, excluding reference generation and AI design/authoring. Earlier comparisons used eight available affinity slots, sequential VTK; local construction medians are not end-to-end model-generation or universal CPU speed claims.

**FastCut:** on individual face relief, vent and window fixtures, compared with original SDF: 19.4 vs 693.8 ms (41,212 vs 345,532 triangles); 26.0 vs 40.7 ms (884 vs 53,244); 11.1 vs 250.3 ms (252 vs 238,368). Different discretizations and appropriate 2.5D shape assumptions, not proof of geometric equivalence. Equal-pitch face row shell was 77.6 ms and 161,612 triangles.

**Cross sections:** fox core compared with original parts and 8 mm/5 mm SDF sampled from the same section profile. Balanced loft: 23.7 ms, 18,432 triangles, 99.950% mean mask IoU and 0.248 mm mean first-hit depth error across four synthetic views; SDF 8 mm: 199.8 ms, 57,660 triangles, 99.687% and 0.336 mm; SDF 5 mm: 682.3 ms, 147,656 triangles, 99.853% and 0.129 mm. These metrics compare to an authored section profile, not real anatomic ground truth; profile preparation is additional. Precision loft: 119.9 ms, 73,728 triangles, 99.991% and 0.045 mm. Convex-hull profile extraction may fill concavities.

**Four-method dragon:** reference-guided original 24 named modules, 415 component pieces, 171,528 vertices, 340,380 triangles, 10,281,660-byte GLB. Parts: 136 pieces, 108,016 triangles, 0.259 s; section lofts: 5 pieces, 40,448 triangles, 0.086 s; FastCut: 273 pieces, 83,712 triangles, 0.190 s; original local SDF skull with five cutters: 1 piece, 108,204 triangles, 0.520 s. Geometry wall time 1.057 s, GLB export 0.057 s. 640x400 actual-GLB preview median 42.1 ms/frame single native render worker; 96-frame 960x640 8-second orbit rendered/encoded in 7.24 s (FFmpeg two threads). One correction pass conformed plate templates to curved lofts. No matched whole-dragon SDF comparison, so no overall speedup claim. Artistic inference, simpler stylized face than reference, intentionally open double-sided wing membranes, overlapping components, no rig, no global watertight union. Per-module edge audit: no nonmanifold or inconsistent two-face edges, wing boundaries intentional; four near-degenerate skull triangles. Private references and output models remain private.

## Promotion verification

Run from the repository root:

    python kit/hybrid_v1/smoke_four_methods.py --out /tmp/cpu3d-four-method-smoke
    python kit/hybrid_v1/smoke.py --out /tmp/cpu3d-original-smoke

New fixture: six named modules, 15,452 triangles, valid finite geometry, closed indexed surfaces for tested loft/profile/carve modules, 1,097 removed SDF stock samples, exact actual GLB reread count, unchanged source, original raster preview. Previous fixture: four modules, 55,528 triangles, successful readback and 16-frame MP4. Both passed locally. Raster SHA-256 remains e237c2c0ddc755ed1d596df3468f259b0eb21ee0b7ca0af6abc99dbdc490dcd5. This is targeted smoke testing, not a full repository/engine regression or certification.

The existing v1.0 checkpoint remains historical: [v1.0](CPU3D_HYBRID_V1.md). Rendering research stays separately experimental; this release does not promote any renderer experiments. No proprietary assets, private artwork, or authored models were published.

Companion engine: https://github.com/steveonw/cpu3d-phyon
