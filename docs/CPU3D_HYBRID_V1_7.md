# CPU3D Hybrid v1.7 - production handoff
December 26, 2026 | Project owner: steveonw

## Release decision

Creator-approved stable artistic modeling workflow. Preserve the four construction methods (parts first, cross-section lofts, FastCut, local SDF carving), original Studio CPU raster and vertex-color exporter, prior integrated face, Hand E, supported garment drape, broad hair-lock and braid helpers, locked master, three-point orientation and local UV workflow. Accept optional feature-level face hybrids, embedded UV images and an optional per-pixel base-color preview. The default renderer and separate CPU3D engine remain unchanged. Keep at most two purposeful local repair rounds, stop sooner if usable, retain the original if a variant regresses, and avoid endless perfection gates. Historical H/NS evidence-led reconstruction remains separate.

## Workflow for the next AI

1. Inspect at least one reference and lock the master. Derive compatible local views for difficult anatomy or contact from that same master. Use unobstructed neutral face, flat spread fingers and front/profile/oblique views where useful. Compare view scales before measurement; disclose contradictory or inferred shapes. Do not mandate unnecessary extra images.
2. Name modules and plan scale, interfaces and O/F/U (origin/pivot, front or palm-normal, independent up/finger direction). Author Z-up/front -Y and export once via (x,z,-y) to glTF Y-up/front +Z. Build primary parts, cross-section lofts, FastCut planar detail, and bounded local SDF only where helpful. Keep prior continuous head, selective Hand E roots, reference-directed wrist roll, supported drape and styled hair options.
3. **Face A (likeness-first):** retain the reference-guided integrated sculpt with nose/lips/cheek/brow planes/jaw; locally cut and graft donor eyelid rings, seat separate eyeballs, ears and optionally textured subtle brows. Fit features in the local coordinate frame. Preserve actual boundary-loop order when zipping the cut to the donor (not polar-angle sorting of jagged host edges). Smooth transitions and inspect profile/gaze; preserve the original if it is better.
4. **Face B (topology reuse):** fit the continuous donor face toward the sculpt in the same frame, constrain eyelid/lip opening rings and smooth neighboring displacement, preserve actual donor indices and UVs. Keep mouth opening/interior and appropriate feature contact. This is a lower-polygon option for reusable charts or future expression work; no rig or animation claim. Neither A nor B is required when the simpler existing sculpt is adequate.
5. **Texture after shape:** use master-derived pigment and compatible local charts, mask background/hair, exclude painted eyes/brows when real modules supply them, fill from nearby compatible skin, feather into side/back skin, avoid duplicated painted lips/gaps, and partially remove broad shadows where useful. Preserve B's UV chart, fit A's chart to its sculpt. Clamp face charts/labels and repeat appropriate procedural images on cloth/wood/leather. Optional `textured.py` exports embedded base-color images together with named existing vertex-color parts. Geometry, thickness and relief remain real.
6. Export a real GLB, keep the original Studio preview default. For fine UV pictures, use the optional labeled per-pixel preview (`preview_uv.py`, `raster_uv.cpp`). Inspect the actual export at front, both +/-45-degree views, both profiles and rear; use close-ups and identical clay/color camera positions to diagnose depth vs pigment. Six to eight camera samples can be enough for a first pass; a full orbit video is optional. Check contact and occlusion and isolate an exported part where needed.
7. Make one targeted consequential repair, refresh affected UVs, and inspect the same cameras again. A second is optional for a specific remaining material problem with a plausible repair. Do not reset the budget for another reference or camera. Deliver the best valid export plus known limitations. No new mandatory gates.

## Controlled character experiment (Riven; private art not published)

Both final hybrids start from the same UV-textured bust and retained 35 original body/hair primitive definitions and underlying buffer bytes exactly. The old carved control has different non-face material encoding (vertex color), so clothing differences are not face-method effects.

| Variant | Face triangles | Total triangles | Named nodes | Embedded images | Local hybrid edit (s) |
|---|---:|---:|---:|---:|---:|
| Integrated carved control | 151,334 | 348,750 | 39 | 0 | not comparable |
| Stock donor + prior texture | 22,182 | 248,173 | 43 | 10 | not comparable |
| A: carved + grafted features | 148,826 | 374,033 | 42 | 10 | 3.63 |
| B: deformed donor | 22,182 | 248,173 | 43 | 10 | 1.67 |

Local timings are one run each, atlas and save included, after baseline inputs already existed; not end-to-end speed benchmarks. B uses 85.1% fewer face triangles than A and 33.6% fewer total triangles. The revised A retained two intended eye openings of 88 edges each, zero edges with incidence >2; not watertight. B preserved the original donor face triangle indices and UV coordinates exactly. Sharp normal-direction changes (>90 degrees vs the donor) fell from 420 to 198 after repair; this is a diagnostic, not a proof of folds or their absence. The worst area ratio remained small. Neither model is rigged or expression-tested.

One targeted repair round corrected A's perimeter ordering, adjusted eyelids and gaze, and improved B's mouth projection and feature transition. Same six views in color and clay and eight sampled frames of a 96-frame side-by-side orbit were inspected. Render+encode after scene loading: 17.06 s at 1080x658, 12 fps, 8 s duration; not general renderer performance. A preferred for reference likeness, B for topology/size option; subjective judgment. A retains sharp profile nose, minor eyelid seams and pigment transition, B less natural bridge and sockets. The original still has a more natural eye expression in some views, so retain it as fallback. Accept these limitations rather than chasing perfection.

## Portable files and validation

- Canonical skill: `SKILL.md`, `WORKFLOW.md`, `references/face-hybrid.md`, `references/uv-material-finishing.md`, and optional `scripts/stable/face_kit.py`, `textured.py`, `preview_uv.py`, `raster_uv.cpp` (Claude-contributed tested generic helpers; the subject-specific hybrid construction remains authored by the assistant).
- Portable research kit: same optional helpers in `kit/hybrid_v1/`. No changes to parts, loft, FastCut, carve or original raster.
- Run from the canonical skill root (change prefix to `kit/hybrid_v1/` in the research repository):
  - `python scripts/stable/face_kit.py /tmp/face-fixture.glb` - passed: one 22,182-triangle face, opening/wink checks, exported fixture 64,310 triangles, 11 modules, seven images.
  - `python scripts/stable/textured.py /tmp/texture-fixture.glb` - passed: seamless patterns, UV seam/stretch checks, export/readback; 16,116 triangles, seven modules, five images.
  - `python scripts/stable/preview_uv.py --selftest` - passed: position, bilinear sampling and three wrap modes within 0.01/255; distant textures mip-filtered.
  - `python scripts/stable/smoke_four_methods.py --out /tmp/cpu3d-four-method-smoke` - passed 15,452 triangles, six modules; original raster SHA256 e237c2c0ddc755ed1d596df3468f259b0eb21ee0b7ca0af6abc99dbdc490dcd5.
- Python 3.10+, NumPy/SciPy/Pillow, C++17; VTK for carving, drape and hair filling; GEOS C API >= 3.10 for layered FastCut; FFmpeg for MP4. Art-directed helper parameters, not a neural text-to-3D model.
- Canonical skill: https://github.com/steveonw/cpu3d-ai-skill-and-workflow
- Construction and research kit: https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model
- Separate CPU engine: https://github.com/steveonw/cpu3d-phyon (documentation only in this release).

The optional per-pixel preview is an orthographic base-color inspection tool, not PBR, path tracing, transparency, animation, normal mapping or a lighting change. No new evidence certification, automatic rigging, global automatic UV unwrap, dynamic cloth, print-readiness or metric reconstruction claim. Keep the existing historical releases intact. Do not publish private reference art, GLBs or experiment replay bundles. Use the accepted v1.7 workflow on useful assets, reopening research only for a recurring practical blocker.
