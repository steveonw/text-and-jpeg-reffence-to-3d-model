# CPU3D model construction research roadmap — 2026-12-25

**Status: experimental ideas checkpoint, not production changes.** Preserve the [frozen Hybrid v1.0 workflow](CPU3D_HYBRID_V1.md) and its original Studio raster. This document is a bookmark for a future session, not authorization to implement, promote, or start an indefinite refinement loop. The goal is reliable prompt/reference-to-3D production of visually convincing, usable, editable assets on an ordinary CPU. Keep at least one inspected reference for artistic builds, parts as the default, localized carving for difficult geometry, real GLB export and bounded visual review.

## Why this direction

Instead of treating every shape as a uniform volumetric problem, allocate construction work to the actual geometric complexity. Use the least expensive representation that meets the visual and functional requirements. This parallels the project's adaptive lighting work: spend computation where it changes the result. See [renderer research checkpoint](CPU_RENDERER_EXPERIMENTS_2026_12_21.md) for a separate line of research; do not confuse modeling speed with lighting speed.

## FastCut: experimental evidence already obtained

Three matched local modules were tested against the existing SDF carve routine (same inferred/analytic geometry targets). The experimental path builds a closed row-sampled depth shell for a face, and uses constrained planar profiles with layered depths for blind recesses and through-openings. Arbitrary volumetric carving remains available as fallback.

| Local module | Existing / FastCut build (ms) | Build speedup | Existing / FastCut triangles | Original Studio isolated render (ms/frame) |
|---|---:|---:|---:|---:|
| Character face mask | 693.80 / 19.39 | 35.78x | 345,532 / 41,212 | 33.05 / 9.49 |
| Industrial starship vent | 40.66 / 25.96 | 1.57x | 53,244 / 884 | 7.65 / 4.41 |
| Image-derived window frame | 250.30 / 11.08 | 22.59x | 238,368 / 252 | 12.91 / 1.55 |

Combined triangle count: 637,144 to 42,348 (93.35% fewer). At equal nominal 0.85 mm face sampling pitch, the alternative built in 77.62 ms with 161,612 triangles, and front-depth MAE against the shared intended surface improved from 0.04291 to 0.02064 mm. At coarser sampling, FastCut MAE was 0.06971 mm (worse than SDF but much lighter). Vent depth MAE fell from 1.860 to 0.0169 mm; its sharp flat-normal edges differ visually from rounded SDF. Both window variants retained 12 real through-openings; alternative pane-opening IoU 100% against extracted rectangles. Window dimensions/depth are assigned, not surveyed. All six pre-normal-split meshes had zero boundary/nonmanifold/misoriented edges; this is not a full self-intersection or printability certificate.

Timing: warm medians of three local construction repetitions including edge audit, excluding reference preparation, export and rendering. Eight CPU affinity slots available, VTK Sequential backend, one BLAS thread. Rendering is a separate 640x400 single-worker native Studio test of already-loaded isolated modules, 12 matched angles x three repetitions, excluding disk and encoding. These are not whole-scene performance or real-world reconstruction accuracy claims. The first experimental vent implementation was slower before an edge-assembly fast path and hard-edge normal correction. The full plain-text code/results handoff, comparison render and three candidate GLBs were retained separately in the project owner's saved files; this note is a roadmap and summary, not the runnable FastCut implementation. Production code and source models were unchanged.

## Candidate experiments (not yet run)

| Idea | Method | Expected benefit / risk |
|---|---|---|
| Adaptive carving and mesh density | Sample more densely near high curvature, depth discontinuities, eyes, lips, seams, holes and silhouette; use coarse cells in smooth areas. Balance adjacent levels and stitch shared boundaries without cracks. | Detail where needed and lower memory/triangle count; watch for missing thin features, T-junctions and normal seams. |
| Cross-section construction | Derive ordered 2D cross-sections with consistent landmarks and loft closed surfaces; subdivide where curvature or section changes require it. | Efficient limbs, animals, curved hulls and other organic geometry; topology changes or unreliable profiles require fallback. |
| Image-derived surface relief | Use reference-supported shallow depth fields or profile extrusions for armor panels, cloth seams, embroidery, brick/stone details; use actual height geometry only when the silhouette or lighting requires it. | Better local detail without filling a large volume; a shaded RGB pixel alone does not establish geometry or physical depth. |
| Reusable parts | Store parametric parts with named anchors, bounds, scale, material and optional variants. Transform and adapt rather than rebuild. | Faster scene composition and consistency; avoid obvious repetition and wrong attachment/contact. |
| Geometry instancing | Share mesh/material data between many independently positioned assembly nodes (trees, foliage, furniture, repeated architecture). Keep distinct per-instance transforms. | Smaller assets/memory and potentially better renderer throughput; verify actual runtime sharing, correct transforms and culling; no claim of automatic speedup. |
| Local geometry refinement | Inspect matched rendered views or contact checks, repair only a named defective region, render again and compare. | Less rebuild work; preserve unrelated parts and a reversible original. Keep correction attempts bounded, not an endless gate loop. |
| Procedural detail layers | Separate structural volumes, medium-size forms and fine decoration; make details optional by distance or output purpose. | Controllable mesh complexity, scene reuse and possible LOD; check close-up silhouettes and material transitions. |

## Priority when the creator decides to resume

1. **Adaptive carving / variable density.** First test the existing face field (coarse forehead and cheeks, fine eyes/nose/lips), then the hard-surface vent (protect edges and thin walls). Compare uniform SDF, uniform FastCut and adaptive FastCut at matched error and matched time. Start with deterministic local refinement, not a complete adaptive Boolean engine.
2. **Cross-section construction.** Test one organic part with a known target and an existing reference-built animal/limb; compare against a regular SDF carve.
3. **Surface relief.** Test a jacket/armor detail and an architectural material detail; compare using the original renderer and close-up views.
4. **Reusable parts and instancing.** Test on an existing forest/scene: same visible content, repeated assets vs shared meshes, same camera path. Measure geometry/GLB size, memory, construction time, load time and per-frame rendering independently.

Local refinement and procedural detail layers are additional research items; use them only when useful, rather than making every asset pass more gates.

## Experimental protocol and stopping rule

- Keep the installed skill, production renderer, original models, and stable source files unchanged; work in isolated experiment directories. Do not replace any baseline outputs. Treat results as proposals, not automatic promotions.
- Compare identical design targets, transforms, materials, camera and scene. Record resolution, workers, backend, warm-up/repetitions and timing scope. Use actual GLB readback and matched stills/turntables.
- Measure construction time, triangle/vertex/file counts, memory if relevant, silhouette/opening overlap, depth error against the shared target, edge/manifold/degeneracy checks, visual seams, sharp feature preservation and real render timings. Explicitly distinguish inferred targets from measured physical evidence.
- Check close-ups and at least one alternate angle; inspect the result before declaring success. A lower triangle count does not alone establish a better model.
- Perform one bounded correction where clearly beneficial; report failure/limitations honestly rather than chasing perfection. Retain the original recommendation whenever a consistency gate fails. Stop after the planned tests and discuss direction with the creator.
- These techniques individually have precedents in computer graphics; this roadmap investigates how to combine them in the project's AI-directed CPU-first workflow. No claim of novelty or superiority over external systems is established here.
