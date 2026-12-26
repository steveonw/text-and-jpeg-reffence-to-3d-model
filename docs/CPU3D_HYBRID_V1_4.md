# CPU3D Hybrid v1.4 - production handoff
December 25, 2026 | Project owner: steveonw

## Release decision
Freeze the existing four construction methods and original Studio rasterizer. Keep the master reference, parts-first approach, local hard-part references, sculpting, UV and actual-export camera inspection from v1.3. Add reusable three-point orientation for complex/direction-sensitive modules and optional local hybrid UV transfer, not a fifth construction engine, a new renderer, or an additional acceptance gate. Deliver usable artistic models; avoid endless optimization. The evidence-led reconstruction lab remains separate, with original preferred when a required evidence gate fails.

## Production workflow
1. Inspect one locked whole-object/scene master picture before building. Use it as input for derived references. Acquire more only to resolve consequential details; ensure consistent identity and scale. Face: hair-back neutral, both obliques, profile. Hand: neutral flat spread fingers, palm, dorsal and side.
2. Plan named parts, units, interfaces, root frame and local frames where orientation is ambiguous. O = pivot, F = front/palm direction, U = independent up/finger direction; record three non-collinear corresponding points. Right = up cross front. Do not infer wrist roll from one axis. Prefer a wide baseline. Author Z-up, front -Y; export glTF Y-up, +Z front by (x,y,z)->(x,z,-y) once.
3. Parts primary; use curved section lofts for organic contours, FastCut for planar profiles/relief/through-holes, local SDF for difficult genuine 3D recesses/organic transitions. Sculpt hard modules in neutral local pose. Preserve editable names and unchanged parts.
4. Finalize relief and topology before color. Use local UV charts, projection and/or inverse landmark-guided piecewise affine warp. Feather masked reference patch into the base material; unsupported sides inferred. Finish UV before rigidly posing hands and other modules. Transform vertices or node, never both. Record coordinates/space in metadata; keep optional visible orientation markers only in a diagnostic copy.
5. Export named GLB, actual hero and orbit. Default clean original Studio CPU rasterizer; label a per-pixel textured inspection renderer separately. Inspect front, back, profiles, both +/-45 degree views, local close-ups/clay, and contact. For an occluded palm inspect the isolated actual exported part and separately check assembled contact.
6. One bounded targeted repair, update affected UV, repeat same camera views, keep better valid output. Disclose inference, anatomy/seams and lack of rigging or print certification.

## Evidence: Iona controlled experiment
Adult alpine survey engineer; 1.72 m artistic scale. Master front/profile/back, master-derived head and flat hand detail pictures. Root and eight local groups (head, collar, belt, pouch, left/right boots, left/right hands). 418,357 triangles, 212,804 vertices, 99 named meshes. Original/triad full pose binary buffer identical, matched 45-degree image RGB max delta zero; exact orientation metadata does not improve already correct geometry.

100 seeded rigid trials x 8 groups, fit only; 0.1 degree / 0.1 mm threshold, single-thread NumPy median per eight-part fit:
- Full mesh: 800/800, 3.888 ms.
- Three mesh landmarks: 800/800, 0.569 ms.
- Three-point frame: 800/800, 0.497 ms (7.82x as fast as full mesh; 12.6% shorter fit than mesh landmarks).
- Axis-only diagnostic: 0/800, 0.773 ms; arbitrary twist unknowable. This is not the ordinary complete-pose baseline.
- Noise stress: independent 0.5 mm jitter, triad median 1.012 deg / p95 1.879 deg; longer mesh landmarks 0.364 deg / p95 1.043 deg. Prefer wider baselines when estimating points. Exact metadata does not have measurement jitter.

UV: two 640x640 charts, seven interleaved warm runs, projection 0.475364 s vs hybrid 0.389984 s (17.96% lower); 33 authored landmark fit residual 9.308 -> 2.846 px (69.43% lower). Those landmarks informed the warp; not independent accuracy, not whole-model speed. Kellan earlier two-chart test: 0.571 -> 0.477 s, 16.5% lower; in-sample residual 9.916 -> 5.540 px. Wrist pivots preserved at 90-degree roll. Fox: 800/800 exact anchor/sparse/full fits; medians 0.408/0.463/3.003 ms. Animal root yaw control 72 cases: named points and north-dot equally correct.

Camera found projecting cargo flaps, hard chin-to-neck transition, collar/texture seams, and an occluded palm. Shared bounded fixes: conform pockets, smooth neck, feather face chart, soften hair, add belt loop; inspect isolated actual hand and assembled contact. Clay still reveals approximate facial relief, static fingers, simplified boots/pouch, garment seams and inferred side/back. No automatic anatomical accuracy, rigging, calibrated reconstruction, UV automation or print-readiness claim.
Iona separate per-pixel 120-frame orbit: 640x800, 12 fps, eight configured CPU workers, 6.804 s render+encode excluding setup (not end-to-end generation). Original Studio preview also validated.

## Files and continuation
Canonical portable skill: https://github.com/steveonw/cpu3d-ai-skill-and-workflow . Start with SKILL.md and WORKFLOW.md.

New: references/three-point-orientation.md, scripts/stable/orientation.py, scripts/stable/uv_local.py. Updated SKILL.md, local-multi-view.md, uv-material-finishing.md, agents/openai.yaml. Helpers are optional CPU utilities, not automatic geometry generation. Existing parts.py, loft.py, fastcut.py, carve.py, preview.py and raster.cpp unchanged byte-for-byte.

Validation: skill structure valid; new orientation self-test 800 cases plus bad anchors, UV self-test known affine map plus blend and invalid landmarks; original smoke and four-method smoke passed. Run `python scripts/stable/orientation.py` and `python scripts/stable/uv_local.py` from the canonical repository. Utilities are mirrored in `kit/hybrid_v1/` in the construction repository.

The tests above summarize private design experiments; reference art, models, videos and private replay bundles are not distributed here. These results are not a general benchmark or end-to-end comparison. The separate renderer and evidence-led reconstruction work remain unchanged.

Related repositories:
- https://github.com/steveonw/cpu3d-ai-skill-and-workflow
- https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model
- https://github.com/steveonw/cpu3d-phyon

Next: use v1.4 unchanged in ordinary production. When a concrete defect recurs, inspect actual camera views, obtain useful master-derived references and perform one bounded local repair. Do not restart arbitrary gate refinement.
