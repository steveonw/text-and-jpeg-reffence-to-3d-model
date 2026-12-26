# CPU3D Hybrid v1.8 — registered multi-view rings

December 26, 2026 | Project owner: steveonw

## Stable release

Creator-approved optional curvature refinement for the existing cross-section loft method. Preserve parts-first construction, cross-section lofting, FastCut, local SDF carving, original Studio CPU preview and vertex-color exporter, v1.7 face hybrids and embedded UV textures, Hand E, supported drape, hair helpers, master reference and three-point orientation. The original Studio rasterizer and independent CPU3D Python renderer are unchanged. This is not a fifth construction method, an automated reconstruction engine or a new acceptance gate.

## Use

1. Start from a locked visual master, including when starting from a text prompt. Generate/acquire compatible targeted views only where useful. Match physical section heights, centers, scale, orientation and approximate yaw.
2. Trace shared section rings from front/profile and use reliable oblique silhouettes to constrain curvature between them. Omit hidden or contradictory edges. Split branches, joints and occluding parts before fitting.
3. Use `scripts/stable/ring_fit.py` in the canonical skill (or `kit/hybrid_v1/ring_fit.py` in the older modeling repository). It fits rounded cross sections to registered bounds, with smoothed curvature by default, yielding existing loft profiles. Existing sculpt relief can be preserved using baseline support observations; no new dependency beyond NumPy/SciPy and the existing loft helper.
4. Finish geometry and local UVs as before. Reopen the actual GLB; inspect front, profiles, both 45-degree views, rear and clay, and perform at most two purposeful local repairs. Prefer a visually better original over numerically tighter but unattractive fitting.

Self-test: `python scripts/stable/ring_fit.py` (canonical repository). Synthetic input: 18 observed edges, default softened fitting reduced mean absolute support error from 0.010344 to 0.002012 local units; 6,912 triangles in the test mesh. This tests the implementation, not real-world reconstruction.

## Controlled private-art experiments

| Test | Cardinal/grid baseline | Registered rings | Interpretation |
|---|---:|---:|---|
| Character selected oblique contour MAE | 7.82 px | 0.68 px exact; 2.48 px softened | Soft variant visually preferred; exact fit sharpened jaw/cheeks |
| Character model triangles | 89,078 | 89,078 | No increase in this comparison |
| Text-prompt seated fox torso oblique contour MAE | 13.68 px | 6.30 px softened | 53.9% lower error against the selected artwork |
| Fox triangles before final camera repair | 191,808 | 192,424 | 0.32% increase |

Character yaw was estimated at 30.45 degrees; fox yaw at 34.41 degrees, not calibrated cameras. Rear/occluded shape remains inferred. The character exact numerical fit was not the final recommendation. The fox began with a generated reference from a text prompt; then the model was built and camera-checked. The final repaired fox export had 198,008 triangles and 26 named modules. In a single fox run geometry/fit/export took 1.17 s (grid) and 0.69 s (rings); import/warmup differed, and timings exclude art creation, annotation and code authoring, so no speedup claim. Final six-second 640x720, 72-frame CPU orbit render and encode took about 2.35 s after loading. These are local experiments, not standardized performance tests or independent accuracy measurements.

## Boundaries

Registered rings constrain visible rounded shape; they cannot recover hidden concavities, calibrate inconsistent art, certify metric shape or replace anatomy/feature sculpting. No new rigging, printability, lighting, animation or evidence-led reconstruction claims. Historical H/NS research remains separate. v1.7 face/texture results remain available in [CPU3D_HYBRID_V1_7.md](CPU3D_HYBRID_V1_7.md). Private pictures, meshes and camera videos are not published.
