# CPU3D Hybrid v1.2 — local multi-view refinement

2026-12-25 | Creator-approved production workflow update. **The canonical portable skill now lives in [cpu3d-ai-skill-and-workflow](https://github.com/steveonw/cpu3d-ai-skill-and-workflow)**.

This is an agent/workflow revision, not an engine version change. The four construction methods (parts, continuous cross-section lofts, FastCut and original local SDF carving), original Studio rasterizer and existing legacy H/NS evidence protocols remain unchanged. The production route remains reference-first, editable named GLB construction, actual-export preview, and bounded visual repair.

## What changed

- At least one inspected whole-object reference for every artistic build. Additional consistent whole views when useful.
- Prefer two or three localized reference views for geometrically difficult parts; use front/profile outlines and corresponding landmark depths/dimensions to inform existing construction methods. Preserve identity, scale and attachment anchors. Do not demand multiple pictures for every simple part or treat generated art as calibration.
- Inspect actual exported geometry from direct, side/rear and both front 45-degree oblique angles for complex objects; move the camera to difficult parts and verify physical interaction, clearance and attachment. Use neutral/clay checks when color may hide shape.
- One bounded repair pass, preserve untouched modules and the previous valid asset, recheck matched cameras, disclose unresolved issues. No endless repair/gate cycle.

The earlier Fen artistic test informed this change. It retained 24 named mesh groups byte-for-byte in primitive data, rebuilt local head/neck, hands, boots and pouch using three generated detail views per category, and checked 26 matched cameras plus 15 matched neutral geometry cameras per version. Approximate fit to the generated design targets improved for head profile, boot and pouch; hand thickness did not improve. The model increased from 658,918 to 1,142,562 triangles. Those are fit-to-input rather than independent reconstruction measurements. See the [experiment notes](https://github.com/steveonw/cpu3d-ai-skill-and-workflow/blob/main/docs/FEN_LOCAL_MULTI_VIEW_EXPERIMENT.md) for limitations, ratios and timing. No private art or models are published. The existing four-method smoke passed when adopting v1.2 (six named modules, 15,452 triangles, unchanged source and successful actual export preview).

## Repository roles

- [Canonical skill and workflow](https://github.com/steveonw/cpu3d-ai-skill-and-workflow): complete portable skill, unchanged construction scripts, optional Reference-to-3D Studio dependency, reference and camera guidance, workflow and experiment notes.
- [Reference-to-model research](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model): historically established utilities and construction/evidence research.
- [Python CPU3D engine](https://github.com/steveonw/cpu3d-phyon): renderer, camera tooling and renderer experiments.

The [v1.1 checkpoint](CPU3D_HYBRID_V1_1.md) and [v1.0 checkpoint](CPU3D_HYBRID_V1.md) are preserved. Production artistic delivery is separate from measured reconstruction; the evidence-led original recommendation rule remains unchanged. The renderer research checkpoint remains experimental and separate; do not resume/promote it without the creator's direction.
