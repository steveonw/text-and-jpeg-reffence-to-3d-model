# CPU3D Hybrid v1.3 - production handoff
**2026-12-25 | Creator-directed stable workflow update, not a geometry-engine or renderer promotion.**

## Start here
- Canonical portable skill: https://github.com/steveonw/cpu3d-ai-skill-and-workflow (read SKILL.md, WORKFLOW.md, references/image-plan.md, references/local-multi-view.md, references/uv-material-finishing.md).
- Construction/reconstruction research: https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model (kit/hybrid_v1 remains compatible).
- CPU engine and renderer research: https://github.com/steveonw/cpu3d-phyon (the separate renderer work stays experimental unless the creator approves a promotion).
- Companion Reference-to-3D Studio is retained for opt-in evidence-led reconstruction. H/NS consistency gates remain in that route; if any required evidence gate fails, retain the original as recommended and label artistic alternatives separately.

## Goal and default operating order
Produce actual usable editable prompt/reference-to-3D models and assembled scenes on CPU, not evidence of measured reality. The assistant authors design-specific geometry with tools; there is no one-click neural 3D generator or required 3D model training. Image generation, if available, is a separate service.

1. Lock one inspected master reference (user-provided preferred); all derived images use the master as image input, not a succession of altered generations. Record identity, proportions, pose, scale, attachment points and unknowns.
2. Build primary named parts first; choose cross-section lofts for continuous tapered shapes and FastCut for suitable 2.5D holes, layers and relief.
3. Flag hard modules. Request enough master-derived local references to clarify the actual geometry; no fixed image quota or cap. Request neutral construction poses when the final pose obscures shape: face hair pulled back, front, profiles and both 45-degree views; hand flat, palm/back/side, all five digits spread apart. Use side depth and silhouettes to drive local sculpting, including bounded original SDF carving where necessary, then fit the part to the original attachment/pose. Do not mistake image consistency for calibration.
4. Assemble and finish surfaces: geometry first, UV/materials second. UV projection and procedural textures are a fifth production capability, not a fifth construction engine. Rebuild affected charts after local geometry repair. Stock parts exporter remains vertex-color based; author a compatible textured GLB when needed. Original Studio CPU raster stays the default; fine texture appearance may need a separately labeled per-pixel UV renderer.
5. Reopen the actual GLB; move a real camera to whole-model and hard-part front, both 45s, profiles and other relevant views. Inspect clay/neutral geometry when texture hides flaws. Fix consequential defects locally, request an additional useful local reference set if necessary, recheck the same views, and deliver the better valid version. No repeated perfection loops. Preserve prior models.
6. Deliver named editable GLB, hero, turntable when useful, assumptions, actual inspection and known limitations. No assertion of rigging, calibrated reconstruction, watertightness or print-readiness without separate evidence.

## Why v1.3: Nora tests
The locked master and close-ups supported two experiments. First, paired master-face baseline and combined UV/local relief both used 107,324 triangles, with 1 vs 6 embedded textures. The combined version improved the face and clothing visually without increasing triangle budget (640x800, 8-worker CPU fast preview: 7.0 vs 9.5 ms median frame; ten-second turntable 2.63 s render/encode). This was not a pure single-reference ablation: body geometry already benefited from detail views.

Next, four additional master-derived reference sets exposed the entire face and both profile/45-degree angles and an isolated spread hand with palm, dorsal and side views. A continuous landmark sculpt and UV chart improved the facial relief/side transitions; a neutral hand was segmented, rounded to an inferred thickness, locally carved, decimated to 20,000 triangles, then placed and smoothly joined at the wrist. Camera checks caught wrist, scalp/hair, jaw and collar interface problems; these were repaired locally.

| Metric | Previous combined | Reference-rich |
|---|---:|---:|
| Exported triangles | 107,324 | 251,915 |
| Named meshes | 33 | 42 |
| Embedded textures | 6 | 7 |
| GLB bytes | 3,989,608 | 8,924,284 |

Final build ~12.23 s after reference creation and human/AI decisions. New 120-frame, 640x800, 8-worker CPU fast-preview turntable: 3.78 s render+encode (10 s playback). Repeat preview timing varied substantially, so no speedup claim. Quality is subjective and not an equal-triangle or isolated-reference benchmark. Neutral hand raw local carve had zero boundary/nonmanifold edges, not a certificate for the exported whole model. Hair/ears remain simplified, eyes are convex mask patches with UV color rather than independent rigged eyeballs, general automatic UV unwrapping/multi-view blending are not established.

## Validation and next-session boundary
- Skill structure validation passed. Unchanged four-method smoke passed after the workflow update: 15,452 triangles, six named modules; source unchanged, original raster hash checked. No stable construction scripts, renderer or legacy evidence code changed.
- Earlier artistic tests: human parts and carved inserts, bar/bartender, industrial ship, forest/animals and larger forest scene, rover/motorcycle benchmark-style trials, animal/dragon cross-section and FastCut, Fen targeted close-ups. These are authored artistic results, not independently controlled benchmark wins.
- Renderer research checkpoint 2026-12-21: separate adaptive/probe/worker matrix experiments; do not resume or promote without the creator's direction. Claude's compatible per-pixel UV renderer is useful for fine textures but is not the original default raster. Existing lighting and animation experiments remain separate.
- v1.3 is a workflow release. Prioritize new user-requested production work; do not start another optimization or gating cycle just to improve a score.

Project created/directed by steveonw, implemented across ChatGPT sessions with OpenRouter frontier-model reviews and Claude's independent testing, bug fixing and renderer/camera work. Credit alparn for original JavaScript CPU3D. Public notes contain methods and measured aggregate results, not private reference images or model files.
