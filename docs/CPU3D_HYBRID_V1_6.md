# CPU3D Hybrid v1.6 - production handoff
December 26, 2026 | Project owner: steveonw

## Release decision
Creator-approved stable modeling workflow. Retain the four construction methods (parts first, cross-section lofts, FastCut, local SDF carving), original Studio CPU rasterizer, locked master, targeted construction-pose references, three-point orientation, local hybrid UV, v1.5 integrated face, Hand E and supported loose-garment drape. Add Claude's optional layered hair and braid helper unchanged, view-scale checking before measurements, trim attachment to actual finished surfaces, and a maximum of two consequential local repair passes. A second pass is optional, not a target. No new modeling engine, renderer, fixed image quota or quality gate. The evidence-led H/NS route remains separate; retain the original where a required evidence gate fails.

## Workflow for the next AI
1. Inspect at least one locked master reference. Derive compatible local views as needed (neutral unobstructed face, spread flat hands, hair crown/profile/rear, boots or hardware). Check corresponding stable landmark heights and spacing across panels before measuring; correct only justified scale differences, not perspective or genuine shape discrepancies. Disclose inference.
2. Name parts, plan interfaces and O/F/U frames (pivot, front/palm normal, independent up/finger direction); author Z-up/front -Y and export once to glTF Y-up/+Z front via (x,z,-y). Use parts, lofts, FastCut and local SDF according to shape. Preserve v1.5 integrated relief face, selective anatomical hand roots, neutral UV before wrist posing, and supported geometric drape.
3. For styled hair, measure row-wise volume, trace broad overlapping tapered locks with smooth paths across views, grow recessed filling under them, add separate woven braid strands and a tie/tuft where useful. Preserve actual hair UVs with a compatible textured exporter if needed, or use the existing vertex-color path. Short simple hair may use a cap. No fixed lock count, strand simulation, automatic unwrap or mandated coverage threshold.
4. Attach collar, belt, buckle, clasp, trim and hair accessories to the actual finished support surface; resample attachments after carrier changes. Check braid/garment/body contact. Finish geometry and local UV before final pose. For complex subjects use flat-color/clay before final appearance and save intermediate images and named part dimensions when useful.
5. Export real named GLB and use the original Studio renderer for hero/orbit. Inspect actual front/rear/profiles and both 45-degree views; make useful top or local shots, use clay or flat color for shape, and label any separate per-pixel UV inspection. Isolate occluded exported parts if needed; separately check assembly contact.
6. Correct consequential local defects in the first bounded pass, refresh affected UV and repeat the same camera views. Use a second pass only for a remaining specific consequential defect with a plausible repair; stop sooner when usable. Do not reset the count by adding references or cameras. Preserve previous valid exports and unaffected modules; deliver the best valid model with limitations. No perfection loop.

## Independent hair experiment: Sera
Original asymmetric copper hairstyle bust, one locked four-view master. Front indicated a braid over the right shoulder; the rear panel implied a more central braid, so the front governed the design and hidden routing was inferred. One authored plain control (solid cap, ordinary swept parts and approximate braid lobes) compared with unchanged Claude helper and two bounded repairs. This is not a general benchmark of all v1.5 builds.

| Variant | Hair triangles | Hair step (s) | Visible underlying mass (%) |
|---|---:|---:|---:|
| Plain four-method control | 172,368 | 1.93 | 45.9 |
| Claude helper, initial | 232,516 | 3.98 | 28.8 |
| Repair 1 | 216,936 | 4.74 | 21.4 |
| Repair 2 | 239,128 | 4.59 | 21.6 |

Visible mass is an actual-export segmentation diagnostic: pooled plain cap/filling pixels divided by all visible hairstyle pixels, eight matched cameras (front, profiles, rear, both 45s, two overheads). It does not measure physical coverage, likeness, collisions or closed union. Hair step timings are single runs, helper includes its gap estimate; not end-to-end or general speed results. Hair is more convincing but slower. First pass improved flow and contact through continuous angular paths, recessed filling, supported braid and surface-fit collar/neck; second pass only small frontal/nape refinements with essentially flat metric. Gap heuristic 35.3% -> 26.7% -> 27.0%; nearest vertex direction is not a ray intersection or a required threshold. Initial/repair variants share the integrated head geometry; neck and collar also changed in first repair. The final actual GLB has 440,172 triangles and 33 named nodes, vertex colors, no skin rig. Original Studio 96-frame orbit at 680x700, 12 fps, eight seconds; camera render/encode plus still checks took 9.52 s. No new rendering runtime.
Claude separately reported a later Tove hair proposal with 13 locks, three braid strands, tie, tail and filling in about 2.5 seconds and 0% directional gap estimate. The supplied older model was not the exact final reported proposal, so that is a reported fixture result, not independently verified.

## Validation and files
- New: `references/hair-and-braids.md`, `scripts/stable/hair_locks.py` (Claude contributed, byte-identical to tested source). NumPy/SciPy, VTK for filling. Run `python scripts/stable/hair_locks.py` for the standalone self-test, or pass a GLB filename for fixture export. Fixture: 229,800 triangles, 15 modules; actual GLB opened and previewed by the unchanged Studio raster. Self-test found 13% estimated uncovered vs 76% one lock; closed filling and braid checks passed. This is not printability or a coverage guarantee.
- Four-method smoke passed with six modules and 15,452 triangles; original raster SHA256 unchanged. Orientation self-test 800 exact rigid transforms, UV affine/mask checks, character relief/roots/pivot/feather and supported drape fixture checks all pass. Core construction, preview, legacy lab and renderer bytes preserved.
- Update SKILL.md, agents/openai.yaml, local-multi-view, image-plan, UV/material and existing character-refinement stopping guidance consistently. No new requirement to do two repairs; earlier per-version docs preserved.
- Canonical portable skill and workflow: https://github.com/steveonw/cpu3d-ai-skill-and-workflow
- Portable construction utilities: https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model (kit/hybrid_v1/)
- Separate renderer: https://github.com/steveonw/cpu3d-phyon (documentation only for this release).
- Historical v1.5 Elara anatomy/drape measurements remain in docs/CPU3D_HYBRID_V1_5.md; v1.4 orientation and UV results remain historical. No new claims for their timings.

## Known limitations and stopping point
Some flat crown/side filling, abrupt lock ends and a small nape gap remain. The helper is best viewed as optional stylized broad hair, not tested for every curly style, bun, hair motion, realistic strand simulation or collision-free animation. Separate overlapping meshes are not one watertight printable solid. Stock parts exporter is still vertex-color and the default preview vertex-samples textures; textured exporter/per-pixel renderer are separate optional paths. Do not publish private references, GLBs or replay bundles. Use v1.6 unchanged on useful new assets; reopen research only for a concrete recurring bottleneck. 
