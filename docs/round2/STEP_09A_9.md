# Step 09A.9 — Aligned artist-inspired visual diagnostics

**Decision:** use visual diagnostics as proposal-location cues for measurement, not as a gate for geometry mutation. Keep the 09A.8 candidate/sparse-range fallback and original evidence/rollback verifier. Outline tracing is the most precise of the tested reference signals; surface appearance supplies more hints but can mislead. No default renderer, mesh or geometry editor changed.

## Frozen synthetic protocol

64 cases / 59 distinct public groups; 128 signed orthographic views (opposite silhouettes share a world-plane ray, not two independent directions). Eight synthetic geometry templates: finger bridge, missing thumb, shallow/deep recess, missing boss, rounded passage, hidden cavity, rear recess and fold profile. Each candidate is compared with a defect target or a correct/intentional control under four conditions: neutral, translated or rescaled reference, relighting/material stripe/JPEG, and missing/inconsistent marker or corrupted/unknown mask. These are correlated templates, one fresh seed. No private reference images or source meshes are published.

The public inspector receives candidate occupancy, synthetic RGB, ternary segmentation and explicit external calibrated fiducial correspondences (not detected from pixels). Fit isotropic scale/translation; reject insufficient, collinear, inconsistent, out-of-range or malformed correspondences; never align the object outline to itself. Preserve cropped/unknown pixels as unknown. Use one-pixel uncertainty band for resampled boundaries; opposite source-mask conflict suppresses local outline/shape hints, not unrelated hints. Raw RGB threshold is compared with aligned RGB; outline flags and median per-channel offset, residual luminance gradient, chroma discrimination and common-interior filter form non-authoritative surface hints. All thresholds fixed before evaluation. Candidate depth-jump is a separate mesh/surface cue; candidate render is illustrative depth-gradient shading, not the production renderer. No source depth/true grid read by policy. Predictions frozen before opening evaluator-only truth. Independent camera basis reconstructs actual first-hit differences, checks marker accept/reject, flags, quotas and no-edit claims. Replay matches protocol, prediction and score bytes. Scope: exact integer and isotropic resampling in synthetic views; not general perspective/pose registration or learned segmentation.

## Visible geometry localization

5,948 calibrated signed-view pixels differ in true first-hit code (including 1,416 silhouette XOR pixels). The exact metric counts any flag at an unchanged first-hit pixel as false; the 1-pixel halo count distinguishes boundary-adjacent cues from distant false alarms but never authorizes an edit. Counts are not independent voxels and cannot be summed over opposite silhouettes as separate constraints.

| Diagnostic | True flags | False flags | Missed pixels | Far false flags (outside 1 px halo) |
|---|---:|---:|---:|---:|
| Raw RGB | 2,245 | 35,664 | 3,703 | 34,814 |
| Aligned RGB | 2,017 | 11,553 | 3,931 | 10,936 |
| Outline tracing | 1,209 | 112 | 4,739 | 112 |
| Filtered surface cue | 419 | 2,080 | 5,529 | 1,704 |
| Outline + filtered cue | 1,628 | 2,192 | 4,320 | 1,816 |
| Candidate depth jump | 664 | 16,616 | 5,284 | 16,272 |

Aligned RGB reduces false flags from 35,664 to 11,553 but still confounds appearance. Under neutral references outline has 354 true flags, zero false; transformed references 334 true, zero false (resampling rejects uncertain edges). Under relighting/material/JPEG outline has 354 true, zero false, compared with 10,289 false RGB flags. Unreliable references generate all 112 false outline flags; 280 conflicting world-plane rays are suppressed, yet unknown/disputed regions cannot guarantee the remaining segmentation is correct. Eight views are unregistered, 20 resampling-edge pixels uncertain. Shape hints add 419 exact true geometry locations to outline-only but 2,080 false locations; not safe geometry evidence. Combined triage locates 1,628 of 5,948 changed first-hit pixels, with 2,192 false flags (1,816 beyond a one-pixel halo). Enclosed cavity stays invisible from these views; the deep recess with identical silhouette and same local normal shading is also missed in neutral references. Even rendered color agreement does not prove correct depth.

## Guide the next measurements (evaluator-only)

Single-view equal 4 and 16 pixel quotas over the full 64 x 64 frame; candidate-only recess/depth-jump priority vs identical candidate priority augmented with outline and surface hints. No readings were used to create or change these predictions. After freeze, count requests whose true calibrated first-hit differs from candidate. No source readings given to a repair algorithm, so these are hit counts, not corrected cells; no sequential optimization or cost equivalence with 09A.8.

| Quota per signed view | Total rays per arm | Candidate-only hits | Visual-guided hits |
|---:|---:|---:|---:|
| 4 | 512 | 16 | 107 |
| 16 | 2,048 | 76 | 306 |

At 16 rays visual guidance finds mismatches in 39 views rather than 12; 306/2,048 versus 76/2,048 (4.03x hit count). 4-ray visual 107 vs 16 (6.69x). Unregistered source contributes no visual priorities; candidate-only fallback remains. No sampling outcome is an edit.

## Wireframe / triangle quality control

A square triangulated normally has quality 0.866 on both triangles, zero slivers; retriangulating the identical coplanar square around an almost-edge vertex produces a 0.00231 quality sliver. Shifting the square to the wrong depth leaves triangle quality unchanged. Triangle condition (4 sqrt(3) area / sum squared edge lengths) detects tessellation defects, not intended shape. Candidate-only depth jumps likewise flag 16,616 unchanged pixels. Use wireframe and triangle outliers as inspection clues, not source depth.

## Reproduction and limits

25 new tests; 176 loadable kit tests passed; 11 historical scorer tests blocked by missing scikit-image. Separate replay matches byte-for-byte. Private evidence includes frozen maps, source generator and evaluator truth, per-case score, code and offline inspector. One seed, simple synthetic rendering, no actual JPEG segmentation extraction or marker detection, no blind AI arm, no geometry edits. Next 09A.10 compare fixed-width/fixed-depth brush vs local comparative caliper and fitted taper/centerline hypothesis; preserve verified evidence-only and no-change baselines, explicitly inferred previews, intentional webs/contact, true positive rerender, independent audit and rollback. Do not authorize geometry from color, triangle quality, presumed anatomy, or unlocated outline rays.
