# H.7 — Surface relief, independent view caches and bounded fusion
2026-12-19 | Experimental review candidates only

## Motivation
H.6 prevents a camera error from becoming a mesh edit, but a silhouette
can be perfectly correct while the visible *interior* surface is wrong.
H.7 evaluates signed surface-displacement hypotheses by rendering known
clay illumination and comparing interior image intensity. It is an inverse
rendering experiment on a fixed scaffold, not standalone metric depth,
photometric stereo, a trained depth model, or a certified repair method.
The earlier eight-view Teal relief study demonstrated per-view caching
but its consensus decreased four-view review IoU (91.8405% to 91.1783%).
H.7 tests a different, bounded local hypothesis bank rather than carving
the whole visual hull using luma as absolute depth.

## Implementation
- `kit/relief_fusion.py`: fixed local x/y chart, declared front-facing
  displacement axis, compact signed C2 Wendland support, boundary taper,
  protected one-ring and 0.018 normalized-height max displacement; reject
  degenerate/severely rotated faces. Candidate bank: 3 x centers x 3 y
  centers x 2 radii x 6 signed magnitudes = 108 candidate geometries.
  Not an unrestricted surface optimizer. Candidate normals are computed
  from the actual modified triangles. Known clay illumination is explicit;
  no inferred real-world depth or target point cloud is used.
- Before photometry, use H.6 protected-anchor registration with the new
  chest scope. Compare on fixed visible scaffold pixels within the local
  ROI and eroded common foreground. Visible surface indicator comes from
  the source renderer only. The camera and light are fixed for each
  candidate. Score absolute intensity residuals on identical support;
  reject disappearance of support. Protected head/feet/body intensity
  error above 4 gray levels or unavailable declared light/material
  prohibits a photometric vote. Require >=100 stable pixels.
- Each fit image gets independent scores for each geometry hypothesis and
  its own confidence/coverage and diagnostic front-depth delta map.
  Cache identity hashes source, candidate family, image and mask, camera,
  fixed ROI, declared light/material, algorithm/raster bytes and policy.
  A cached signed delta is an *inferred difference from the scaffold*,
  not an observed depth. Coherent evidence is required; an occluded rear
  view has zero visible region support and no vote.
- A view must improve its baseline by >=0.6 gray levels and >=18% with
  baseline MAE >=1 to supply a strong vote. Fuse one common candidate
  across >=2 direction families at >=25 degrees separation modulo 180;
  require each supporting vote >=45% of its view-specific best absolute
  gain (and >=0.6). Opposite strong signs veto. No usable view may regress
  >0.30 gray levels; whole and ROI mask overlap must stay within 0.001
  and 0.002 respectively, with no new covered-gap pixels in any supported
  camera. Verify scoped contact count, protected coordinates/normals/
  colors, indices, and final export. No automatic repair authorization.

## Controlled results
Frozen previously generated 74,138-vertex / 148,276-triangle mesh. Chest
surface inside a prespecified local box. Artificial truth shapes are
off-bank compact elliptical dent and bump, not exact candidate templates.
8 fit packets, four nominal 512x512 cameras (-34, 0, 34, 180 degrees),
declared directional clay illumination, no measured depth. Three front
directions, rear chest patch occluded. Fit artifacts sealed before
opening separate truth arrays and evaluating five additional known
camera poses (-58, -17, 19, 56, 140 degrees) and a new light.
These are controlled same-mesh renderer tests, not physical ground truth
or a fresh generated-art holdout.

| Case | H.7 decision | Known target outcome |
|---|---|---|
| Clean | retain | exact source |
| Dent | B055, 3 supporting views | partial improvement |
| Bump | withhold; 1 strong view | missed real relief |
| Dent + camera offsets | B055, 3 supporting views | same partial improvement |
| Single-view paint imitation | withhold | exact source |
| Inconsistent signs | withhold | exact source |
| Incorrect light | withhold | exact source |
| Coherent photo spoof | B055 | false proposal |

Maximum proposed geometry count is 108 for each arm. H.6's contour
route did not qualify in any packet (zero brush edits/search); same-bank
silhouette-only comparator evaluated the same 108 candidate geometries
and retained every source. They could not distinguish internal relief.
All five validation silhouettes were identical for the controlled targets
and outputs: mean local IoU 100% and zero covered-gap pixels. The dent
candidate moved 568 coordinates; both actual dent cases produced
byte-identical exports. Scoped contact pairs stayed zero and protected
attributes and face indices were exactly preserved.

| Metric for dent and shifted-camera dent | Scaffold / H.6 / mask bank | H.7 |
|---|---:|---:|
| Local coordinate RMSE (normalized H) | 0.00203522 | 0.00100861 |
| Maximum local error (H) | 0.01428552 | 0.00779732 |
| Mean heldout clay MAE (0–255) | 4.13180 | 2.55663 |
| Local silhouette IoU | 100% | 100% |

RMSE 50.44% lower, max error 45.42% lower, clay MAE 38.12% lower.
The three supported camera shifts were recovered relative to the same
scaffold; no new physical calibration. The bump's off-bank shape and
one qualifying view remained unresolved: do not weaken thresholds after
truth. In the deliberate spoof every fit PNG and nominal camera/light
declaration is the same as the dent case, but underlying truth is
unchanged. Identical candidate SHA; true local RMSE 0 -> 0.00152648,
heldout clay MAE 0 -> 3.05224. This is a provable ambiguity in the input,
not a claim that the algorithm can always separate material from relief.
Never promote the controlled review GLB to an original-model repair.

32 fit-cache uses, 17 unique records and 15 hits; spoof reuses all four
dent fit caches. Exact one-view score/support replay and actual one-view
pixel edit rebuild; other three keys unchanged (not incremental full
fusion). 33 new unit tests. See handoff for regression and CI status.

## Transfer and limits
On five original generated-art fit references, using the *new chest
scope*, four H.6 registration proposals withheld for anchor disagreement
and one for ambiguity. No independent known illumination or material.
H.7 does not fit their color variation; original model remains exact.
The algorithm assumes upright orthographic cameras, a declared
normalized front chart and compatible clay lighting. Fine-scale
reconstruction and paint/lighting ambiguity remain unresolved. Camera
support is not independent metric depth. Validation used a separate
controlled truth key after fit freeze; same operator, not third-party
blind. No fresh generated holdout, no physical object, no core-engine or
installed-skill-default change.

## Next H.8 — separate appearance from shape
Estimate/fit light and coarse material only on fixed protected surfaces,
then challenge relief hypotheses with alternative lighting and albedo
explanations. Start with the coherent-spoof case, a textured/painted
scaffold and controlled independently relit observations; compare with
the H.7 baseline at the same local scope and budget. Where available use
a fresh authored/generated viewpoint as a design-consistency check,
not independent metric evidence. Preserve gaps, do not silently tune
camera/lighting on editable regions, and route unresolved shape to review.

## Private evidence / restart
Search the owner's ChatGPT Library by exact filename (private data not
in GitHub; authorized access required).

- `cpu3d-h7-handoff.pdf` — one-page restart and test disposition.
- `cpu3d-h7-evidence.zip` — frozen packets, fit caches, source, scores,
  separately opened truth, exported arms, replay, code and logs.
- `Rook-H7-findings.md` — detailed numeric and reproduction report.
- `Rook-H7-relief-comparison.png` — known target / scaffold / H.7 and
  residuals under a new light.
- `Rook-H7-relief-caches.png` — four independent controlled view caches.
- `Rook-H7-controlled-turntable.mp4` — matched clay comparison.
- `Rook-H7-controlled-relief-review.glb` — artificial dent review
  candidate; not an improved original Rook.

The public [handoff and Library index](H7_HANDOFF.md) and
[one-page handoff](cpu3d-h7-handoff.pdf) provide the restart point.

Verification at publication: 1,521 full kit tests passed after restoring
the pre-existing scikit-image dependency (33 new H.7 tests). Initial
missing-dependency failure retained in private logs; clean rerun passed.
