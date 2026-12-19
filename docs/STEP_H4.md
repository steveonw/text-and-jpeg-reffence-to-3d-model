# H.4 — Opt-in local fitted-part integration

The actual prompt-to-model lab needs a guarded artistic modeling route in
addition to silhouette reconstruction and the independent-depth-only metric
brush. Generated views may constrain visible background, but they are not
measured geometry or automatically coherent cameras. Do not relabel them.

## Generic tools
`kit/hybrid_stage.py` adds signed rounded rectangle/arch and profile extrusion
fields with explicit user/operator-selected thickness, one or more bounded
part footprints, a protected position/linear-color/normal and oriented-face
comparison across reindexing, same-view local silhouette/empty-background
scores, local nonadjacent triangle contact audit, and an explicit review
gate. The profile extrusion may be used with H.1 panel, H.2 profile, and H.3
cross-section helpers and source mesh priors. No semantic part recognition
or claim that every gap is a physical through-hole. Scoped contact checks
require VTK, and exclude topology-neighbor pairs; not global print validation.

`kit/hybrid_lab.py` extends the existing CPU3D Prompt-to-Model Lab by using its
frozen input/source/model seals and original Studio raster. Run `--help`.
The active lab skill must be available; its ordinary baseline build, reference
QC, fixed nominal cameras and predeclared complete level holdout are required.
The controller supports: `plan` (operator supplies method, uncertainty,
fit-view IDs, footprint boxes and parameters), `register` (actual independent
artistic candidate GLB), `compare` (one-time heldout exposure), and `preview`
(labeled candidate vs baseline). It never constructs a semantic part by
itself. The normal lab `deliver` retains baseline on screen failure or visual
rejection and keeps alternate geometry private. Source immutability and
cooperative seals are verified, not a hostile-process sandbox. Do not reuse
exposed heldouts as fresh evidence.

## Fixed local review gate
- Compare actual geometry, not overlapping approximate trial surfaces.
- Protected vertex/attribute bytes and oriented protected face triples must
  match; unchanged component count and no new boundary/nonmanifold/winding/
  duplicate/tiny faces. Scoped nonadjacent contact count must not increase.
- Mean whole-model fit and holdout IoU drops <=0.005; fit-region IoU drop
  <=0.005; distinct withheld-region mean IoU gain >=0.005. No increase in
  covered reference background pixels enclosed or bracketed by foreground
  inside any exact fixed projected ROI per view. Occlusions remain possible;
  this is a 2D screen and not a measured through-hole certification.
- Require explicit clay/color review before delivery. The source is always
  retained. A rejected hypothesis is a result, not permission to weaken a
  threshold after viewing holdouts. Multiple fit-only trials are allowed;
  record a new declared plan when construction/cleanup changes.

## Practical private trial
A new generated-character run used a frozen anchor, per-request provenance,
manual QC, a rejected inconsistent side, and two separate-operator generated
holdouts. The baseline preserved one intended opening, so the fitting target
was changed to the more defective grippers. Unconstrained fitted extrusion
improved front appearance but regressed diagonal agreement; a strict
multi-silhouette envelope and a declared local disconnected-fragment
cleanup improved the fit region. Its actual protected body and topology
passed, yet withheld local agreement and gap screens rejected promotion.
The automatic reconstruction remains the recommended export; fitted GLB,
predecessors, color/clay previews and all numeric records are retained privately.
Generated holdout consistency is not independent physical truth. The new
route was also exercised by an independent operator using the skill.

21 focused unit tests cover profile/arch construction, open negative spaces,
multiple scopes, oriented topology and protected attributes, contacts,
missing holdouts, view/geometry failure and selection. Run
`python -m unittest discover -s tests -p test_hybrid_stage.py`. VTK is needed
for the contact fixture and real contact audit. Keep dependent environment
requirements explicit. No renderer code changes.

## Next H.5
Improve local pose/registration consistency and part attachment before
increasing the complexity of fitting. Test on a fresh actual asset or use a
new targeted reference request for an ambiguous local part; report candidate
and original from the same cameras. Do not spend more stages optimizing only
synthetic fixtures or tuning on an exposed holdout. No auto-promote by eye.

Full kit discovery passed **1,444 tests** after H.4. The actual failed-candidate delivery path also refused promotion on a scratch copy.
