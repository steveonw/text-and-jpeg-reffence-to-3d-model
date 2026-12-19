# H.9 — Practical targeted part evidence and actual fitted gripper

2026-12-19 | Review-only experiment | H.8 follow-up

## Question and design

H.4 and H.5 tried to repair malformed grippers on an actual previously
reconstructed robot; fit gains did not transfer to held-out full-body
views. H.6/H.7/H.8 studied camera, relief and material ambiguity; generated
art lacks independently controlled target relights or measured depth.
H.9 returns to one real project asset rather than another artificial defect.

Request the missing observation: an isolated front/side gripper sheet
with a short original wrist cuff, no occluding body; a separate nominal
45-degree oblique view generated from the same design references, not a
candidate render. Two generation requests, three nominal views. The
separate check image was opened only after the selected actual candidate
and fit receipts were sealed; not physically independent (same generated
design/conditioning). Original five full-body fit images are exposed
collateral checks, not fresh validation. No physical ground truth.

Fixed manual cap/wrist landmarks align the part sheet with the original
front artwork, matching apparent cap-to-tip height; thus no independent
size/length inference. Side profile uses source wrist depth origin and
shared nominal isotropic scale. The selected local scope is one positive-x
distal gripper. Threshold graphite against light flat background while
retaining the open slot; silhouette background, not dark paint, is gap
evidence. Agreement between guide-front and original-front is independently
checked with threshold 0.60 IoU in fixed distal ROI. Observed 0.52631: guide
QC fails. A review candidate can still be constructed to see what the
additional profile suggests, but cannot be promoted. The side picture's
forearm stub remains tilted like front, indicating imperfect pose matching.

## Candidate construction

- Front signed field: 70/30 blend from the original front/rear projected
  silhouette; combine with newly isolated front signed field at weights
  0, .25, .50. Targeted side signed field sampled at shared fixed scale,
  with 1.00/1.30/1.65/2.00 thickness factors about its stipulated center.
- Intersection: positive-inside rounded intersection in normalized model
  units, .004 edge round; transition into retained upper wrist by smooth
  blend against a proximal depth slab. 0.0017 grid; 12 fixed proposals.
  Approximate overlap trials score original-front, targeted-front/side
  local masks and collateral whole-body/gap masks. Prefer all fit guards,
  otherwise best local score for **held review**. No trial passed all fit
  guards. Selected original-profile / 1.00 side-thickness hypothesis (no
  newly generated front shape blended). Thus the new side image matters;
  the generated front is only a design consistency check in the winner.
- Actual selected mesh constructed by Python signed fields and marching
  cubes; Blender exact Boolean difference/union and near-degenerate local
  edge cleanup only (not modeling by hand). No smoothing pass beyond field
  edge round / initial profile filter. Median original graphite color with
  narrow proximal blend; protected attributes exact. CPU raster renders
  full actual output, not staged approximate overlapping meshes.

## Actual exported results (fixed nominal camera and distal ROI)

| Measure | Source | Candidate |
|---|---:|---:|
| Original front local IoU | 83.6213% | 97.5337% |
| Targeted front local IoU | 44.9855% | 51.6448% |
| Targeted side local IoU | 28.2051% | 94.9102% |
| Three local fit masks mean IoU | 52.2706% | 81.3629% |
| Targeted two-guide mean IoU | 36.5953% | 73.2775% |
| Separate nominal 45-degree guide IoU | 16.5466% | 66.7905% |
| Held guide covered gap pixels | 12,035 | 8,963 |
| Original five full-model masks mean IoU | 92.4264% | 91.6409% |
| Original whole-view covered local gap pixels | 506 | 19,442 |
| Three local fit masks covered gap pixels | 8,485 | 8,816 |

Local pixel counts are view-summed, not unique spatial cells. These use
fixed registered nominal image planes, not metric shape errors; isolated
part render excludes other body triangles. The separate guide is aligned
using the same stipulated length/cap and nominal yaw after fit freeze,
not fitted to source/candidate shape. Yaw stress checks 35 and 55 degrees
also improve IoU (30.97->60.64% and 16.95->64.38%); at 55 degrees the
covered negative-space gap actually worsens (12,330->12,881). No favorable
yaw is selected. Main 45-degree gap improves by 3,072 pixels; two prior
full-body diagonals regress strongly. All seven route guards were evaluated:
geometry, fit benefit, held benefit, held gap pass; front guide QC, whole
nonregression, fit gap fail. **Retain source, held candidate review only.**

Topology: source 74,138 vertices/148,276 triangles; candidate 94,022/188,044.
One connected component, zero boundary/nonmanifold/winding-conflict/
duplicate/zero-tiny faces, local contact pairs zero before/after; scoped
check only, not a global collision or print certification. Exact protected
71,222 vertex rows and 142,352 oriented faces. No other gripper, arm, body,
handle, face or feet changed; original file bytes unchanged. Actual neutral
clay shows improved thin-plate side profile but horizontal banding, flat
surfaces and a prominent wrist transition/shelf; not production-ready.
Some clipped detail views show cut fragments of the existing upper region,
not detached mesh components. Mesh is static and vertex-colored, no rig.

## Verification

24 focused tests, full 1,578 kit tests passed in 172.226 seconds. A complete replay from the frozen art/source regenerated all 12 trials, exact
Boolean and export, and held scoring. Trial scores, actual candidate GLB,
actual fit JSON, fit seal and evaluation JSON are byte-identical. Actual
candidate/fit/held records are frozen in private evidence. Source and
selected candidate read back with exact coordinate/normal/color/indices.
Public `kit/targeted_part.py` provides independent mask SDF, registered
sampling, rounded intersection, blend and fail-closed review gate. No core
renderer or installed skill default changes. The private driver is case
specific; it is not automatic semantic modeling. Code/docs/handoff public;
art and GLBs stay in owner's Library. Exact filenames: `docs/H9_HANDOFF.md`.

## H.10 — attachment-local pose and smooth loft; practical gate

The useful new result is that isolated views can dramatically improve the
part hypothesis but still conflict with earlier images; more photographs
of a bad pose are not independent evidence. Next use an explicit wrist
coordinate frame and fit protected cuff landmarks before local repair,
not the editable tips. Compare smooth section/loft or tapered rounded
prong candidates with the exact H9 shape and baseline; lock source cuff
and other body, measure curvature/banding, rendering and negative-space
nonregression in each usable view. Acquire a genuinely new matched-cuff
oblique design check (not H9's exposed one); quarantine inconsistent
full-body views rather than silently weakening gate. Test a visible
improvement with the same deliverable, and stop if evidence is insufficient.
