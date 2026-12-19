# H.6 — Protected-anchor camera registration before local repair
2026-12-19 | Experimental, opt-in

H.5 uses rendered silhouette residuals to propose bounded local vertex edits.
H.6 first asks whether those residuals could instead be explained by a
different nominal orthographic camera. This is not physical camera
calibration or an independent target depth measurement.

## Implementation

- `kit/view_registration.py`: yaw, pitch, roll, x/y translation in normalized
  height units and log scale; limits ±18°, ±6°, ±3°, ±0.035, ±0.035, ±0.055
  respectively. Fits upright objects with an explicitly authorized local edit
  scope. A conservative fixed row exclusion contains all projected scope
  points across the allowed camera range. Neither this stripe nor its
  changing silhouette can influence the objective.
- Protected head and feet are separately scored. A torso stripe is a
  check outside the objective. Deterministic three-start coordinate search
  and bounded joint Nelder–Mead refinement use only the two fit anchors.
  Require each anchor IoU >= 0.94, check >= 0.90, mean fit gain >= 0.004,
  and no anchor/check loss > 0.005 for a new camera. Insufficient support,
  boundary solutions and sampled alternative solutions within 0.0015 score
  but >3 pixels of local projection drift can cause abstention.
- Use the same fixed union of nominal and proposed local ROIs for comparison.
  Only supported camera hypotheses with local IoU < 0.985 in at least two
  azimuth families separated by >=25 degrees modulo 180 can route a bounded
  image-guided brush proposal. Opposite views do not count twice.
- No geometry, masks or camera inputs are overwritten. This module does
  not authorize repair or independent measured depth. H.5's full render,
  scope, face orientation, contact, export and separate validation guards
  remain necessary. No default reconstruction or installed skill changes.

## Controlled test on a previously generated mesh

Original mesh: 74,138 vertices, 148,276 triangles. Treat its actual
geometry as an artificial known target; six controlled fit packets,
three nominal cameras each (25°, 65°, 150°), 512² exact binary masks.
The local defect is a bounded shortening of the two grippers: 3,327
vertices moved by up to 0.018 normalized height. Same raw and registered
brush budget: 12 epochs, 8 handles, 3 radii, 288 proposals when run.
Predictions and exports frozen before separate scoring against known
geometry and four fresh renderer views (-22°, 105°, 205°, 290°).
These are controlled same-mesh renders, NOT physical truth or fresh
generated-art holdouts.

| Case | Local fit IoU nominal → selected | Expected/actual route |
|---|---:|---|
| Clean | 100 → 100% | retain |
| Camera only | 65.6793 → 99.8954% | retain |
| Local damage | 87.4215 → 87.4215% | propose |
| Mixed | 63.4739 → 89.6053% | propose |
| Incompatible protected head | 100 → 100% | hold |
| Out-of-bounds camera | 37.6233 → 37.6233% | hold |

Coordinate-only first pass incorrectly routed the camera-only case;
joint refinement was added on the same objective before truth evaluation,
with all gate thresholds unchanged. Final six routes matched intent.
Controlled shifted camera cases: maximum yaw error 0.01161°, scope-corner
error 0.040 px at 512²; this is a favorable same-mesh silhouette test,
not a general error bound. Exact repeat of one shifted camera result
(excluding elapsed time).

| Four-view validation local IoU | Start | Raw nominal brush | Registered brush |
|---|---:|---:|---:|
| Camera only | 100.000% | 97.986% | 100.000% |
| Local damage | 89.321% | 91.561% | 91.561% |
| Mixed | 89.321% | 88.508% | 90.800% |

Raw camera-only brush accepted 12 edits, moved 2,128 vertices and
degraded known truth; H.6 retained the exact original. In local-only
case the two brush outputs are byte-identical. Mixed-case registered
vertex RMSE (normalized height) 0.007194 → 0.006725 versus raw 0.007494;
known-view covered-gap pixels 248 → 106 versus raw 231;
missing pixels 1874 → 1718 versus raw 2046. The repair is partial:
maximum local vertex error rises from 0.0180 to 0.02147 in the registered
mixed case and to 0.02527 in local-only case. Neither is promoted as
an exact recovery. Protected geometry and topology checks pass.

## Original generated references
On five existing fitted reference images, all candidates were withheld
(two sampled ambiguity, three anchor disagreement). No original model edit.
A consistent camera cannot explain all of the art/mesh mismatch; output
does not prove which is wrong. Prior exposed H.4/H.5 holdouts were not
reused as new validation. Upright row anchors are not appropriate for all
objects; extending to other layouts/camera models needs evidence.
Search only samples alternatives; the ambiguity check is not a uniqueness
proof. These results are one asset, six controlled cases, not broad accuracy.

## Next: H.7 — independent surface-relief hypotheses
Test a separate per-image relief cache as an inferred proposal, never
as measured depth. Preserve source image, camera, crop, light/algorithm,
units, confidence and provenance. Align on protected geometry, normalize
scale, distinguish shading from holes, withhold contradictory/unobserved
cells, compare scaffold vs relief-fused candidate under identical budget.
Use fixed fresh validation and clay rendering; require meaningful visible
improvement without protected geometry or negative-space regression.
Retain original mesh on failure. Keep the private exemplar art and meshes
in the user's evidence archive, not this repository.

## Continuation handoff and private evidence

See [H.6 handoff and Library filename index](H6_HANDOFF.md) and the [one-page handoff sheet](cpu3d-h6-handoff.pdf). Full private evidence is in the owner's authorized ChatGPT Library, not committed here.

## Completed successor

H.7 is now complete. Continue with [H.7 handoff and private Library index](H7_HANDOFF.md).
