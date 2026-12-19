# CPU3D H.7 — Handoff and private evidence index
2026-12-19 | Next: H.8 appearance/shape separation

Read the [one-page handoff PDF](cpu3d-h7-handoff.pdf) and the H.7
experiment summary first. This is an opt-in experiment, not a new
installed skill default.

## Resume state
- 108 bounded shape candidates, independently scored in registered views
  under declared clay illumination. A local dent was partially recovered
  where the silhouette-only arms could not detect it.
- Controlled dent and camera-shifted dent: local RMSE 0.00203522 ->
  0.00100861 (50.44% lower), maximum error 45.42% lower, validation clay
  MAE 4.13180 -> 2.55663 (38.12% lower), silhouette IoU 100% both.
  Candidate 568 moved coordinates with exact protected mesh data.
- Clean, single-view paint, conflicting signs and incorrect light held.
  Raised surface missed (one qualifying view). Coherent spoof is a false
  proposal: same reference bytes as dent but unchanged underlying target.
- Original five generated-art Rook references all withheld (four anchor
  disagreements, one ambiguity; unknown material/light). No original
  mesh repair, measured depth, physical calibration or skill default change.
- 32 independent view-cache uses (17 unique, 15 hits), exact score/support
  replay and one-image incremental score rebuild. All these are controlled
  renderer tests with separate truth after freeze, not a fresh art holdout.

## Private Library filenames
Search in the owner's ChatGPT Library by exact name including extension.
The repository does not grant access; use an authorized Library connection
or ask the owner to attach them.

| Filename | Contents |
| --- | --- |
| `cpu3d-h7-handoff.pdf` | One-page restart sheet; public copy also in docs. |
| `cpu3d-h7-evidence.zip` | Complete experiment with private original mesh and references, fixed candidate scope, fit packets/caches, separate truth, export arms, logs, scripts and checksums. |
| `Rook-H7-findings.md` | Full numeric outcomes, limitations, replay commands and verification. |
| `Rook-H7-relief-comparison.png` | New-camera/new-light known target, scaffold, candidate and residual comparison. |
| `Rook-H7-relief-caches.png` | Independent view-local inferred relief maps and visibility. |
| `Rook-H7-controlled-turntable.mp4` | Matched rotating clay comparison, controlled artificial dent only. |
| `Rook-H7-controlled-relief-review.glb` | Partial artificial dent review candidate; not a repaired original Rook. |

## H.8 starting experiment
Use H.7 and the coherent-spoof failure to test competing explanations
for light, albedo, and geometric relief. Fit light/material parameters
only on fixed protected non-editable surfaces. Controlled relighting
and textured cases first; fresh authored/generated reference viewpoints
are design-consistency tests, not measured depth. Compare unchanged
scaffold and prior H.7 method under a matched budget, preserve negative
space and keep unresolved hypotheses for human review. Aim toward
practical application only when the new evidence justifies it.

Companion summaries:
[Kit H.7](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model/blob/main/docs/STEP_H7.md) |
[CPU3D H.7](https://github.com/steveonw/cpu3d-phyon/blob/main/docs/HYBRID_H7.md).
No private images, GLBs, archive, account IDs or private URLs are committed.

Verification: 1,521 kit tests passed (33 new), exact cache replay,
controlled freeze verified. The initial environment dependency failure
was corrected by restoring scikit-image; fresh full suite passed.
