# H.10 — Rounded cuff-local artistic geometry

2026-12-19 | Practical bounded asset refinement

## Result and delivery policy

The objective is usable, visually convincing geometry. Reference consistency
remains a diagnostic, but artistic selection is a separate explicit decision.
Retain the original asset and do not change previously declared numerical
thresholds or imply metric repair authorization.

A single gripper was reconstructed using actual source cuff section centers,
a smooth spline-guided elliptical sweep, and a tapered blend into the source
attachment. The prong plane is nominal, not a physically calibrated pose.
The C-shaped opening is represented by geometry. Exact local Boolean
assembly, precision cleanup and two edge collapses satisfying the local link
condition produced the final export. Failed cleanup variants were retained.

## Matched actual-export measurements

| Exposed nominal mask diagnostic | Original | H.9 | H.10 |
|---|---:|---:|---:|
| Original front local IoU | 83.62% | 97.53% | 58.48% |
| Isolated front IoU | 44.99% | 51.64% | 54.57% |
| Isolated side IoU | 28.21% | 94.91% | 58.14% |
| Exposed oblique IoU | 16.55% | 66.79% | 52.21% |
| Whole-view mean IoU | 92.43% | 91.64% | 91.40% |
| Whole-view covered gap pixels | 506 | 19,442 | 14,986 |
| Exposed oblique covered gap pixels | 12,035 | 8,963 | 7,404 |

The historical numerical screen remains failed (guide consistency, whole-view
nonregression, fit-gap). All the images used here were previously exposed;
no fresh holdout or measured depth was acquired. Matched neutral clay views
instead show smoother rounded prongs and reduced distal banding compared with
H.9. A residual cuff ridge remains. **Select H.10 as the artistic alternative,
not a demonstrated increase in reconstruction accuracy.** Preserve the source
and H.9 comparison.

## Integrity and limitations

The final static vertex-colored mesh contains 109,845 vertices and 219,690
triangles in one component. 71,222 protected position/normal/color rows
and 142,352 oriented protected faces remain exact. Zero reported boundary,
nonmanifold, winding-conflict, duplicate, zero/tiny-face defects or scoped
nonincident contact pairs. This is not a global intersection, printability,
rigging or physical accuracy certificate. Final export readback, matched
rendering, video decode and evidence checksum checks passed. Full regression
suite and complete byte replay were not rerun. No renderer runtime or installed
skill defaults changed.

## Next direction

This local refinement trial is complete. Pause further optimization while the
project direction is considered. Potential subsequent work includes practical
scene integration, framing, asset preparation, and controlled animation.
