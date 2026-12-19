# H.3 — Reference-guided fitted digits

This opt-in kit utility treats a hand's finger cross-sections as artistic
hypotheses, not measured depth. An existing reconstructed mesh supplies a
local thickness and attachment prior; a registered image supplies visible
finger lanes and background gaps. Do not use color or shading as depth.

## Reusable helpers
`kit/hybrid_digits.py` (NumPy only):
- `foreground_runs` finds contiguous visible runs; short runs can be excluded.
- `lane_bounds` separates ordered seed runs with midpoint boundaries.
- `section_limits` returns occupied limits inside each lane. Missing lanes
  return NaN instead of inventing an observation. Splitting a merged run is
  an artistic correspondence hypothesis.
- `ellipse_field` produces a positive-inside, tilted elliptical section.
  It is a level-set function, not an exact signed distance.
- `compact_blend` and `blend_fields` blend a proposed part into the prior with
  explicit bounded support and strength; zero weight preserves prior exactly.

Run `python -m unittest discover -s tests -p test_hybrid_digits.py`.
Twelve synthetic checks cover missing lanes, run extraction, separation,
section tilt, compact support, exact preservation and invalid parameters.
Full kit discovery passed 1,423 tests.

## Practical review protocol
1. Freeze input mesh, reference cameras, selected hand footprint and guard
   thresholds before comparing candidates. Keep the original separately.
2. Establish distinguishable finger lanes from a registered view of the tips.
   An obscured gap or unobserved lane may remain unresolved. Use prior mesh
   intersections for estimated thickness, not as independent measurements.
3. Compare a gap-only control to fitted section hypotheses at multiple blend
   strengths. Evaluate exact background gaps, run multiplicity, per-region
   silhouette overlap and new foreground/background discrepancies. Do not
   call an input view a held-out validation set.
4. Join only inside the local footprint. Re-render the actual triangulated
   export rather than scoring overlapping trial surfaces as if they were the
   delivered mesh. Check connected components, closed/oriented edge topology,
   duplicate and near-degenerate faces, local nonadjacent triangle contacts,
   actual plane-section contours and unchanged protected geometry/attributes.
   A local seam-only precision cleanup must repeat every guard; an apparent
   silhouette gain is not permission to skip geometric checks.
5. Retain candidates and findings, including failed strengths and nonzero
   residual intersections. Passing a nonregression gate is not certification
   of a globally intersection-free, anatomically correct, or printable mesh.
   A prior-image-based fitted part is explicitly an artistic hypothesis.

A private practical character trial exercises the workflow, including the
actual Boolean join and cleanup. The art, case-specific constants, source
and output meshes, measurements, and private fitting/preview scripts remain
in the user's private evidence archive. This patch only provides generic
section mathematics; it does not automate semantic fitting or mesh joining.

## Next H.4
Use the practical H.1–H.3 examples to define a review-gated optional fitted
part stage in the prompt-to-model workflow. Preserve source and alternatives,
select repair targets by actual clay and view evidence, distinguish carving
from inferred shape construction, and require a measured practical benefit.
Test the integrated workflow on an actual new asset. Do not imply automatic
anatomy reconstruction, rigging, or measured depth from generated images.
