# H.1 — Structured artistic shell construction

## Practical issue
A fitted thin part may look acceptable in an unlit preview while its front,
back and rim triangles disagree about which way is outward. A separate problem
is that finite thickness can create folds or intersecting triangles. Fix
orientation before changing shape.

## Opt-in kit utilities
- `hybrid_panel.shell_faces(front, back)`: corresponding rectangular grid
  skins, opposite winding, consistently stitched perimeter, positive signed
  volume, rejects degenerate triangles. Returns indices only.
- `edge_audit`: counts boundary, over-shared, inconsistent-direction edges
  and duplicate faces. Does not detect geometric intersections.
- `grid_normals` and `normal_skins`: normal-offset artistic hypotheses;
  reject singular tangent grids and adjacent normal reversals.
- `taper_thickness`: caps nominal thickness by cross-span and discrete
  curvature-radius proxies (defaults 0.15 and 0.25 respectively). These
  are tunable heuristics, not measured depths, strength limits, or a clearance
  guarantee.
- `vertex_normals`: regenerate area-weighted normals for the edited part.

Synthetic tests cover orientation, positive volume, unchanged vertices,
valid offsets, taper limits, singular/reversed input, invalid thickness and
invalid grids. Run `python -m unittest discover -s tests -p test_hybrid_panel.py`
from the kit checkout. NumPy only for the new helper.

## Acceptance and limits
Use a winding-only candidate with original vertex positions, triangle
connectivity and all unedited attributes preserved. Evaluate actual model
exports, one-sided clay views, nominal reference masks, and separate geometric
intersection checks. If making an artistic shape hypothesis, preserve the
before model, label the result as inferred, report changed positions and masks,
and do not claim photometric depth, welded seams, physical thickness, printing
suitability, or assembly clearance from topology alone. Shared boundary curve
samples are not a proof of mesh attachment.

A private practical asset trial exercised both approaches; its assets and
asset-specific scripts are deliberately not included in this repository. No
change to automatic reconstruction, repair authorization, renderer runtime,
or the installed workflow skill is made here.

## H.2 — Fit one semantic part against multiple reference views
Keep original mesh and protected regions immutable; propose a bounded
part-specific replacement using reference silhouettes, landmarks and
negative-space constraints. Compare actual colored and clay renders, quantify
mask/landmark and topology changes, preserve an explicit unknown-state record,
and retain rollback. Treat artist-authored shape priors as hypotheses rather
than measured depth. Test on an existing output, not just synthetic fixtures.
