# H.5 — Render-guided iterative scale brush (experimental)
2026-12-19

## What changed
The previous hybrid repair builds a local part and evaluates it afterward.
H.5 instead closes a CPU render–compare–propose–score loop on the **actual
triangle surface**, without remeshing or rebuilding the character. This
is an opt-in Python research utility, not a new certified repair policy or
an automatic anatomical modeling system. Use only with compatible fixed
registered/nominal fit images and a separately declared scope.

`kit/render_brush.py`:
- Cache each target foreground mask, fixed projected ROI, bracketed/enclosed
  background gap mask and nearest opposite-class pixel maps.
- Rasterize the complete current mesh at the same cameras into source depth
  and occupancy. This is **model** depth for visibility; it is never measured
  target depth. Candidate handles are source vertices near a visible
  silhouette contour, moving toward the nearest target-mask boundary in
  the camera's image plane. Candidate selection includes global residual
  ranking or balanced per-camera foreground/background suggestions.
- Use compact radial Wendland weights, fade at the sealed scope boundary,
  fixed source and one-ring protection, bounded per-step and cumulative
  displacement. Keep triangle indices unchanged. Reject collapsed or
  severely rotated source triangles. Render candidate geometry directly;
  score whole and local IoU and covered gap pixels at every fit view.
- Choose greatest passing mean ROI gain, disallow gap increases per view,
  limit per-view whole/ROI regression versus the original. Call the
  supplied geometric safety callback (e.g., scoped nonadjacent triangle
  contacts) before accepting. Source remains immutable. Shrink step sizes
  and stop when the budget or step list is exhausted. The trace records
  every proposal's parameters, score, decision and timing.
- Final operator must export and reload the actual mesh, audit topology,
  exact protected position/color/normal rows and oriented triangles,
  verify contacts, and freeze one selected candidate before seeing fresh
  holdouts. Use H.4 screen plus visual review. Keep baseline if the
  candidate fails. Do not treat image consistency as physical correctness.

## Practical trial (private references and meshes retained by owner)
One original stylized maintenance robot, existing 74,138 vertices and
148,276 triangles, two distal gripper regions, five fixed nominal
orthographic image references at 1254×1254. No measured depth. Fresh
generated holdout requests at 120° and 300° nominal, not physically
calibrated; defer exposure until fit-only candidate selection. Comparison
is a design-consistency stress test. Initial global trial: 48 proposals,
1 accepted, 8.03 s loop; mean local IoU 83.6410% → 83.6612%.
A separately declared, balanced-camera trial: 180 proposals, 3 accepted,
28.40 s loop, mean local IoU 83.6410% → 83.6759%. Gap pixels 984 → 940,
whole IoU 92.4264% → 92.4302%. 972 coordinates moved, max cumulative
movement 0.006 normalized model heights. All vertex colors unchanged;
68,390 protected position/normal/color rows and 136,607 oriented faces
exact; unchanged connectivity, one component, no new boundary,
nonmanifold, duplicate, winding, tiny faces or scoped nonadjacent contact
pairs. Geometry remains inferred.

Held-out local IoU 61.8426% → 61.8416%; whole 75.4784% → 75.4783%;
gap pixels 42,584 → 42,583. Required +0.5 percentage point heldout ROI
gain not achieved; seven of eight screen gates passed. **Retain baseline;
candidate review only.** The near-zero heldout change and visual
comparison do not establish meaningful repair. No results from the
older exposed holdouts used in candidate fitting.

Balanced trial spent 17.81 s on 900 complete-fit depth/occupancy
renders including projection and allocation (50.5 views/s; 19.8 ms/view
mean); score computation 3.54 s; 28.40 s for full loop including proposal
generation and safety checks. Excludes initialization, final export,
withheld scoring, image generation and preview/ZIP construction. This
benchmarks the Studio C++ rasterizer, not all CPU3D engine backends or
shaded rendering. Pure Python orchestration is already fast enough to
evaluate several small geometry proposals per second on this host.

## Reproduce generic checks
```
python -m unittest discover -s tests -p 'test_render_brush.py'
```
The utility accepts NumPy triangle arrays, `FitView` instances
(target mask, fixed ROI, projection callable, orthonormal camera axes,
pixels per unit), a renderer callable `render(projected, faces, shape)`
returning finite source-depth foreground and nonfinite background,
and a safety callback `safe(candidate_positions)`. Use the existing
H.4 protected mesh and local-contact helpers. This contract does not
authorize use of arbitrary unregistered images, background color as
geometry, or independent-depth NS operations without their prerequisites.

## Next
Do not relax the heldout threshold. The practical limitation is coherent
reference registration and proposal expressivity: one direction's desired
material addition can cover another direction's observed gap. Improve
local registration and support for shape/sweep or field changes before
expanding to semantic anatomy. Consider a controlled real-output defect
with known registration and independently rendered evaluation cameras
to test whether substantial geometrical changes can be recovered. Only
then integrate the optional loop into the default user-facing skill.
