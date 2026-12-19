# H.2 — Reference-constrained artistic face/part patch

A conventional visual hull constrains the outer envelope but leaves its
interior cross-section ambiguous. A sculpted part hypothesis can fit the
profile and still have a smooth rounded cross-section rather than carrying
piecewise-flat facets from intersecting silhouette planes.

## Opt-in reusable module
`kit/hybrid_profile.py`:
- `paired_profile`: extract the outer extent from a registered opposing
  pair of Boolean masks, with explicit agreement tolerance and unavailable
  rows. Pixel centers and scale are explicit. Opposite views are one
  direction, not two independent depth witnesses.
- `cross_section`: form an explicit rounded profile chart between two
  flank depths and a row-wise crest. Cross-section exponent, half-width,
  compact boundary blend and maximum signed displacement are tunable
  artistic choices. No outside-support edits. Caller supplies a
  validated local single-valued chart; this function does not infer
  correspondences, select a semantic region or guarantee topology.
- `protected_vertex_ring`: identify faces touched by actual vertex edits
  and the one-ring normal update scope. Retain outside positions, face
  indices, colors and outside-ring normals exactly.

Run `python -m unittest discover -s tests -p test_hybrid_profile.py`.
Ten synthetic unit tests cover mirrored profiles, missing or contradictory
rows, support boundaries, symmetry, displacement caps and the edited-ring
guard. The module requires NumPy only.

## Practical method
1. Freeze the original export, registered artwork, semantic footprint and
   protected attributes. Use the same camera for before and after. Do not
   convert shading or paint into independent range.
2. Read the outer shape from silhouettes; width/curvature remain explicit
   artistic shape choices. Fit a smooth surface onto the existing local chart,
   not a full-object replacement. Test a smoothing-only control.
3. Screen for signed profile error, high-frequency model-depth residual
   (a surface roughness proxy), exact background intrusion and loss of
   foreground. Check orientation, triangle degeneracy, and interactions
   involving touched faces. Use full-body as well as close-up views:
   improvements at one scale may regress another.
4. If full displacement fails, retain its result as held, then run a new
   declared attenuated displacement trial with the conflicting scales in
   the fit gate. Do not describe reused views as a fresh test. Preserve
   a rollback and separate candidate, and do not auto-edit the installed
   skill or the renderer. A mask match is not ground-truth depth.
5. A private practical character trial exercises these steps; private art,
   masks, GLBs and asset-specific scripts are not published here.

## Next H.3
Try a stronger semantic fitted-part experiment: hand/fingers or shoe
shape with explicit cross-sections, component/attachment geometry and
negative spaces rather than relying on paint. Retain protected parts and
source; compare clay and colored turns. Treat hypothesized articulation
and thickness as artistic, not measured or rigged. Integrate the guarded
operator into the end-to-end skill only after practical checks, and keep
reviewable output and rollback.
