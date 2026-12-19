# NS.27 — Geometry-locked appearance preview and consolidated gates

19 December 2026 | Research only; not an automatic repair or a general glTF editor.

The inspection, proposal, acceptance and authorization stages are separate:

1. **Inspect** using NS.25 consensus-mask sensitivity and NS.26 bounded read-only operator. Opposite orthographic directions are grouped, uncertain rays do not become independent range measurements. Source first-hit depth is not target depth.
2. **Classify**: silhouette/negative space and target depth are shape evidence, RGB on shared interior foreground is appearance evidence. A mismatch may be registration, shading, projection, occlusion or geometry; do not turn RGB into a carve.
3. **Propose**: a color-only path can work with fixed visible-source triangle indices and barycentric coordinates. Use multiple axes, positive source-facing evidence, fixed eligible vertices and train-only observations; no unobserved color completion. Keep geometry/topology trials on the existing separate protected-scope and precision gates.
4. **Screen**: compare fixed common-interior ray sets and region definitions on nominated held-out *color* views. Require >=5% weighted RGB MAE decrease and at most 0.75 RGB-level per-view MAE regression, plus a training gain. Predeclare split, support and recipes. View selection is validation, not an independent final test. Never refit on the holdout for this experiment.
5. **Verify**: freeze source digest, only allow changes to selected normalized uint8 RGB bytes, protect alpha, all other bytes and color extrema. Compare first-hit depth and silhouettes before/after wherever evidence is available. Inspect appearance visually and leave approval separate. No automatic geometric edits, source overwrite, or promotion.

## Interface

`kit/negative_space_ns27.py` provides `load_color`, `protect_extrema`, `fit_colors`, `assess_region`, `candidate_bytes`, `export`, and `audit_candidate`. The narrow GLB contract is one rigid indexed mesh with a dedicated packed opaque normalized RGBA accessor, no materials/textures/extensions. Byte-exact readback guards positions, indices, normals, JSON, alpha and other storage; rejects shared or overlapping color views and changed extrema, and will not overwrite an existing preview.

The fit is either mass-lumped residual correction or sparse ridge-regularized residual fitting. The caller supplies valid source-ray triangle correspondences, pixel samples, weights, and scope; the fitter does not establish independent registration, camera calibration, axis support, or target surface truth. Missing correspondences leave vertices unchanged. The screen compares pixel-weighted MAE on identical counts and keys; callers must pin actual ray identities and masks. The output is explicitly unauthorized even if the numeric screen passes.

## Synthetic controls

Run:

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns27.py'
    PYTHONPATH=kit OPENBLAS_NUM_THREADS=1 python -m negative_space_ns27_trial --out /tmp/ns27.json
    cmp results/round2/ns27/measurements.json /tmp/ns27.json

See [measurements](../../results/round2/ns27/measurements.json). 24 focused tests verify byte locks, tampering, alias/overlap, source pin, unsupported vertices, scope and held-out regression. The synthetic fit contains a pair of changed colors and separately protected/extrema and unobserved vertices. A large aggregate gain with a single excessive view regression is rejected. No private assets, numeric outcomes, or source hashes are included.

## Next gate

Run a fresh appearance operator on a sealed copy with a fixed budget, protected geometry, and held-out evaluation set. Inspect whether an operator can improve localized linework without confusing shadows, style, or uncertain negative space with missing geometry. Keep any source-position precision cleanup separately gated; 10A.1 remains queued.
