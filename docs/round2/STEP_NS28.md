# NS.28 — Bounded appearance operator and line-contrast screening

19 December 2026 | Research prototype; not automatic repair.

NS.27 limits edits to packed normalized opaque vertex RGB. NS.28 adds a contrast-sensitive fit and fixed-pixel evaluation. Use a sealed cooperative operator packet with only the nominated fitting artwork, source renders, source-visible triangle/barycentric observations, a fixed editable scope and recipe budget. Keep evaluation views, comparator, and gate results outside the packet. Freeze the operator's single final region composition before scoring; do not refit or choose a new combination after seeing evaluation results. This is instruction-based separation, not an adversarial sandbox.

## Measurement and proposal

- Fixed common interior region masks; pixel pairs two pixels apart horizontally or vertically with the intermediate pixel also eligible. The reference chooses line pairs (absolute signed luminance contrast >=12) and quiet pairs (<=3); no predicted edge determines which pixels count.
- Line error is absolute error of signed luminance difference; quiet error is excess gradient magnitude beyond the reference. RGB MAE and line-sign disagreement are separately reported. Counts and view IDs must match, and callers must pin actual ray masks. This distinguishes contrast retention from simply minimizing color residual. It is not a semantic line detector, registration check, or ground-truth 3D test.
- fit_line_colors: point residual + sparse signed RGB pair residual objective; adjustable point edge boost, contrast strength, positive ridge and bounded blend. The caller supplies fixed valid source correspondences, observed target RGB, nominated contrast pairs, weights and protected scope; only supported editable vertices can change. No unknown target depth or texture completion.
- screen: independent fixed-support source and comparator checks. Source: >=5% RGB and line gains; worst per-view regression <=0.75 RGB, <=1.5 line, <=0.5 quiet levels. Comparator: >=3% line gain, <=0.75 aggregate and per-view RGB regression, <=1.5 line and <=0.5 quiet per-view regression. Missing support or numerically zero denominator cannot establish relative gain. Screen remains unauthorized even on pass.

These are research thresholds, not universal perception criteria. A reference contrast can be a drawn boundary, shading, occlusion, highlight or registration mismatch. Fit-only view separation is not independent shape evidence, and a previously selected comparator is not an untouched test. Use human visual review separately. Maintain NS.27 complete non-RGB byte lock, protected scope, source hash, extrema, and depth/silhouette checks. No automatic promotion or geometry changes.

## Synthetic verification

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns28*.py'
    PYTHONPATH=kit OPENBLAS_NUM_THREADS=1 python -m negative_space_ns28_trial --out /tmp/ns28.json
    cmp results/round2/ns28/measurements.json /tmp/ns28.json

Thirty focused tests cover line contrast, intervening masks, polarity, quiet false edges, fixed support, view regressions, scope, unsupported vertices, malformed fit inputs and separate source/comparator gates. [Synthetic controls](../../results/round2/ns28/measurements.json) demonstrate a color-offset image versus blurred line and stronger contrast with a line-strength term. Public files do not contain private character inputs, operator decisions or measurements.
