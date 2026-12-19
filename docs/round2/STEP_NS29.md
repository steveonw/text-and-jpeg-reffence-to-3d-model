# NS.29 — Cross-axis line correspondence and semantic ambiguity

19 December 2026 | Synthetic research, no character or automatic repair.

NS.28 showed that lower RGB error does not guarantee recovery of drawn lines. Here the probe is centered at a fixed visible source-surface point, with two flanking points offset in a nominated local surface direction. The source-camera projection determines the reference samples. The synthetic reference provides a foreground hypothesis and RGB, not target depth. Source first-hit depth and source surface ID decide whether the intended points are visible. The implementation does not detect arbitrary line orientation or recover source geometry.

## Evidence rule

For each camera, sample center/flanks with five fixed integer registration perturbations (nominal and +/-1 pixel horizontally or vertically). A dark/bright center requires both flank differences to exceed 22 luminance levels in the same direction; quiet means both absolute differences are <=10. Intermediate or inconsistent evidence blocks that view. A reference background sample with visible source has its own silhouette-witness state; lack of source visibility or reference availability cannot count as negative evidence. These are conservative rules for this particular contrast profile, not a general contour detector.

Group repeated/opposite declared camera directions as one axis; conflicting views within a group block that axis. Persistent contrast needs three separate axes, at least two declared lighting IDs, and no contradictory supported axis. A declared lighting ID is not a guarantee that a shadow moves. The output labels persistent **appearance**, quiet consensus, silhouette witness, or unresolved; no material identity, target depth or edit authorization. Unknown views are not treated as supporting or contradictory. Partial visibility or inconsistent perturbations block the view.

The hypothetical local RGB proposal takes the median center color of agreeing observations at admitted anchors only, then renders a nearest-anchor brush with radius 0.028 surface units (frozen in trial). Compare against a naive union of any strong single view/offset, plus unedited source. Neither changes geometry, and the proposal is deliberately not authorized even if all evidence gates pass.

## Independent procedural controls

The analytical orthographic renderer has a planar rectangular source panel and, in one family, a source-visible foreground card. The target generator has fixed dark/bright curved paint, a shifted shadow-like contrast profile, view-dependent bright profile, polarity reversal, true open strip in target, occluded permanent paint, reference translation error, clean, and a static-shadow twin. Shadow/highlight profiles are procedural appearance perturbations, not physically traced lighting. The twin is exactly identical to the permanent painted line in all fitting images/visibility samples, but changes under novel light while its intrinsic panel color stays plain. This is an explicit information-limit control.

The predeclared [protocol](../../results/round2/ns29-protocol.json) uses development seed 2919 and separate evaluation seed 29931, 4 realizations x 10 families (40 cases), seven supplied views (five distinct axes), three new view/light combinations. Build anonymous sample packets; predictor reads those packets, not generator labels or score key. Hash the prediction manifest before scoring, verify each packet and frozen prediction. The geometry of all preview renders is identical to source. The true open gap is a **target** geometry difference; the source remains filled, and the appearance tool does not fix it. Novel RGB MAE is measured only on common source/target visible panel pixels and does not count missing geometry as a color error.

### Fresh results

- Moving shadows, view-dependent highlights, reversed-polarity profiles and shifted views: naive 5,924 proposed anchor edits, gated zero. Clean and gap zero RGB edits.
- Permanent dark paint: 179/581 true intrinsic anchors admitted, none outside line; novel RGB MAE 6.21 -> 2.30. Bright paint: 138/581, zero off-line; 3.06 -> 1.36. Occluded paint 91/581, zero off-line; 5.68 -> 3.51. Conservative recall is low; partial lines remain. Naive can reduce line-core error more while adding false contrast elsewhere.
- Gap: 1,609 source-anchor groups with background witness (center or flank), 1,198 consistent silhouette decisions. These are probe counts, not hole counts, OCCUPIED voxel counts, or depth. No color editing or geometry authorization.
- Static-shadow twin: all four paired fitting arrays and predictions identical. 179 stable-appearance anchors admitted despite zero intrinsic paint. Novel RGB MAE worsens 6.21 -> 10.36 after hypothetical gated preview. Therefore even persistent multi-view contrast cannot alone authorize permanent surface RGB changes. Stable paint and stationary illumination can be observationally equivalent.
- All source mask and depth arrays unchanged for every novel source/naive/gated render. No actual character was edited.

Run:

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns29.py'
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns29_trial --protocol results/round2/ns29-protocol.json --root /tmp/ns29-eval --mode build
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns29_trial --protocol results/round2/ns29-protocol.json --root /tmp/ns29-eval --mode predict
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns29_trial --protocol results/round2/ns29-protocol.json --root /tmp/ns29-eval --mode score
    cmp results/round2/ns29/measurements.json /tmp/ns29-eval/measurements.json

29 tests cover signed contrasts, registration disagreement, repeat/opposite directions, independent light IDs, unavailable/occluded evidence, silhouette witness, protected output support, synthetic twin, gap and depth lock. [Complete synthetic measurements](../../results/round2/ns29/measurements.json).

Next: gather or simulate independently varied illumination or direct material reference (e.g. separate albedo/shading controls), and measure correspondence uncertainty for curved surfaces and small line features. Hold RGB material edits when the evidence remains ambiguous. Geometry repair requires its separate range/topology gates.
