# NS.25 — Read-only artwork transfer triage

19 December 2026. Companion to NS.21 paired-mask discovery, NS.23 bounded registration and NS.24 independent joint validation.

This diagnostic accepts a source raster and at least two **hypothetical** target cutouts. It counts only image-plane discrepancies whose pixels are at least a chosen radius away from the source outline, disagreement between hypotheses, unavailable pixels and the frame edge. A radius of zero returns consensus pixel discrepancies; sweeps at 1, 2 or 4 pixels show sensitivity, not a calibrated bound on camera error. A surviving ray is a provisional review location, not proof of geometric error. A source z-buffer may locate a visible point on the existing model; target depth remains null. Opposite camera directions are grouped, not counted as distinct axes; multiple mask recipes from the same image are not independent observations.

RGB error is reported only on shared interior foreground, distinct from silhouette mismatch. It may represent texture, paint, shading or registration. In particular, a dark oval might be painted, a blind depression or a through-opening. Never infer a floor, a hole or a solid solely from RGB. Where all cutouts agree incorrectly, the diagnostic intentionally cannot distinguish the error.

## Controls

`python -m unittest discover -s tests -p test_negative_space_ns25.py` (15 tests).
`PYTHONPATH=kit python -m negative_space_ns25_trial --out /tmp/ns25.json`.
Eight deterministic screen-space controls. A 99-pixel disagreement leaves 35 core rays at radius 2; the same applies to a missing patch. Disagreeing and unavailable mask regions are withheld; 1-pixel shift is suppressed at radius 1. Appearance-only RGB error of 100 does not generate geometry findings. Deliberately coordinated wrong hypotheses also yield 35 core rays, demonstrating that diagnostic stability is **not** correctness. See [numeric controls](../../results/round2/ns25/measurements.json).

## Transfer protocol

1. Pin source bytes, camera and original reference bytes. Explicitly distinguish artwork inputs from older predicted renders, reconstructed depth, resized crops and truly independent target observations.
2. Use fixed image windows and matched cameras. Record cutout and registration sensitivity, including disagreeing masks, and source-only visible points; do not convert pixel counts to volume or scene-space confidence.
3. Inspect source topology separately. A manifold boundary does not certify anatomy, unseen space, intersections or material.
4. Admit no NS.21/22/24 candidate until the existing required independently justified local masks, physical calibration, protected source scope and nonparallel target range tests pass. Never substitute model-generated depth. No geometry changes, previews, apply or runtime change are made by this tool.

The public trial contains synthetic data only. Private artwork assessments are not part of this repository. The next proposed step is a separately constrained read-only operator evaluation using pinned diagnostics, then consolidation.
