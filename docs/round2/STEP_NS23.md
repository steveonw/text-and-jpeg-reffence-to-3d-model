# NS.23 - Calibrated negative-space observations

19 December 2026 | Proposed plan v1.75 | Synthetic only

## What changed

A projected hole must not be moved until it matches the existing mesh. Instead, four independent calibration marks per native camera supply bounded pixel displacement observations. Search the fixed integer translation lattice [-4,4] x [-4,4]. Every mark's rectangular error interval must contain the same unique offset. Reject missing, incompatible, ambiguous or unmodeled calibration. Undo the native-camera offsets separately (including the mirrored opposite camera). Shift grayscale with the upper image; cropped pixels become UNKNOWN, never background. Rebind the corrected packet and run the original NS.21 rim and NS.22 range pipeline unchanged. This is a discrete translation model, not arbitrary camera pose correction. Marks, error bounds and the integer model must come from independent acquisition, not from the candidate hole or repaired mesh.

The trial compares raw images against this registration using identical raw inputs and the same independent analytic triangle oracle. The two 36-case seeds each include unchanged paint, solid and hidden-cavity controls; true through openings and pockets; shared and opposed shifts; missing, ambiguous, outlying, out-of-budget, scaled and half-pixel marks; unknown and corrupted pixels; bounded noise, excessive uncertainty, biased scout range and displaced simulated range rays; and coordinated false data. Freeze anonymous public input and private key, then freeze decision journals and candidate bytes before scoring. The acquisition callback alone sees private target geometry and fault condition while planning. Freeze pins outside the run. Replay uses frozen observations rather than the target. No source edits.

## Results

| Metric | Raw NS.22 | Registered NS.23 |
|---|---:|---:|
| Matched cases | 72 | 72 |
| Correct unapproved previews | 16 | 26 |
| Exact target rim pairs | 26 | 36 |
| Range-supported no-edit outcomes | 6 | 10 |
| Wrong unapproved previews (deliberately coordinated false data) | 2 | 2 |
| Withheld at calibration | not applicable | 12 |
| Local holdout rays on correct previews | 3136 | 5096 |

Both seeds independently returned 8 raw vs 13 registered correct previews. Registration recovers all ten deliberately shifted true-opening previews that raw NS.22 misses; range-supported no-edits rise from six to ten. Of 60 admitted registrations, 58 recover the intended integer offset; two intentionally false-but-consistent mark packets give incorrect shifts and no downstream preview. All 12 deliberately unavailable/ambiguous/out-of-model calibration cases (six per seed) were withheld before discovery. The 26 correct registered previews consist of 16 through openings and 10 pockets; 5,096 independent local held-out range rays have no hit/clear disagreements, maximum range error 1.017e-07 local units.

Unknown at the opening rim and a one-sided foreground misclassification withhold in both arms. Unknown away from the opening, two interior false foreground specks and small dark-patch noise retain correct local results. Small bounded synthetic range noise passes; excessive declared uncertainty is rejected, a 0.02 local-unit scout bias and 0.025 local-unit ray displacement are withheld by the independent gate in these cases. Two coordinated all-false scenarios (one per seed) still fool both arms and produce the same wrong unapproved through preview. No candidate was authorized or applied. The experiment does not prove calibrated marks are truthful, nor is it robust to arbitrary affine/perspective calibration or real photography.

## Limits and next decision

Only ideal orthographic native integer shifts with independently supplied calibration marks are corrected. Half-pixel and scaling cases are withheld, not solved; grayscale shadows remain appearance cues, not depth. A deliberately coherent incorrect mark set demonstrates a remaining admission risk. Unknown boundary evidence stays unknown. The range tolerance is the existing strict 1e-5 local-unit tolerance, so bounded synthetic jitter is not a real-world range sensor demonstration. Kai has no new independently calibrated local observations and was not changed. No full-surface quality, physical measurement, real-image transfer, topology merge, or automatic repair claim.

Proposed NS.24: compose separately verified local openings only if their edit regions, incident normal halos and geometric clearance are compatible; include disjoint, overlapping, protected-neighbor and contradictory cases, preserve source and test the combined result independently. Then NS.25 private Kai transfer, NS.26 AI operator evaluation, NS.27 consolidation if gates justify them. 10A.1 local joint-deformation stabilization is still separate. Renderer runtime remains unchanged.

## Reproduce

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns23.py'
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns23_trial --out /tmp/ns23-primary --seed 2304026 --replica 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns23_trial --out /tmp/ns23-holdout --seed 2309027 --replica 1
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns23_trial --out /tmp/ns23-primary --rescore --expected-pins /path/to/primary-pins.json

[Public synthetic measurements](../../results/round2/ns23/measurements.json).
