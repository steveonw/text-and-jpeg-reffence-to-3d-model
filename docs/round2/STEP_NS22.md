# NS.22 - Discovered rim to independently challenged range hypothesis

19 December 2026. Synthetic experiments only.

## Results

56 primary synthetic cases, 42 journals; 12 correct local through previews, 4 correct pocket previews, 6 sampled no-edit results, 0 honest wrong previews. 4 honest and 14 fault journals withheld; 2 deliberately all-false wrong unapproved previews. New seed: 28 cases, 21 journals, 8 correct honest previews, 0 honest wrong. 4,416 independent honest holdout rays, 0 hit/clear mismatches.

The initial fixed middle slice withheld 32 of 42 journals for insufficient common clear/floor/wall coverage. A separately pinned common scan slice halfway between the proposed floor and the separated upper source bound restores inside-wall coverage; the NS.20 default scan is unchanged. Compare all hypotheses on identical rays from this slice. The second seed was run after fixing the recipe.

All 1,139 kit tests passed (27 new); the frozen original NS.20 run reproduced with its default slice. The initial, primary, and new-seed runs are separately preserved.

## Method

Use only NS.21 verified discovered face disks and derived incident normal scope to establish a scout request. Sample sixteen bounded asymmetric axial points, retaining at least five paired source hits. Opposite mask and scout views share one geometric direction. An external simulated axial range response supplies paired hit/clear/unavailable values. If all source-like, compare unchanged; if all clear, compare through; the midpoint is then a control-only floor hypothesis, never measured depth. For a pocket, require a consistent horizontal upper first-hit range strictly between source interfaces and unchanged lower hits. Mixed, missing, slanted or double-pocket responses withhold. Paired background/appearance occupancy contradiction with an edit hypothesis withholds; unchanged can give a no-edit decision with the mask contradiction retained.

Generate the full NS.20 unchanged/pocket/through hypotheses using the discovered patches, fixed proposed scan height and two nonparallel oblique directions. The scan height is pinned in NS.22 and the NS.20 request replay reuses it. All rows in each of two oblique families must independently fit exactly one hypothesis, which must agree with the axial scout. No mesh exported on the blocked route; hypothetical candidates may be built internally, but only an unapproved winning GLB can leave the gate. No apply or real-sensor claim.

Independently construct analytic target triangle geometry using scoring-only truth patches, independent edge loop ordering, opposite wall diagonals and floor fans. Freeze the public input, private truth, discovery, scout requests, scout responses, plans, gate requests, gate responses and decisions separately before scoring. Fault arms deliberately falsify one or both oblique families, all three range families, a proposed floor or unavailable observations. All coherent false input can still pass a wrong unapproved preview. Holdout rays and local removed volume compare against the independent target. Two-opening cases score individual local previews, never a merged final repair. Exact source binary rollback and NS.20 geometry/normal audits retained.

## Reproduce

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns22.py'
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns22_trial --out /tmp/ns22-fresh --seed 2204026 --count 2
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns22_trial --out /tmp/ns22-holdout --seed 2209027 --count 1
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns22_trial --out /tmp/ns22-fresh --rescore --expected-pins /path/to/external-pins.json

[Public synthetic measurements](../../results/round2/ns22/measurements.json).

Proposed NS.23: calibrate additional view/range evidence in deliberately imperfect images and explicitly budget local multi-opening composition; no unapproved application.
