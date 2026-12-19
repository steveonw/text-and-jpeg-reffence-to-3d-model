# NS.20 - Paired interface negative-space experiment

19 December 2026. Synthetic fixtures only.

## Results

46 synthetic sources, 64 journals: six correct through-openings, four correct blind-pocket previews, zero honest incorrect previews, 28 geometry/evidence guards, 14 overlays, four sampled no-edit decisions, eight deliberately shared-false wrong unapproved previews, 36 byte-exact rollbacks. Dense synthetic meshes have 122,496 and 547,596 triangles. 2,792 independent honest holdout rays have zero hit/clear disagreements; largest hit error 4.30e-7 local units. All 1,074 tests passed, including 37 new focused tests. Frozen rescore exact.

## Bounded method

Compare unchanged, blind pocket and through-opening on identical source packets. Two explicit disjoint convex projected disk patches require matching reverse-wound rim vertices and separated heights. For a pocket, remove upper disk, stitch vertical paired triangles and copy its floor at a supplied height. For a through-opening, remove both disks and stitch corresponding rims. Require conservative full-scene swept-prism clearance, closed oriented indexed topology, valid vertex links, fixed original positions and original binary prefix, declared normal support scope, protected source faces, nonnormal original attribute bytes, unchanged component count and Euler change 0 (pocket) or -2 (through). Packed geometric normals are refreshed only in scoped complete incident faces. No wall UV rebake or general Boolean.

The fixed 9x9 common scan requires two nonparallel declared lineages with both directions sharing one line. Hit, clear, unavailable are separate. Near-grazing or edge-ambiguous rays do not become clear. Each lineage must independently select the same unique hypothesis on every required row. Missing hit ranges, one false lineage, wrong supplied floor, opposing pockets with material between, and blocked background are withheld. Both coherently false lineages still support incorrect unapproved previews. A hidden cavity is indistinguishable from the unchanged surface under the sampled exterior rays.

The analytic synthetic target checks retained triangles, vertical wall planes and horizontal floor planes independently of candidate triangulation. Holdout rays, volume, wall correspondence and normal support are audited. No real depth, real image evidence, automatic loop discovery, application command, or physical edit authorization.

## Reproduce

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns20.py'
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns20_trial --out /tmp/ns20-fresh --seed 2003026 --count 2
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns20_trial --out /tmp/ns20-fresh --rescore --expected-pins /path/to/external-pins.json

CLI: negative_space_ns20_cli.py (plan, preview, verify, rollback; external pins required). [Synthetic measurements](../../results/round2/ns20/measurements.json).

Proposed NS.21: read-only candidate rim discovery and calibrated reference-mask interpretation, without confusing observed background with missing pixels or treating image darkness as depth.
