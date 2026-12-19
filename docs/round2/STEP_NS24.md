# NS.24 - Compose independently supported local negative-space previews

19 December 2026 | Proposed plan v1.76 | Synthetic experiment only

## Goal and implementation

Individual correct holes do not guarantee a correct combined model. Replay each selected NS.22 local journal (discovery, scout, plan, two oblique range families, decision and candidate bytes) against the **same original source and calibrated image packet**. The optional NS.23 registration is frozen in the synthetic trial for shifted inputs. No model is used as a new source simply because it has an unapproved preview.

For 2-3 explicitly selected local journals, reject duplicate receipts or components, shared interface faces or vertices, overlapping complete incident normal-support halos, protected faces, touching/overlapping padded projected prism boxes, incomplete individual evidence or invalid source/packet/replay pins. The common calibrated axis makes disjoint projected boxes a conservative bound on the new wall/floor volumes. The existing local clearance and topology checks are unchanged. A partial-overlap guard is separately unit-tested with synthetic box bounds; duplicate receipts are the end-to-end exactly overlapping selection control. General intersecting repairs are not solved.

Reassemble each subset (4 for two parts, 8 for three) from the original source, preserving retained triangle order, original nonnormal attribute prefixes and original binary/accessors/materials. Remap new floor vertices and recompute area-weighted normals only in complete affected incidence. Verify combined manifold edge/vertex links, component count, Euler delta and exact original normal refresh inventory. Limit aggregate subset faces and vertices to 2.5 million each and requested range rows to 1,000. This is a bounded pilot, not a dense-Kai performance benchmark.

Request common, candidate-neutral pixels/rays inside and outside each opening and across the joint region from two additional nonparallel directions. Each family must distinguish the intended full subset from every proper subset with at least two distinguishing rows. Every observation must match the full subset within the original strict scale-local tolerance and each family must uniquely select it, independently. Missing, conflicting, biased or subset-only range evidence withholds the whole selected combination. There is no partial fallback and no apply. Directions are different but the simulation shares one oracle; independent physical acquisition has not been demonstrated.

## Main results (two separately seeded 17-case trials)

| Result | Primary | Second seed | Total |
|---|---:|---:|---:|
| Correct unapproved combined previews | 7 | 7 | 14 |
| Correct local openings in those previews | 16 | 16 | 32 |
| Composition guards before joint acquisition | 4 | 4 | 8 |
| Joint overlay only (no preview) | 5 | 5 | 10 |
| Wrong unapproved combined previews | 1 | 1 | 2 |
| Authorized / applied | 0 | 0 | 0 |

Correct combinations included two through-holes, two pockets, mixed through/pocket, three mixed, three pockets with remapped floor vertices, registered shifted views and bounded joint-range jitter. In total, 14 through-openings and 18 pockets. Independent scoring uses source truth patch IDs, opposite wall diagonals and floor fans, two held-out full-scene directions over each local region plus bridge/gap samples, and an independent removed-volume and retained-face audit. Across correct previews: 9,352 holdout rays, zero hit/clear disagreement, maximum range error 1.536e-08 normalized local units, maximum independent normal error 2.251e-06 degrees, 5,920 outside-scope face-normal records unchanged (summed over previews). Source binary rollback and nonnormal prefixes exact.

The guards stop shared normal halo (both local previews passed), duplicate selection, newly protected neighbor and missing local evidence (two each). The new joint gate withholds a false but locally accepted second opening, missing joint row, one false family, coherent subset-only measurement and biased joint ranges (two each). Deliberately making both the local and joint observations support a false opening still produces two known incorrect unapproved combinations; keep these as red-team controls, not assets. Two correct local previews alone are insufficient. No automatic authorization.

## Important failed fixture experiment

Two earlier 17-condition runs produced **zero** admissible local previews. The first had arbitrary rotations/rounded coordinates and a wider 3x4-cell checkerboard slab; the second used exact axis frames and quantized coordinates yet still failed. Inspection found that an outside corner triangle can touch the rim corner while its other vertices lie on extensions of two different supporting lines. The existing conservative NS.20/NS.21 clearance test requires a single excluding support line whose near vertices are rim vertices; it rejects this configuration even if geometrically compatible. Third fixture recipe used 4x4-cell patches, explicitly oriented exterior corner diagonals through the shared corner, binary-quantized coordinates, exact axis frames and different randomized face/vertex orders; it did **not** relax any clearance threshold. The nearby-halo case offsets the second patch vertically to avoid conflicting exterior corner diagonals. Both failed initial recipes, journals and freeze pins are preserved in the private archive and public numeric outcomes are retained. Therefore this is evidence for composition **conditional on admitted local previews**, not broad robustness across normal triangulations.

## Next gates

NS.25 proposed: private Kai transfer / read-only admission and diagnostics, not automatic repair. First inventory calibrated reference frames, masks, surface topology, clearance refusals, source-face/normal halos and required independent observations. Kai was not changed in NS.24. If unsupported, report precisely what is missing; do not create depth or merge priors as measured evidence. NS.26 independent AI operator comparison and NS.27 consolidation are provisional. 10A.1 joint deformation remains separate. Renderer runtime unchanged. No real-image, dense source, arbitrary Boolean, texture rebake or full-global-intersection proof.

## Reproduction

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns24.py'
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns24_trial --out /tmp/ns24-primary --seed 2404026 --replica 0
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns24_trial --out /tmp/ns24-holdout --seed 2409027 --replica 1
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns24_trial --out /tmp/ns24-primary --rescore --expected-pins /path/to/primary-pins.json

[Public synthetic measurements](../../results/round2/ns24/measurements.json).
