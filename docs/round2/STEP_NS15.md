# NS.15 — Protected source-only smoothing hypotheses

18 December 2026 | Live plan v1.67 | Static single-vertex preview research, no production edits.

NS.14 discovered where a local brush could safely be placed on a dense indexed source. NS.15 proposes how a single vertex might move inside that receipt, without using an answer key or measured depth. Smoothness is a prior, not proof of a defect. The method is restricted to the supported NS.13 static height-graph primitive and complete normal support, not arbitrary denoising, multi-vertex smoothing or hole filling.

## Proposal and guards

- Pin and replay the NS.14 region receipt. Compute ordinary one-ring normal-direction Laplacian as a diagnostic comparator only. It is not an approved mesh and does not use evidence or semantic labels.
- Fit a quadratic height surface to original patch vertices except the seed; compare nested inner (nearest 60%, at least 8) and outer (all, at least 12 total) supports. Projected origin strictly inside each convex support, full six-coefficient rank and condition <=160. Radius-normalized fits; residual and intercept disagreement <=1.8% of median normal-support neighbor distance, gradient disagreement <=3 degrees. Nested samples are NOT independent physical evidence.
- Refuse a >22-degree crease between adjacent unchanged patch faces (exclude faces incident to the seed so the candidate defect does not automatically trigger its own guard). This is geometric protection, not semantic recognition of fingers, fabric or shoes.
- Estimate normal from outer fitted gradient. At most 22-degree rotation from original region frame; reframe around the original vertex, recertify original IDs and complete normal halo, refit with same two scales, require residual/slope agreement and refined normal within 3 degrees. Below 1.5% of local median edge or four EPS, no change. Max displacement is 32% of median edge and <=0.2 scale units. Actual float32 positions and unchanged NS.13 swept-prism/face-normal checks remain mandatory. No new vertices or triangles.
- Extra clearance preservation: expand each affected triangle's old/new swept AABB by 10% of median local edge plus EPS, scan ALL original faces outside the patch. For candidate overlap, use separating unit-axis gaps for the full swept convex hull of old/new triangle against other triangle (coordinate axes, hull face normals, triangle normal, cross products of edges); require a verified gap larger than the margin plus EPS. Otherwise refuse. This is a conservative lower-bound separation check, NOT an exact physical thickness estimate, global self-intersection certificate or topology-safe Boolean operation.
- A source-only fit can merely produce a hypothesis. Bind externally supplied camera directions and declared families; retain all NS.13 continuous range visibility, uncertainty, contradiction/missing evidence and exact rollback checks. Canonical digests pin source, region, analysis, request packet and response. Rebuild each stage before preview or restoration. No apply command; exclusive output creation. Source RGB is not a physical range.

## Frozen fresh experiment

Seed 1503026, 39 sources (two variants of 19 families plus 547,596-triangle dense source). Planar dent/bump, curved/tilted/jittered dent, clean plane/curve, ridge/groove, sole edge, wave detail, intended nub/pit, thin wall, nearby separate sheet, protected halo, authored normal, remote occluder, wrong-direction target. The two intended nub and two intended pit sources are BYTE IDENTICAL to their paired bump/dent defect sources respectively, with identical public packets and analysis/requests but different hidden targets. Frozen public source and truth separately; all analysis and requests freeze before independent Moller-Trumbore simulated ranges, responses freeze before preview, previews freeze before scoring.

| Source-only proposals, not approvals | Ordinary | Protected |
|---|---:|---:|
| Suggestions | 37 | 19 |
| Improve target seed distance | 23 | 15 |
| Harm unchanged seed | 14 | 4 |

On the 16 intentional/clean cases, ordinary smoothing harms 14; protected geometry leaves 12 unchanged (clean planes/curves, ridge/groove, sole edge, wave detail), but still suggests a wrong change on the four identical intentional pits/nubs. No method using only identical source observations can infer which hidden design is intended. On the two thin-wall and two nearby-sheet controls, the added separation band refuses potential movements; protected halo and authored normal each refuse twice as well. Four no-change, sixteen guards, nineteen hypotheses; two of the nineteen fail visibility before requests (remote occluders).

17 requests yield 25 journals. 11 correct unapproved previews, max moved vertex error 1.01e-11 world units; 12 overlay-only including all four intentional feature cases under honest ranges, two wrong-direction target cases, missing ranges and single false family; two knowingly false previews when BOTH declared families fabricate matching range on intended nubs (error 0.00138/0.00142 world units). All 25 exact original-byte rollback, all indices and unrelated position/normal/UV/color/material/image bytes preserved. No actual sensor, agent or authenticated independence. Ordinary baseline improves all 23 scripted defect seeds in isolation but may introduce collateral geometry issues; the protected approach is deliberately conservative, not a claim of universal superiority.

## Matched NS.14 carryover (separate)

Regenerate the two NS.14 alternate-frame Delaunay controls with equal source SHAs. The new fit estimates a 12.48-degree and 10.79-degree direction adjustment. Both then fail the unchanged swept-prism guard. Correct action: neither receives a range request or preview. A better estimated direction does not establish safe clearance. Separate published carryover results; not included in the 39-source counts.

29 new regression tests cover fit rank/coverage, identical-input ambiguity, protected detail, clearance band, occluder, wrong directions, missing replies, tampered packet/receipt/analysis, exact rollback. Score: [frozen measurements](../../results/round2/ns15/measurements.json) and [carryover](../../results/round2/ns15/carryover.json).

## Reproduce

    python -m unittest discover -s tests -p test_negative_space_ns15.py
    python kit/negative_space_ns15_trial.py --out ns15-run --seed 1503026 --count 2
    python kit/negative_space_ns15_trial.py --out ns15-run --rescore
    python kit/negative_space_ns15_carryover.py --out ns15-carryover
    python kit/negative_space_ns15_carryover.py --out ns15-carryover --replay
    python kit/negative_space_ns15_cli.py --help

CLI creates an analysis from source, region receipt and pinned digest; request adds externally supplied calibration JSON with directions and families, not measured range. Preview requires pinned packet, response and all upstream digests. Rollback restores original source bytes after verification.

## NS.16 gate

Controlled bounded addition/removal of material, distinct from single-vertex height-graph movement and arbitrary topology surgery. Test protected thin gaps, holes, bridges, sealed/open cavities and innocent protrusions. Begin with synthetic controls and earlier certified lattice/negative-space tools; do not weaken NS.13–15 guards or substitute shape priors for range evidence. Compare what local surface displacement can solve against what truly needs connectivity or occupancy changes. Keep actual model edit and independent measured depth open; 10A.1 remains separate.
