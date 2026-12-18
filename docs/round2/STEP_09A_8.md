# Step 09A.8 — Targeted sparse exact range and comparative caliper prototype

**Primary result:** adaptive leads the four 16-sample arms (761 incremental correct cells). Preserve the baseline controls and retain full-view acquisition for unresolved cases. No renderer, production editor, default gate, or mesh changed.

## Protocol

34 fresh synthetic cases / 27 public input groups, using 28 translated/reparameterized earlier templates plus six novel cases (tapered passages, same-axis recesses, reversed-side recess, hidden cavity, intentional controls). 32 cases / 25 groups have a range source. Four policies request exactly 1, 4, 8 or 16 calibrated pixels from one signed camera; arms start independently, not in sequence. No observation when source unavailable. Spread and hash-random use a padded projected candidate bounding box; targeted scores candidate recesses, internal openings, missing-silhouette feasible rays and expected changes across existing candidate-only alternatives, with soft spatial suppression. Three arms share the legacy-adapted noninitial camera (largest projected area fallback); adaptive evaluates all six signed cameras including initial-axis depth. Candidate worlds do not represent a full rounded-passage hypothesis family. A complete 4,096-pixel frame in each legacy/adaptive-16 camera is a comparator, not an optimum. Count requested and unique new samples separately; exact synthetic calibration; no physical sensor price equivalence.

Requests frozen before opening the evaluator truth folder, outcomes sealed before independent scoring. Each arm uses the same conservative edit menu: all directly supported changes, subtraction only, restoration only, or abstention. Historical 09A.5 verifier unchanged (including singleton protection); no extra mask inferred from unmeasured rays. Unlike 09A.7 full-frame trial, even the full comparator uses range-only evidence. The independent audit reconstructs source coordinates, proposals, gate verdicts and rollback, checks every earlier reading and new source code. Identical initial inputs request identically; identical measured inputs produce identical outputs. An initial audit assertion mistakenly required identical final grids even when new source readings differed; corrected before the numerical score, with no change to frozen requests or outcomes.

## Incremental gain over no-observation baseline

Raw error cells: 11,143; no-observation error cells: 11,030 (correction 113). These are totals over cases, not independent draws.

| Requested pixels | Spread | Hash-random | Targeted (same camera) | Adaptive camera |
|---:|---:|---:|---:|---:|
| 1 | 35 | 0 | 38 | 61 |
| 4 | 35 | 4 | 92 | 242 |
| 8 | 35 | 6 | 165 | 325 |
| 16 | 57 | 7 | 309 | 761 |

Full legacy camera: 3,593; full adaptive-16 camera: 4,389. At 16 rays, 0.3906% of frame pixels are requested per available case (excluding calibration/position overhead). 646 outcomes, 0 previously correct cells harmed summed over outcomes. Numeric JSON gives per-arm case gains, worse cases, requested and unique new sample counts, and group-weighted totals. Adaptive changed camera for 20 cases at 16 samples and chose an initial-axis signed camera on 7 cases. A view can have two distinct signed first-hit depths even when silhouettes match.

## What was and was not recovered

Adaptive 16 recovered 761/4,389 = 17.3% of its same-camera full-frame aggregate gain. A deeper same-axis recess gained 64 cells from 16 samples and 596 from a full frame, while the legacy orthogonal camera gained none. The entirely solid candidate for a rounded bore and the reverse-side recess received no correction in the compared selected cameras; the hidden enclosed cavity remained unresolved. Aperture cues help when the candidate already contains an opening, but candidate morphology cannot prove a fully missing opening. Retain a fallback full-frame or alternate-camera request; this is not a claim of optimal acquisition.

## Development-only comparative measurement brush

The user proposed reversing artist proportional measurement: measure adjacent part sizes, negative space and depth, then use the differences to guide bounded addition or subtraction. The caliper measures centers, widths, thicknesses and gap in candidate cross sections; when fused or merged, use bracketing donors only within a bounded span, and label any interpolated estimate as a hypothesis. No extrapolation across a palm-like end; no correction on a fused or intentional web merely because neighboring parts are separate. On one designed four-section taper, interpolated gap MAE 0.30 cells vs 0.50 for constant left donor. This is a development example, not held-out proof of robustness; zero edits and zero source-depth claims. Actual geometry repair needs source evidence or an explicitly inferred reversible preview.

## Tests, limits and next step

18 new public tests; 151 loadable kit tests passed; 11 historical scorer tests unavailable because scikit-image is absent. Exact synthetic readings only, one fresh seed, correlated twins and shared templates, no AI selection arm, no generalization or sequential acquisition claim. Results and code replayed from frozen input/source protocol; full truth, source generator, requests, replies, logs and journals remain private. No scan or texture-derived depth asserted. Next 09A.9 test aligned visual overlays, shade/color consistency, triangle extremes and unreliable reference controls independently; 09A.10 compare the user-inspired adaptive brush against fixed-radius and no-change/evidence-only controls. Keep inferred variants separate from certified edits.
