# Step 09A.14 — action-aware source acquisition (pilot)

**Decision:** Retain 09A.12 certification as the comparison baseline; do not promote the more expensive ranking on this evidence.

## Experimental design

48 cases (44 public input groups), 12 families, two fresh seeds, 24 intentional controls. Four novel families: offset elbow, scalloped web, staggered notches, and fork contact. One blind-recess pair restricts camera availability. Initial plans, the shared prefix, follow-up plans, exact replies and outputs were frozen in order, then independently audited and scored. The published seed commitment, code hashes and seals are integrity references; they are not the private seed values or case answers.

The fixed repair algorithm is 09A.13 selective split: preserve the original batch seed, try connected changes, subdivide blocked groups and verify each accepted increment, the final aggregate and exact rollback. Its cap is 48 extra attempts and 4,096 cumulative changed cells. All acquisition arms use the same starting packet, frozen four calibrated signed rays and their replies; the follow-up rays may differ but every arm receives twelve. The mask-only and four-ray comparisons share one output each. Certification reuses 09A.12 no-extra-ghost priority. Contact adds modest weights near directly supported cells, near blocked repair support, and on face-neighbor empty cells adjacent to the currently verified occupancy. Action shortlists the top three contact-ranked rays at each of twelve positions, groups equal hypothetical first-hit codes, examines at most two weighted codes per ray and simulates an unchanged selective search capped at four extra attempts. The hypothetical score rewards newly accepted changes and penalizes loss of prefix-accepted changes, combining a discounted action benefit with contact priority. Unexamined hypothesis mass contributes zero action bonus. Scheduling discounts overlap; stable camera/raster ordering breaks ties. Contradictions use the certification fallback without speculative search. A one-ray simulation uses the actual shared prefix plus one hypothetical reading; it neither assumes the other requested rays have arrived nor estimates a joint distribution over all future replies.

## Fresh pilot results

| Policy | Rays / case | Corrected | Residual wrong | Eligible support | Eligible uncommitted | Exact fixes | Harm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mask only | 0 | 1,703 | 8,397 | 1,703 | 0 | 0 | 0 |
| Shared prefix | 4 | 1,845 | 8,255 | 1,857 | 12 | 0 | 0 |
| 09A.12 certification | 16 | 2,913 | 7,187 | 2,943 | 30 | 2 | 0 |
| Contact context | 16 | 2,830 | 7,270 | 2,846 | 16 | 2 | 0 |
| Counterfactual action | 16 | 2,868 | 7,232 | 2,883 | 15 | 2 | 0 |

Starting from 10,100 wrong cells across the study, certification corrects 2,913, contact 2,830 (-83 vs certification), and action 2,868 (-45 vs certification; +38 vs contact). All 240 independently audited policy/budget outcomes have zero verified harm; all 24 intentional controls remain unchanged. The shared four rays correct 1,845 cells versus 1,703 with masks only. At 16 rays the action arm commits 99.5% of eligible cells, not a claim of overall reconstruction accuracy. 7,232 wrong cells remain, of which 15 are directly eligible but uncommitted. 3 defective cases are invisible to available signed first-hit cameras. 4 action outcomes contain source conflicts. Across all outcomes the maximum extra group-attempt count is 41 (cap 48).

The action arm leaves fewer eligible cells blocked (15 vs 30) but acquires less direct support overall (2,883 vs 2,943). Certification and action each obtain 270 disagreeing replies; the count alone does not measure what the replies certify. At family level, staggered notches account for -26 cells of the action-baseline difference; twisted ribbons improve by +3. These are observed tradeoffs, not a proof of why a particular ranking fails.

| Comparison | Paired outcome |
|---|---:|
| Contact vs certification | 2 wins / 32 ties / 14 losses |
| Action vs certification | 3 wins / 34 ties / 11 losses |
| Action vs contact | 8 wins / 40 ties / 0 losses |

## Source budget and computational cost

| Policy | Actual replies | Disagreeing replies | Changed plans | Prefix group checks | Dry runs | Dry-run group checks | Final group checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 09A.12 certification | 768 | 270 | 0 | 0 | 0 | 0 | 246 |
| Contact context | 768 | 271 | 36 | 33 | 0 | 0 | 138 |
| Counterfactual action | 768 | 270 | 39 | 33 | 2,234 | 1,262 | 116 |

Each full-budget arm receives 768 exact synthetic source replies in total (not hypothetical planner codes or physical range sensor readings). Action runs 2,234 distinct hypothetical one-ray searches (limit 72 per case) with 1,262 extra subset gate checks inside those searches. The prefix and final subset checks are listed separately. These are instrumentation counts, not wall-clock measurements or a count of every verifier operation. A hypothetical code is never an observation; after the four measured replies, all twelve follow-up requests are frozen before any follow-up replies arrive.

## Family breakdown: corrected cells at 16 rays

| Family | Certification | Contact | Action | Action vs certification |
|---|---:|---:|---:|---:|
| blind recess | 22 | 22 | 22 | +0 |
| conflicting mask | 0 | 0 | 0 | +0 |
| enclosed cavity | 0 | 0 | 0 | +0 |
| fork contact | 705 | 695 | 695 | -10 |
| missing segment | 24 | 28 | 28 | +4 |
| offset elbow | 530 | 519 | 523 | -7 |
| opposed shifts | 402 | 397 | 400 | -2 |
| scalloped web | 213 | 201 | 209 | -4 |
| staggered notches | 178 | 152 | 152 | -26 |
| straight bridge | 396 | 396 | 396 | +0 |
| thin flange | 156 | 148 | 153 | -3 |
| twisted ribbon | 287 | 272 | 290 | +3 |

## Public CLI

Use the same calibrated-case packet format as 09A.13. Obtain trusted calibrated source replies to the selected camera/pixel coordinates; do not supply predictions as readings. Use the action acquisition planner and exact frozen prefix/follow-up requests, then the fixed selective verifier against actual replies. Export the verified occupancy, evidence-only committed/uncommitted layers and review journal to a separate output directory. The input remains untouched.

```sh
python kit/action_acquisition_cli.py plan CASE initial.json --policy action
# Supply only the first four requested calibrated readings in prefix.json.
python kit/action_acquisition_cli.py follow CASE initial.json prefix.json follow.json
# Supply all measured readings in replies.json, preserving the prefix.
python kit/action_acquisition_cli.py review CASE initial.json replies.json out --followup follow.json --prefix prefix.json
```

Other policy values: `certify_no_ghost`, `contact`; restrict camera availability with `--views`. Provisional initial rays after the first four are not the frozen follow-up. Outputs: `verified.npy`, `selective_layers.npz` and `review.json`. Full adaptive review requires the genuine prefix, recomputed frozen follow-up and matching source coordinates. No candidate overwrite.

## Limits and next investigation

This is a small matched synthetic pilot, not statistical evidence of general model superiority. Exact calibrated orthographic first-hit codes, 64-cube voxel grids, supplied stroke/operation/part counts, and candidate-derived hypotheses do not represent arbitrary RGB photographs. Scenario weights are heuristics, not calibrated posterior probabilities. Contact proximity does not prove a geometric attachment. One-ray counterfactuals can miss dependencies across rays, and four extra attempts can underestimate what the full 48-attempt verifier later permits. The component-count, witness and non-regression gates do not prove physical/manifold/rigging integrity. No autonomous AI arm, RGB/depth estimator, or production geometry behavior has been evaluated or changed here. Unobservable alternatives need new calibrated source measurements/views or explicit intent, not invented material.

09A.15 proposed: sequential acquisition in small batches. Retain the same 16-real-ray budget, supplied stroke and unchanged selective verifier. Compare a frozen 4+12 plan with 4+4+4+4 live-response replanning, with equivalent availability and deterministic ties. Test fresh families and seeds, paired controls, conflicts and hidden alternatives. Report corrected and newly eligible cells, residual unsupported/blocked cells, paired wins/ties/losses, and extra subset checks plus wall time. Do not tune this result on the same answer key, infer hidden depth from a hypothesis, or relax evidence and topology checks.

[Aggregate measurements](../../results/round2/09a14/measurements.json) · [Public summary](../../results/round2/09a14/summary.html)
