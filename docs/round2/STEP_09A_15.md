# Step 09A.15 — response-adaptive acquisition (pilot)

**Decision:** Carry sequential replanning forward as an experimental option into practical transfer testing; retain frozen certification as the comparator. Do not change the production default on synthetic evidence alone.

## Experimental design

48 cases (44 distinct public input groups), 12 families, two fresh seeds and 24 intentional controls. Four new families: braided rails, tapered window, stepped hinge and curved seam. One blind-recess pair restricts availability to opposite signed views on the same axis. Public inputs and initial requests were frozen before source replies; each round of follow-up requests was frozen before the corresponding reply batch. All checkpoints were independently audited against held-out source occupancy only after outcome freeze. The published seed commitment and hashes are integrity references, not the source answer key.

Both arms use the 09A.12 no-extra-ghost certification objective, the same supplied stroke, camera availability, candidate and hypothesis set, and the same 09A.13 selective split verifier. Frozen scheduling uses four measured replies followed by twelve requests selected and frozen as one set (4+12). Sequential scheduling selects four more after the same four replies and repeats after eight and twelve real replies (4+4+4+4). The first eight requested rays and replies are identical between policies; subsequent requests may diverge. Both receive sixteen exact signed first-hit replies per case. The sequential planner recomputes prospective support, scenario feasibility and redundancy scores from the accumulated real evidence rather than treating scheduled hypothetical hits as measurements. No simulation or invented depth can authorize an edit. Each checkpoint runs the fixed verifier on the original candidate; intermediate verified candidates are not progressively overwritten. Each accepted increment and final aggregate pass unchanged evidence, component-count, witness/non-regression and exact rollback checks. The cap remains 48 extra subset attempts and 4,096 cumulative changed cells.

## Matched measurement trajectory

| Strategy / checkpoint | Rays / case | Corrected | Residual wrong | Eligible support | Eligible uncommitted | Exact fixes | Harm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mask only | 0 | 1,711 | 6,885 | 1,711 | 0 | 0 | 0 |
| Shared prefix | 4 | 1,866 | 6,730 | 1,879 | 13 | 0 | 0 |
| Frozen / 8 | 8 | 2,191 | 6,405 | 2,209 | 18 | 2 | 0 |
| Sequential / 8 | 8 | 2,191 | 6,405 | 2,209 | 18 | 2 | 0 |
| Frozen / 12 | 12 | 2,396 | 6,200 | 2,420 | 24 | 2 | 0 |
| Sequential / 12 | 12 | 2,405 | 6,191 | 2,429 | 24 | 2 | 0 |
| Frozen / 16 | 16 | 2,521 | 6,075 | 2,549 | 28 | 2 | 0 |
| Sequential / 16 | 16 | 2,537 | 6,059 | 2,570 | 33 | 2 | 0 |

The starting candidates contain 8,596 wrong cells in aggregate. Masks alone correct 1,711; four shared replies correct 1,866; eight shared replies correct 2,191. At twelve rays frozen corrects 2,396 and sequential 2,405. At sixteen rays frozen corrects 2,521 and sequential 2,537 (+16). Across 384 validated checkpoint outcomes (311 distinct within-case evidence audits with exact-evidence duplicates checked for equality), harm is zero and all 24 intentional controls remain unchanged. The final paired comparison is 8 wins / 39 ties / 1 loss. Exact full fixes: 2 frozen and 2 sequential.

Frozen leaves 6,075 wrong cells, including 28 eligible but uncommitted and 6,047 outside current direct authority. Sequential leaves 6,059 wrong cells, including 33 eligible but uncommitted and 6,026 outside current direct authority. Frozen commits 98.9% of directly eligible cells and sequential 98.7%; these are not overall model-accuracy percentages. 3 defective cases are indistinguishable to available signed first-hit cameras. 4 final sequential outcomes contain conflicts; conflicting evidence remains unable to authorize edits. Maximum extra group attempts across the trial: 46, cap 48.

Sequential changes the final request plan in 40 of 48 cases and receives +6 more disagreements with the original candidate. It obtains +21 directly eligible cells but leaves +5 more eligible cells uncommitted. The resulting correction change is +16 cells (+0.63% relative to frozen correction). The extra repairs are modest, not uniform across families, and do not establish general superiority. All 14 frozen-chain tamper checks rejected modifications.

## Paired outcomes

| Checkpoint | Sequential relative to frozen | Correction difference |
|---|---:|---:|
| 8 rays | 0 wins / 48 ties / 0 losses | +0 |
| 12 rays | 6 wins / 41 ties / 1 loss | +9 |
| 16 rays | 8 wins / 39 ties / 1 loss | +16 |

## Post-hoc preview transitions

| Policy / transition | Newly corrected | Previously corrected restored to original | Cases with fewer corrections |
|---|---:|---:|---:|
| frozen / 8 to 12 | 207 | 2 | 0 |
| frozen / 12 to 16 | 125 | 0 | 0 |
| sequential / 8 to 12 | 216 | 2 | 0 |
| sequential / 12 to 16 | 134 | 2 | 0 |

This additional diagnostic was computed after the frozen primary score. Intermediate views are verified at their current evidence budget, not permanent commits. As actual evidence changes, a later review may restore some formerly corrected cells to the unchanged original candidate while committing others. Restoring an original wrong cell is not a harmful change to an originally correct cell. No case has a smaller correction count at the next measured checkpoint here, but individual corrected cells are not necessarily monotonic. Use the final verified candidate, and present earlier previews as provisional rather than as irreversible edits.

## Planning and verification cost

| Instrumentation metric | Frozen | Sequential |
|---|---:|---:|
| changed followup | 0 | 40 |
| final group gate checks | 178 | 245 |
| group gate checks | 432 | 513 |
| measured disagreement | 228 | 234 |
| planner calls | 48 | 144 |
| ranking slots | 576 | 960 |
| rays | 768 | 768 |
| reviewed prefix group gate checks | 29 | 29 |
| scenario builds | 48 | 144 |
| Diagnostic eight-ray extra subset checks | 101 | 101 |
| Diagnostic twelve-ray extra subset checks | 153 | 167 |

Both full-budget strategies receive 768 actual replies in total. Frozen has one feedback-conditioned follow-up planning phase; sequential has three. Across all cases these are 48 vs 144 follow-up calls, in addition to 48 shared initial calls. Ranking evaluates 576 vs 960 slots: the first sequential extension deliberately reproduces all twelve legacy rank slots then emits only four, followed by two four-ray replans. The extra work does not imply more measured rays. Group gate checks sum the diagnostic 8/12/16 reviews; final group gate checks and the shared prefix checks are reported separately. The table separates planner instrumentation from verifier subset checks and diagnostic checkpoint evaluations. These deterministic counts are not wall-clock measurements or counts of every verifier operation. Timing is kept outside the sealed score. The diagnostic eight- and twelve-ray reviews are for scoring. A user can choose to render those checkpoints, but the planner does not use the audited private truth score.

### Separately recorded primary-run timing

| Recorded primary-run phase | Wall seconds |
|---|---:|
| initial | 1.8713 |
| source prefix | 0.2969 |
| planner 4 | 8.6850 |
| source 8 | 0.2373 |
| planner 8 | 1.8459 |
| source 12 | 0.2532 |
| planner 12 | 1.7003 |
| source 16 | 0.2760 |
| ledger | 0.1123 |
| review | 6.6771 |
| independent audit | 5.7454 |
| total | 27.7010 |

Primary-run wall-clock times are aggregate phase times on the test host, including overhead such as checking frozen sections. Planner 4 includes both frozen and sequential follow-up calls; planners 8 and 12 are sequential-only phases. These are not isolated per-policy benchmark durations, physical acquisition times, or reproducibility claims.

## Family breakdown at sixteen rays

| Family | Frozen / 16 | Sequential / 16 | Sequential minus frozen |
|---|---:|---:|---:|
| blind recess | 11 | 11 | +0 |
| braided rails | 259 | 264 | +5 |
| conflicting mask | 0 | 0 | +0 |
| curved seam | 299 | 298 | -1 |
| enclosed cavity | 0 | 0 | +0 |
| missing segment | 21 | 22 | +1 |
| offset elbow | 681 | 683 | +2 |
| staggered notches | 168 | 170 | +2 |
| stepped hinge | 31 | 33 | +2 |
| straight bridge | 363 | 363 | +0 |
| tapered window | 388 | 389 | +1 |
| twisted ribbon | 300 | 304 | +4 |

## Public CLI

Inspect the exact stage-planning and review commands with python kit/response_acquisition_cli.py --help. Freeze each plan before acquiring its actual calibrated reply batch. The CLI validates the complete plan/source chain and applies the unchanged selective verifier to a separate verified result. Generated scenario codes are never measurements. Keep the original candidate untouched.

    python kit/response_acquisition_cli.py plan CASE CHAIN --policy sequential
    python kit/response_acquisition_cli.py follow CASE CHAIN CUMULATIVE_SOURCE NEXT_CHAIN
    python kit/response_acquisition_cli.py review CASE CHAIN CUMULATIVE_SOURCE OUT

Use a new chain filename for each follow-up stage. Supply actual cumulative source replies preserving the previous order and values. Repeat follow after the eight- and twelve-ray checkpoints for the sequential policy, then review the latest chain with all sixteen replies. The frozen policy uses only one follow after four. Restrict camera availability at plan time with --views. Hashes and replay verify internal consistency, not source trust; retain the frozen snapshots and obtain actual independent calibrated measurements.

The full private experiment replay reproduced all eleven stage seals and the score byte-for-byte. The 42 new planner/CLI tests passed. Checks validate the experiment and software chain, not the independent authenticity of user-supplied source measurements.

## Limitations

This is a matched synthetic pilot on cubical 64³ occupancy with exact orthographic first hits, masks and supplied stroke/part parameters. The cases do not establish performance on unconstrained RGB photographs, unknown cameras, shading, noisy depth, segmentation errors, nonmanifold meshes or rigging. Candidate-derived hypotheses and local probes are ranking heuristics, not calibrated probabilities. Component counts and occupancy constraints do not guarantee physical articulation, topology quality or mesh integrity. Opposite signed rays are not independent camera axes. Measurement cost and replanning compute are different; matched rays do not imply equal wall time. Hidden geometry needs new calibrated source evidence or explicitly labeled intent. No autonomous AI arm, production geometry change or actual-character repair is claimed here.

## Next investigation

09A.16 proposed — practical transfer gate on Kai and Kestrel. Freeze candidate geometry, references and held-out calibrated views; predeclare observable defect regions and clean controls; compare mask/evidence-only and frozen certification plus sequential acquisition if justified, under matched budgets. Where calibrated depths are unavailable, test inspect-only and explicitly unresolved flags. Do not fabricate range evidence or substitute candidate renders for true references. Report camera, scale and mesh-transfer limitations. Require observable defect improvement in held-out views without worsening clean regions, support accounting, valid geometry, reversible repairs and explicit ambiguity reporting. Preserve production defaults. If the evidence is insufficient, keep geometry unchanged and report what is missing. Finish the 09A research chain with a transfer decision before Step 10 skeleton/skinning work, rather than tuning this synthetic answer key indefinitely.

[Aggregate measurements](../../results/round2/09a15/measurements.json) · [Public summary](../../results/round2/09a15/summary.html)
