# NS.4 — Intelligent observation and calibrated range

18 December 2026 | Experimental reconstruction research after NS.3.
This is not a production repair, real-camera depth estimator or autonomous
agent test. The renderer pin, production meshes, defaults, and independent
10A.1 deformation queue are unchanged.

## Question

NS.3 showed that multiple wrong masks can agree, and that requiring an entire
brush transaction to be visible in an extra review rejects good cuts too.
Can a program request the observation most likely to resolve its uncertainty,
then start **new, independently corroborated smaller strokes**? How much does
an ideal calibrated first-hit range measurement add beyond silhouettes?

## Protocol

The fixed registered local body and DDA camera/ray model from NS.2/3 are
retained. Seven new legal camera directions (two near-axis top/bottom,
two further near-top, two oblique and one side) are defined separately from
the existing initial cameras and three completely disjoint final review
directions. No global change to NS.2's view dictionary or protocol.

### Acquisition options and planning

- Mask: an available binary silhouette pixel certifies a traversed ray as
  empty only when background; a foreground ray does not locate depth.
- Range: an ideal calibrated **inclusive first-hit traversal-step interval**
  [lo, hi] on a registered ray (integer DDA step ordinal, not metric sensor
  distance). All cells strictly before lo are conditionally known empty;
  protect every possible first-hit cell in [lo, hi]. Cells behind that
  interval remain unknown. A background ray is empty; an unavailable or
  absent range entry does not imply emptiness. Some fixtures give ±1-step
  intervals rather than exact first hits. This discrete measurement is
  simulated from the hidden grid and is deliberately more informative than
  ordinary photos. It is not an RGB-to-depth algorithm.
- A finite 20-hypothesis planning bank, including straight, tapered, sloped
  and asymmetric openings plus solid/paint, is weighted by initial RGB and
  mask fit and the arm's own previous replies. Weights are a heuristic,
  not calibrated probabilities. Rank legal views by expected coverage of
  unresolved candidate cells, disagreement and one-witness bonus. A
  predicted reading is **not** actual evidence and grants no edit authority.

Equal request counts: two full 44×44 views per active arm, including
unavailable replies which still consume one request. No repeat view and no
holdout view is selectable. Fixed mask uses near-axial top and bottom; fixed
range is a strong baseline using **two near-top angles** so it can investigate
a blind pocket. Adaptive mask and adaptive range choose their two views from
the same seven-view bank, sequentially. Compare within each modality for
policy performance; full range maps and masks have different real-world
costs, so count equality is not equal sensor expense. No-edit and initial-two
(no new requests) are separate controls.

The public-only operator reads anonymous public initial inputs and **only the
specified replies in its own arm's history**. The first wave is frozen before
the oracle answers; then the second is selected and frozen before its answer.
Requests carry source hashes and exactly one view per case per arm; the
oracle emits only requested arrays and binds them to the receipt. All two-wave
replies and final transactions are frozen before reading private holdout for
scoring. The private fixture oracle is a deterministic simulator, not another
AI or actual camera. Its metadata and receipts check integrity rather than
physical authenticity.

### New transaction gate

Start from the original solid prior, not any previously accepted or rejected
NS.3 edit. Require at least two distinct line directions per removed cell
(one fresh independent acquisition for active arms). Exact opposing
directions count once. Exclude any measured possible occupied surface,
including conflicts. Use radii 3, 6, 9 and 10.5 cells with maximum 96
cells per stroke, 32 attempts and 2,048 edits overall. Retain NS.3's new
foreground loss, solid-connectivity and per-component witnessed through-path
checks. Keep unconfirmed cells unchanged. Replay recomputes exact requests
and transactions; rollback refuses altered/stale state.

Final review uses three previously withheld **accurate simulated range**
views for all arms, not part of the two-request acquisition allotment. It
vetoes the whole frozen candidate on new foreground loss, removal of a
measured possible surface or no relevant available review ray. It never
grants authority, salvages a rejected transaction, or refits it. Real-world
independent review would itself have an acquisition cost.

## Results: 62 fresh synthetic cases

Two independently seeded 31-case batches, separate from development. 52 have
accurate initial/acquired evidence when available, 10 deliberately corrupt
initial and/or acquired observations (single source, coherent sources,
wrong geometry and shifted acquisition). Controls include 4 sealed/unsealed
identical-visible cases, 4 ambient paint/pocket cases in two pairs with unavailable new
views, uncertainty intervals, missing requests, unavailable final review,
handles, and 8 tapered/sloped/asymmetric new shapes.

### Recovered cells after final review

| Policy | Correct / 52 accurate cases | Wrong / 52 accurate cases | Correct / 20 visible blind recesses | Wrong / 10 corrupt cases |
|---|---:|---:|---:|---:|
| No edit | 0 | 0 | 0 | 0 |
| Initial two | 0 | 0 | 0 | 0 |
| Fixed mask | 7,965 | 0 | 0 | 0 |
| Adaptive mask | 8,117 | 0 | 0 | 0 |
| Fixed range (two near-top views) | 18,563 | 0 | 8,285 | 0 |
| Adaptive range | 18,396 | 0 | 8,118 | 0 |

The clean target is 28,013 cells, including 10,362 in 20 visible blind
recess cases (not the unavailable ambient/holdout controls). The fixed range
baseline recovers 66.27% overall and 79.96% of those blind-recess cells, while
mask-only recovery of the blind recesses is zero. Fixed range leaves 9,450
clean target cells unresolved. Exact geometry in only 15 of 52 clean cases,
including unchanged truly flat cases; not a solved reconstruction. All 10
visible true through paths were recreated by both active mask and range
policies. In the two ±1-step interval fixtures fixed and adaptive range each
recover 1,092/1,666 cells without false removal. Missing-source through-hole
cases leave partial residual geometry, not invented readings.

**Adaptation is not yet a demonstrated range advantage.** Each active arm
made 124 requests across the 62 cases. Adaptive mask recovers 152 more valid
cells than fixed mask (+1.91% relative). It acquired 111 available views vs
110 fixed. Adaptive range used the same unordered two views as fixed range
on 61/62 cases and recovered 167 fewer cells (-0.90%). On the sole different
view pair, a sloped-floor new-shape pocket,
the fixed pair recovered 355 cells and adaptive pair only 188. The fixed
registered top-opening prior makes near-top range a strong strategy. Do not
conclude that the adaptive chooser is superior: next testing needs varied
openings, access restrictions, unknown orientations and more informative
acquisition choices.

### Corruption before independent review

| Policy | Wrong removals in corrupt cases before final veto | After final veto |
|---|---:|---:|
| Fixed mask | 3,512 | 0 |
| Adaptive mask | 3,804 | 0 |
| Fixed range | 5,098 | 0 |
| Adaptive range | 5,098 | 0 |

All four active arms generated false paths in six deliberately corrupted
cases before the review; all six were vetoed for lost foreground by the
accurate disjoint review. Single incorrect initial masks and wholly erroneous
initial masks followed by clean acquisitions did not authorize false cuts.
Range flags 922 conflicting possible-surface cells across each range arm;
this is a conflict count, not a count of actual errors that would otherwise
be edited. Both range arms also vetoed two otherwise positive transactions
(1,224 intended cells total) with unavailable independent holdout.
Even idealized range is unsafe when source geometry/calibration is wrong;
zero final wrong cells is a result conditional on these fixture controls
and accurate review. A corrupt or completely occluded holdout may fail.

All four pairs (8 cases) with identical initial **and actually requested**
observations produced identical requests/transactions with no edits,
including sealed hidden voids. All 372 scratch transactions including
controls rolled back byte-for-byte. No production geometry was changed.

## Reproduce

Use fresh directories and independent seeds. Install NumPy/SciPy/Pillow.
```sh
python -m unittest discover -s tests -p test_negative_space_ns4.py -v
python kit/negative_space_ns4_trial.py generate --out out/ns4-example --seed 123456
python kit/negative_space_ns4_trial.py plan --public out/ns4-example/public --out out/request1.json
# Record request SHA256 separately before acquisition.
python kit/negative_space_ns4_trial.py respond --public out/ns4-example/public --private out/ns4-example/private --request out/request1.json --receipt SHA1 --out out/reply1
python kit/negative_space_ns4_trial.py plan --public out/ns4-example/public --request out/request1.json --reply out/reply1 --request-receipt SHA1 --out out/request2.json
python kit/negative_space_ns4_trial.py respond --public out/ns4-example/public --private out/ns4-example/private --request out/request2.json --receipt SHA2 --out out/reply2
python kit/negative_space_ns4_trial.py freeze --public out/ns4-example/public --request out/request1.json --reply out/reply1 --request-receipt SHA1 --request out/request2.json --reply out/reply2 --request-receipt SHA2 --out out/ns4-pred
# Record FREEZE_SHA256 before scoring the private holdout.
python kit/negative_space_ns4_trial.py score --public out/ns4-example/public --private out/ns4-example/private --request out/request1.json --reply out/reply1 --request-receipt SHA1 --request out/request2.json --reply out/reply2 --request-receipt SHA2 --pred out/ns4-pred --receipt FREEZE_SHA --out out/ns4-score
python kit/negative_space_ns4_trial.py aggregate --score out/ns4-score --out out/ns4-aggregate.json
```

All **545 complete kit tests passed**, including 33 new focused NS.4 tests.
The independent first final public-only replay reproduced both request files,
predictions and freeze receipt byte-for-byte. Full private evidence including
original request/reply arrays, private truth and held-out range intervals,
score rows and replay source is retained in Library. The development attempt
detected a NumPy integer serialization issue in scoring; corrected before
the fresh final protocol. No decision threshold or acquisition strategy was
tuned on final scores.

## Next NS.5 — Observation quality, pose and spatially targeted range

The strong fixed range baseline is already near the best tested policy for
this registered top-opening fixture. Stress the decision mechanism with
openings on different surfaces/orientations, blocked views, ambiguous pose,
varying object scale and range resolution/calibration errors. Compare fixed
and adaptive under exactly the same view and **sparse ray or close-up pixel**
budgets (including review cost). Test whether a small calibrated range sample
or localized close-up can certify a useful brush region rather than capture
two entire depth maps. Require independent source and protected surface
checks, reserve genuinely unobserved cases, separate no-view from wrong-view,
and preserve revertibility. Only then attempt natural references or Kai;
shadow-inferred depth remains a shape hypothesis rather than measured depth.
