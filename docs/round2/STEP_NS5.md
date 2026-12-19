# NS.5 — Sparse range targeting across opening directions

18 December 2026 | Experimental negative-space reconstruction after NS.4.
This does not modify existing Kai models, production carving, renderer
source/pin or the independent 10A.1 deformation work.

## Question

NS.4 measured complete ideal range images, with review as extra cost. Can
targeting a small number of actual range rays help when the opening is not
always on top? Does learning from the first reply outperform a strong fixed
targeted plan, and does sparse review still catch misleading observations?

## Matched-budget protocol

- Registered solid cube prior, side 10, 12 or 14 cells in the existing
  36 x 16 x 36 grid. All six signed opening directions, shifted/tilted
  centerlines, elliptical apertures, paint, shallow pockets and sealed
  interiors. The exterior registration, calibration and cube size are
  supplied, not estimated from photos. Unknown opening direction and shape.
- One initial calibrated synthetic RGB/mask view; the planner is not told
  the opening face or hidden geometry. A 43-hypothesis generic bank
  supplies heuristic weights and predicted range benefits, not probabilities
  or factual authority. A camera bank has two available candidates per
  signed face; some legal cameras are withheld. A separate 12-view bank
  provides review directions, not acquisition choices.
- The **spread** arm uses the two static-priority acquisition views with
  spatially spread pixels. **Static targeted** ranks informative rays from
  the initial evidence and predicted first-wave support. **Adaptive
  targeted** makes exactly the same first request as static, then ranks
  the second view/pixels using only the received first-wave readings.
  Thus static vs adaptive isolates actual feedback, not generic targeting.
- For each policy, each of two acquisition waves requests Q=24 or 48
  distinct pixels in one new view. Two independent review views receive
  Q/2 requests each, targeted at the frozen delta. Total is 3Q = 72 or
  144 sparse rays and four distinct camera requests per policy/case.
  Unavailable measurements cost the same as successful ones. No-edit
  control has zero requests. This counts sampled rays and views, not
  actual device acquisition time, monetary cost, or positioning effort.
- Simulated range is the inclusive first-hit DDA traversal ordinal interval
  [lo, hi] on a registered ray, not metric depth or an RGB-derived
  estimate. A valid empty ray or the prefix before lo can witness empty
  cells; all possible hits are protected. Behind the possible hit is
  unknown. Missing returns provide no evidence. Corruption includes
  shape-substitution, a shifted sampling coordinate, and coherent
  repetition affecting both initial and acquired data.
- Every removal needs two distinct line directions (opposites collapse)
  and at least one fresh acquisition. Protect every measured possible hit
  and reject new foreground loss, increased connected components or an
  unsupported opposite-face empty path. No interpolated or hypothesized
  empty cell receives permission. Use a scratch brush journal (64-cell
  strokes, 1,024 removed-cell cap, 32 attempts), not a production edit.
- Frozen review cannot grant permission. A measured surface removed in
  the journal or lost foreground vetoes the whole edit. No available
  relevant review reading also vetoes. The comparison has the same
  review ray/view budget for all arms. However a relevant sampled review
  ray does not imply all edited cells have been checked. An undiscovered
  wrong cut can survive and remain a risk.

## Isolation and reproducibility

Two fresh 33-case batches; 66 cases, six active policy-budget arms, 396
transactions. The separate deterministic operator directory has only the
copied code, anonymous public initial arrays and requested replies. This
is not a separate AI or a security sandbox. Hidden simulator metadata
contains the shape, corruption and missing-source answers. Each request
is frozen by an external SHA-256 receipt before the simulator emits only
requested rays. Both completed predictions and their journal are frozen
before the withheld review is requested and supplied. The scorer checks
source hashes, public packet integrity, request/reply receipts, the full
deterministic plan and transaction replay, and review targeting before
opening the key. It then measures cell errors and verifies exact rollback.
Receipts provide reproducibility and tamper checks, not physical
authenticity. The synthetic oracle is accurate except in stated corruption
and uncertainty controls.

## Frozen findings

Across the 58 non-corrupt cases there were 13,816 target material cells that
should be empty (including deliberately inaccessible/unknown cells). No-edit
recovers none. Targets are counted separately per policy, not summed across
the policy arms. Eight corrupt-source cases have solid true geometry.

| Total rays per case (including review) | Acquisition policy | Valid cells / 13,816 | Wrong cells, non-corrupt | Wrong cells, corrupt before -> after review |
|---:|---|---:|---:|---:|
| 72 | Spread | 149 | 0 | 64 -> 26 |
| 72 | Static targeted | 3,449 | 0 | 798 -> 0 |
| 72 | Adaptive targeted | 3,693 | 0 | 859 -> 0 |
| 144 | Spread | 495 | 0 | 156 -> 0 |
| 144 | Static targeted | 4,791 | 0 | 1,277 -> 0 |
| 144 | Adaptive targeted | 4,941 | 0 | 1,248 -> 0 |

Targeting is the dominant effect: at 144 rays, adaptive recovers almost
10 times the spatially spread baseline, but only 3.13% more than the
strong static targeted baseline. At 72 rays, actual feedback improves
static by 244 cells (7.07%). The adaptive second camera differs from the
static choice in 37/66 and 35/66 cases respectively (32/58 and 31/58
non-corrupt). At 72 rays adaptive recovers more cells in 16 non-corrupt
cases and fewer in 5; at 144 rays it wins 11, loses 5. No claim of
statistical significance or universal superiority. The larger adaptive
budget recovers 35.76% of all non-corrupt target cells; 8,875 remain.
No nontrivial target shape is restored exactly in any policy. Ten exact
non-corrupt cases per policy were already solid; no recovery is implied.

The 24 visible pocket/groove cases have 5,496 target cells:
spread/static/adaptive recover 207/2,272/2,332 at 144 rays. Across the
24 oriented pocket/through cases (8,366 target), the 144-ray adaptive
arm recovers 3,722, including actual opposite-face paths in 11 cases.
It recovers valid cells for every signed face, but not all cells or all
paths. 72-ray adaptive reaches 12 real paths; larger coverage need
not monotonically improve topology with a finite stroke journal.
The six blocked-opening controls (1,400 cells) recover zero in all
arms, and two first-request-unavailable controls (448 cells) recover
zero. Four +/-1-step range interval cases (1,726 cells) recover
954 with 144-ray adaptive (957 static). Entire review unavailable:
adaptive-48 proposes 390 correct cells across the two controls, then
rolls them back as required. All four indistinguishable pairs have
identical requests, responses, transactions and zero final edits;
this includes sealed voids and ambient paint vs pocket with missing
acquisition. Unresolved is not equivalent to solid.

### Safety finding: sparse independent review is not complete

One bad acquisition (single shape substitute or shifted coordinate)
did not authorize a wrong edit in these eight corrupt-case controls.
Coherent bad initial/acquisition sources did: four targeted-arm
transactions per budget were vetoed by the accurate review, but
the 72-ray spread arm retained **26 false removals in two
coherently shifted cases** (20 and 6). Its review saw some relevant
rays but missed the actual removed surfaces. All 144-ray arms and
the two targeted 72-ray arms happened to reject all corrupt removals
in this test. That is conditional on the available independent review
and these fixtures, not a general safety guarantee. A larger false
region may be easier to target during review than a small false one.
No false opposite-face path survived; this does not establish local
surface correctness.

Each 72-ray arm requested 3,168 acquisition plus 1,584 review rays
over 66 cases; each 144-ray arm 6,336 plus 3,168. Exactly 42,768 rays
across active arms including failed replies. The review pixel target
changes with the arm's delta, but the allocated cost is equal.

## Next NS.6 — coverage-aware independent review

Do not simply increase the brush radius or assume a successful review
means every cut was verified. Measure the fraction of proposed removals
actually confirmed by independent, calibrated empty prefixes. Compare
a whole-journal veto against per-cell supported/contradicted/unobserved
states and bounded selective acceptance. Optimize review to find
small false cuts under coherent sensor/calibration error, not just
large visible disagreement. Include separate independently calibrated
sources, small residual defects and uncertain coordinate/range intervals;
continue measuring recovery vs false removal at matched total view/ray
budgets. Keep high-risk or unreachable cells unresolved. Unknown exterior
pose, realistic sensor mapping and real-photo/Kai transfer remain future
gates, not properties of this fixture. NS.6 is an experimental proposal;
10A.1 is still a separate deformation queue.

## Reproduce

Use the kit's existing Python dependencies (NumPy, SciPy, Pillow) and
pinned CPU3D runtime for the full regression suite.

```sh
python -m unittest discover -s tests -p test_negative_space_ns5.py -v
python kit/negative_space_ns5_trial.py --help
```

The private Library archive contains the exact operator source, both
fresh public/private packets, requests/replies, external receipts,
frozen transactions, review requests/replies, detailed score rows,
development run, test logs and executable replay scripts. Use
`score_batch.sh final-a repeat-a` and `score_batch.sh final-b repeat-b`
to replay the scoring from the frozen files, then aggregate the two
score directories with the CLI and compare the JSON to
`results/round2/ns5/measurements.json`. The public repo includes only
code, protocol and aggregate numeric results, not the private held-out
keys or predictions linked to anonymous cases.

Verification: all 575 kit tests passed, including 30 new focused tests.
All 396 scratch transactions replayed exactly and restored prior bytes.
An independent execution of the deterministic public-only operator on
the first full fresh batch reproduced both request files, predictions,
freeze manifest and review request byte for byte. Both full final scores
were computed only after both edit freezes and review replies existed.
The four-case development run is not pooled with the 66 final cases.
