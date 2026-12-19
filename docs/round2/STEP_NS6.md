# NS.6 — Coverage-aware independent review

18 December 2026 | Synthetic reconstruction research. NS.5 exposed
26 false removals that passed an accurate but sparse independent check.
This step asks whether the original brush can retain only independently
confirmed empty cells, and whether a different review sampling policy
recovers more of the candidate under the same cost. No Kai model,
production carving, renderer code, runtime pin or 10A.1 deformation
changes.

## Protocol

Two freshly seeded 43-case batches (86 total) retain NS.5's six signed
opening faces, known 10/12/14-cell registered cubes, tilted elliptical
holes, shallow cuts, paint, paired indistinguishable controls, blocked
views, missing source, range intervals, and corrupt acquisition. Ten
additional cases per batch include a pocket over-deepened by one cell,
an oversized rim, shifted mixed geometry, two shallow false groove
proposals against paint, two review pixel-bound cases (one mixed
acquisition error, one accurate), interval review, shared false shape
across acquisition and review, and a partly unavailable review.
Only the anonymous initial images, supplied size, legal view inventory
and review calibration bounds are given to the operator; neither true
geometry nor actual error mode is public.

The NS.5 acquisition planner, gate, and journal are unchanged. Each arm
(spread/static/adaptive at Q=24/48) proposes one frozen transaction after
two Q-ray acquisition views. Review uses a disjoint bank, two Q/2-ray
views. Each comparison policy therefore has 3Q=72 or 144 total requested
rays (including missing attempts), four camera requests. For an efficient
paired comparison the same acquisitions are shared, as are the same
legacy review replies for three policies. Only the two distinct review
schedules are queried. Counts are measurement attempts, not sensor time,
camera cost or motion cost.

| Policy | Review request | Decision |
|---|---|---|
| Whole | Original NS.5 delta-targeted | Whole transaction veto; nominal pixel assumption |
| Select nominal | Identical legacy request and reply | Independently empty cells only; nominal pixel assumption |
| Select robust | Identical legacy request and reply | Independently empty cells only; declared coordinate bound |
| Cover robust | New coverage-weighted request | Same robust selective decision |

The nominal arms intentionally ignore the declared horizontal pixel
bound in the offset stress control, modeling the old calibration
assumption; they are not recommended for uncertain coordinates.
All arms use the reported first-hit range interval. Robust decoding
considers every feasible ray in the declared horizontal +/-1 pixel
neighborhood (or the single exact pixel when bound=0). Only the
**intersection** of empty prefixes across feasible rays is independent
empty evidence. The **union** of possible first-hit interval cells is
protected. Invalid/unavailable returns grant no permission. An ordinal
outside a feasible traversal excludes that coordinate hypothesis; the
simulator marks a return outside nominal ordinal range unavailable.
The ray bound is supplied, not estimated. An unmodeled shift or
incorrect/correlated sensor can still lie. These are simulated first-hit
traversal ordinals, not metric depth or RGB-estimated range.

Partition the frozen proposed cell IDs into three disjoint sets:
- confirmed empty (direct review prefix, no possible hit in review);
- protected (any possible hit, including conflict with a prefix);
- unknown (neither confirmation nor protection).

Protected is not necessarily occupied; unknown is not necessarily solid.
The initial NS.5 two-direction acquisition authorization remains a
precondition, not something independent review can bypass. Selective
review can only subtract from the proposed removal set, never add an
edit. Replay original accepted brush strokes over the confirmed subset,
rerun foreground/connected-component/opposite-face path guards, then
save a new hash-bound reversible journal. Observe that incomplete
positive support may split or weaken a useful cut. No filling, smoothing,
inpainting, hole drilling, or interpolation.

Coverage targeting evaluates possible visible prefixes of the *frozen
candidate*, gives bounded extra priority to small disconnected regions,
adds a first-proposed-surface probe priority and discounts spatial overlap.
This is hypothetical planning only. The two review views are selected
before replies; no review view is borrowed from training. A hypothetical
prefix is not a reviewed prefix.

## Evidence isolation

Each acquisition request is receipted before the oracle reply; the NS.5
candidate is frozen before any review request. The NS.6 review request
binds the protocol source, anonymous packet, declared calibration and
candidate receipt. The simulator serves only requested pixels (two
review schedules). The public-only operator then freezes the resulting
four review journals per acquisition arm before the scorer sees the
private answer. The scorer replays the complete NS.5 acquisition and
NS.6 review plans and all journals, verifying hashes and exact rollback
before privately scoring. This is separate-process deterministic
execution on copied public-only files, not a separate AI or a security
sandbox. Receipts check reproducibility, not sensor authenticity.

A separate retrospective replay applies the old whole veto and new
selective gate to the 66 previously scored NS.5 cases using the exact
same old requests/replies. It is reported separately from fresh trials;
no extra review rays were acquired. This is a regression replay, not a
second blind test.

## Findings — direct replay of the NS.5 failure

The old whole-review outputs reproduce exactly for all 66 historical
cases and all six acquisition arms. With the very same old review
rays, selective review stops all 26 false spread-24 removals (20 and 6
in two coherently shifted cases). It also withholds 39 previously
accepted correct cells (149 -> 110); they lacked sufficient cell-level
independent confirmation. Adaptive-48 retains 4,561 of 4,941 correct
cells (92.31%), with zero errors and the same 11 true opposite-face
paths. This is a useful regression: no additional samples, not a blind
new result. See ns5-replay.json.

## Fresh 86-case results

64 cases have accurate acquisition data (including deliberately missing
and bounded/interval observations), 20 have manipulated acquisition
with an independently accurate or bounded review, two deliberately
share the same erroneous shape across sources. The latter are **not**
included in the independent-review totals. Independent-review targets:
18,026 cells (16,442 accurate-acquisition, 1,584 acquisition-error).
Each policy/case counts the same target once. Across all six acquisition
arms and two review schedules, 37,152 acquisition rays and 37,152 review
rays were actually requested, 74,304 in the paired simulation.

| Acquisition / total budget | Whole valid / wrong | Select robust valid / wrong | Cover robust valid / wrong |
|---|---:|---:|---:|
| spread / 72 | 175 / 24 | 126 / 0 | 43 / 0 |
| static / 72 | 3,420 / 0 | 3,314 / 0 | 3,316 / 0 |
| adaptive / 72 | 3,838 / 0 | 3,643 / 0 | 3,602 / 0 |
| spread / 144 | 555 / 10 | 505 / 0 | 305 / 0 |
| static / 144 | 5,439 / 0 | 5,437 / 0 | 5,417 / 0 |
| adaptive / 144 | 5,819 / 0 | 5,762 / 0 | 5,724 / 0 |

All entries in this table exclude the two shared-wrong-source cases.
The full numeric JSON also reports the nominal selective comparator.
Whole review retained 24 false spread-24 and 10 false spread-48
removals when review was accurate/bounded. All selective variants
happened to retain zero false cells in these independent-review fixtures
(including the nominal selective comparator; no demonstrated nominal
false-cut advantage from the bound on this batch). In the four shallow
false-groove cases, the adaptive-48 proposal contained 112 wrong cells,
all rejected by every policy.

### Recovery versus uncertainty

The adaptive-48 whole veto retains 5,819 correct cells under trusted
acquisition; selective robust retains 5,249, and cover robust 5,194.
But in the six mixed depth/rim/shift cases, whole veto keeps none
(550 correct and 161 wrong cells proposed), while selective robust
keeps 513 correct and rejects every wrong cell; cover robust keeps
530 correct. One mixed case recovered 195 correct cells after review
instead of the whole-veto zero. The stricter gate preserves partial
good cuts rather than simply throwing the entire edit away.

Across all 84 independent-review cases, adaptive-48 keeps 5,762 valid
cells with legacy review and robust selective acceptance vs 5,819 with
whole-veto. It is not free or exact: many truly empty cells are not
reviewed. In the four +/-1-pixel review-bound cases, adaptive-48 nominal
selection retains 158 valid cells (no false cells observed in that
small group); robust selection retains zero. Intersections across
plausible neighboring rays are very conservative. Better registration
or independent measurements would be needed to recover these cells.
Six blocked cases remain untouched; two fully unavailable review cases
withhold 564 proposed correct adaptive-48 cells. The partially
unavailable review cases preserve some independently verified cells.
Four observation-identical pairs stay identical and unchanged.

### Coverage plan did not beat the stronger legacy review schedule

For 144-ray adaptive, coverage-aware review increases mixed-case
recovery from 513 to 530, but reduces trusted recovery from 5,249
to 5,194; overall independent recovery is 5,724 vs 5,762.
For spread-24 it recovers only 39 trusted cells vs legacy selective
122, indicating that prioritizing predicted visible prefixes can
miss sparse disconnected candidate cells. Do not replace the legacy
review schedule by default. Coverage targeting is an experimental
alternative; the improvement is in the **cell-by-cell decision**, not
a universally better review sampler.

### Independent-source limit

When both acquisition and review use the same erroneous alternative
geometry, review cannot establish truth. In the two deliberately
shared-source cases for adaptive-48, whole-veto keeps 429 bad cells,
legacy selective robust keeps 390, and cover robust keeps 367.
Those false cells were actually classified as confirmed empty by the
misleading source. There is no general safety guarantee even with
precise calibration: independent direction is not independent source.
These results explicitly fail the gate for trusting an autonomous
production repair. No real-photo or Kai transfer claim.

## Verification and next NS.7

All 599 kit tests passed (24 new). All 516 fresh acquisition candidates
and 2,064 reviewed policy journals replayed deterministically; every
reviewed journal restored the prior bytes exactly. Historical replay
checks 792 reviewed journals against the prior and reproduces the NS.5
baseline. A separate public-only repeat of the five-case development
batch produced byte-identical review requests, final journals and
manifest. Both final fresh freezes preceded either private scoring.
No new production/default changes.

NS.7 should distinguish independent camera directions from independent
**source provenance/calibration**. Simulate shared wrong geometry,
independent contradictory color/mask/range evidence, source-family
correlation and bounded registration errors. Compare two directions
from the same acquisition family with cross-family confirmation at a
matched budget. Use calibration anchors or observed surface intervals
to detect shared shifts; do not treat more agreeing rays from one
corrupted source as increased certainty. Quantify abstention, false
removal and legitimate salvage. Retain NS.6 per-cell approval as a
conditional control; no automatic repair until independent-source
and out-of-distribution tests pass. Unknown body pose, real metric
range, real image transfer and 10A.1 remain separate gates.

## Reproduce

Use the pinned kit environment. Run
`python -m unittest discover -s tests -p test_negative_space_ns6.py -v`.
The private Library archive includes executable score/replay scripts,
all original frozen files, test logs and retrospective NS.5 data.
The public repository contains source, aggregate measurements,
historical aggregate and this protocol, not private answers or per-case
journals. The new handoff is a supplement to the historical plan PDF.
