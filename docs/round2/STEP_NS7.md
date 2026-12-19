# NS.7 — Source-family provenance and calibration

18 December 2026 | Synthetic experimental reconstruction after NS.6.
NS.6 stopped wrong cuts when the independent review was truthful, but
a review sharing the acquisition's erroneous geometry confirmed 367
wrong removals in two adaptive-48 common-source controls. This step
separates independence of camera direction from upstream data/source
independence. It does not change production carving, Kai, the renderer,
the pinned runtime, or the separate 10A.1 deformation queue.

## Matched-budget experiment

Two fresh 47-case batches (94 cases). The prior 33-case NS.5 fixture
family includes six opening directions, paint, shallow cavities,
unavailable/blocked/interval cases, identical observable pairs and
corrupted acquisition. Add 14 source scenarios per seed: A-only
shared shape, concealed A/B shared shape, concealed A/B/C shared
shape, known A/B alias, shared A/B with C mask/RGB only, mixed rim,
small painted false groove, exact shifted calibration, partial
anchor, conflicting anchor, falsely reassuring anchor, missing B,
false B solid and accurate independent mask/RGB.

The base NS.5 planner and brush still produce a frozen candidate from
anonymous initial RGB/mask and two Q-ray acquisition views, all from
source family A. Q=24/48. For every candidate, legacy delta-targeted
review chooses two disjoint camera directions and Q/2 pixels per view.
Reserve two pixels per view for measured calibration fiducials instead
of object samples. Thus each schedule costs 2Q acquisition + Q review
attempts: 72 or 144, four camera requests, and four review anchor
attempts already charged. Failed measurements still cost. Same object
pixel list (Q/2-2), same camera directions, same proposed delta for
all review schedules; four schedules differ only by source channel.
The deterministic simulator shares identical overlapping block replies
across schedules. Equal attempts are not a claim of equal physical
device time, money, motion or modality cost.

| Policy | Schedule | Review authority |
|---|---|---|
| same_nominal | A+A | Ignore anchors; same acquisition family, one empty review prefix |
| same_calibrated | A+A | Calibrated, but still permits acquisition family |
| split_union | A+B | Calibrated, any source prefix (including acquisition lineage) |
| split_external | A+B | At least one declared external-lineage prefix |
| external_nominal | B+B | External lineage, ignores anchors (control only) |
| external_range | B+B | Calibrated external lineage |
| diverse_external | B+C | Any calibrated external lineage |
| diverse_two | B+C | Two distinct calibrated external lineages per cell |

B and C are declared independent of A except the known-alias control,
where channel B has upstream lineage A. The concealed common-error
controls deliberately break that declaration. In the two mask/RGB
challenge types C has mask/RGB rather than range: a background pixel
can certify an empty traversed ray, a foreground pixel and its color
cannot identify depth. Preserve compatible sampled foreground rays
during application. Count nominal candidate mask disagreements and
dark foreground readings as diagnostic signals; shading/RGB never
grants removal authority. This is a concrete test of silhouette
versus range information, not measured photometric depth. C's
calibration fiducial readings are separately simulated known markers,
not depth inferred from its object RGB.

### Calibration and cell authority

The artificial external fiducials have known integer code baselines
12 and 20 and opposite slopes. Two measured codes obey
z0=12+u+d and z1=20-u+d, where u is a horizontal pixel offset and
d an additive traversal ordinal bias. Both are deliberately bounded
to the integers -1, 0, +1. Filter the nine possible (u,d) pairs
against the actually received inclusive anchor intervals:
- unique pair: exact correction within the fixture assumptions;
- multiple pairs: propagate every feasible correction;
- no anchor available or inconsistent anchors: no direct permission
  from that view/channel. Other available sources may still witness.
The nominal arms read the same anchor slots but deliberately ignore
the corrections. A dishonest anchor may look exact; the equations
do not verify that a physical marker/source really is trustworthy.

Map each observed range to each feasible corrected ray and subtract
the corresponding ordinal bias. Only the intersection of feasible
empty prefixes certifies emptiness; the union of possible first-hit
cells protects candidate material. A positive mask has no point-depth
authority. An unobserved cell remains unresolved. Collapse evidence by
declared upstream lineage, not camera direction or channel label.
Across all review sources, a possible hit overrides empty authority;
a policy requiring an external lineage cannot rely on A or its known
aliases. The two-external policy requires both distinct external
lineages to confirm the individual cell. Independent directions remain
an acquisition prerequisite in the original NS.5 journal.

Selective acceptance cannot expand the frozen delta. Re-run original
accepted brush strokes on the confirmed subset, preserving training
and review foreground, connected components and directly supported
opposite-face empty paths. Freeze a separate reversible journal
per policy. No filling, extrapolation or RGB-only inferred depth.

### Isolation and receipts

The copied public-only deterministic operator gets the anonymous
registered packet, channel metadata (declared lineage/modality, not
actual error), and only requested replies. Every acquisition request
is hash-receipted before the reply; freeze the candidate before review
selection. Review request binds the public packet, declared lineage,
source code and candidate receipt. Each schedule repeats the same
camera/pixel inventory with designated channels. The oracle serves
only those pixels and anchors. Each reviewed journal and manifest is
frozen before the private scorer replays all requests, replies,
calibration choices and journals, verifies rollback, and opens truth.
This is process-separated deterministic execution, not an autonomous
AI, cryptographic sensor authentication or a security sandbox.
Unknown exterior pose, continuous metric depth, real-sensor
calibration and real photos remain out of scope.

A separate retrospective source-exchange experiment with the two
known NS.6 shared-error controls uses the exact original acquisition
requests/replies and frozen candidates, but **new simulated review
sources and calibration anchors** at the same review attempt budget.
It is deliberately not a new blind result or reuse of the original
review samples. The same fictional model A is retained; B and C are
generated independently from the hidden true model for this test.

## Results — frozen fresh batches

Seeds 7310091 and 7290031; 94 fresh cases; six acquisition arms
(spread/static/adaptive × 24/48); 564 frozen candidates and 4,512
reviewed journals, all replayed with exact rollback. Both final
manifests were frozen before either private score. The five-case
development batch replayed identical public-only request, journal
and manifest bytes. All four intentionally indistinguishable
observable pairs produced identical decisions and no edits.
40,608 scheduled acquisition attempts and 81,216 scheduled review
attempts across the four schedules (9,024 review anchor attempts);
overlapping deterministic blocks are reused. 28 new focused tests;
627 total kit tests passed.

The following are **correct / wrong removed cells**, summed over the
specified fresh case groups, at adaptive-48 (144 attempts per policy).
Groups shown overlap; never add their rows as if disjoint. The hidden
shared group includes the mask-only challenge and both shared A/B
and shared A/B/C scenarios. Trusted acquisition includes missing
measurements, not known corrupt acquisition. 'Only A wrong' includes
ordinary corrupted acquisitions and the new A-only/rim/paint
challenges, with honest B/C.

| Group (cases) | A+A calibrated | A+B any | B+B external | B+C any external | B+C both external |
|---|---:|---:|---:|---:|---:|
| All (94) | 7547 / 2889 | 7197 / 2329 | 6319 / 750 | 6955 / 686 | 3579 / 172 |
| Trusted A (60) | 4610 / 0 | 4609 / 0 | 4609 / 0 | 4570 / 0 | 2741 / 0 |
| Only A wrong (14) | 441 / 1265 | 434 / 880 | 434 / 0 | 434 / 0 | 124 / 0 |
| Concealed A+B sharing (2) | 249 / 213 | 249 / 213 | 249 / 213 | 249 / 180 | 163 / 0 |
| Concealed A+B+C sharing (2) | 316 / 296 | 316 / 296 | 316 / 296 | 316 / 296 | 179 / 172 |
| Known A/B alias (2) | 138 / 232 | 138 / 232 | 0 / 0 | 0 / 0 | 0 / 0 |
| Hidden A+B, C mask/RGB only (2) | 249 / 213 | 249 / 213 | 249 / 213 | 146 / 210 | 0 / 0 |

At adaptive-24 (72 attempts), across all 94 cases A+A calibrated
retains 4,524 correct / 1,995 wrong; B+B external 3,755 / 595;
B+C any 3,918 / 481; B+C both 1,265 / 84. There is a real coverage
cost to requiring two external families. Even in trusted A cases at
144 attempts, B+C both recovers 2,741 vs B+B's 4,609 correct cells.
No global zero-false-cut guarantee; both two-family false-path
controls in the 94-case adaptive-48 batch remain when all three
families share bad geometry. Neither the number of labels nor
camera angles proves independence.

### Calibration and shading controls

Adaptive-48 external B+B, same review sample/anchor budget:
| B status (2 cases each) | nominal correct / wrong | calibrated correct / wrong |
|---|---:|---:|
| Exact shifted | 222 / 32 | 212 / 0 |
| Partial anchor | 372 / 0 | 44 / 0 |
| Conflicting anchors | 156 / 28 | 0 / 0 |
| Dishonest exact-looking anchors | 206 / 28 | 206 / 28 |

With partial or contradictory anchors, abstention is expected;
B+C any recovers 272 and 144 correct cells respectively (zero
wrong), using other honest evidence. B missing: B+B 0/0, B+C any
278/0. B false solid: B+B 0/0, B+C any 90/0. Exact-looking lies
still authorize wrong cuts in external B+B; in the tested lying
anchor pair B+C both gets 160/0, not a proof against all calibration
faults. The two mask-only groups each had 44 dark foreground samples
in B+C review; the concealed sharing group had seven nominal
mask disagreements, the truthful group none. Dark foreground is not
a hole. Mask observation cannot prove a blind cavity's floor or depth;
B+C both abstained in both groups. B+C any still committed 210
wrong removals on the shared A/B mask challenge.

### Retrospective NS.6 source exchange

At adaptive-48, two known prior shared-error controls:
| Review | Correct | Wrong |
|---|---:|---:|
| Original NS.6 shared review | 346 | 367 |
| New calibrated A+A | 328 | 382 |
| New A+B union | 293 | 251 |
| New A+B requiring B | 135 | 0 |
| New B+B external | 319 | 0 |
| New B+C any external | 319 | 0 |
| New B+C both external | 90 | 0 |

Correct and wrong counts are against hidden truth, with the same
original frozen candidates but newly simulated review samples.
Source-exchange improvement is conditional on actual independence.

## Decision and next step

Keep production and Kai untouched. NS.8 should compare fixed-source
budgets against conflict-aware source escalation and explicit
provenance verification/trust states. An unavailable or unverified
source, suspected common lineage, or dishonest calibration must
remain distinguishable from confirmed independent geometry. Charge
every audit/acquisition attempt; test truthful, hidden aliases,
shared error, missing data, unknown pose/calibration, and identical
observables. No source may self-certify its independence, and no
RGB/shadow evidence may invent point depth. Real acquisition and
metric calibration remain later separate validation gates.

Public aggregate: [measurements.json](../../results/round2/ns7/measurements.json)
and [NS.6 retrospective](../../results/round2/ns7/ns6-replay.json).
The compact numeric arrays use the named policy and calibration
columns in the file; full anonymous packets, truth, audit/replay
and visual evidence are retained separately in the private archive.
