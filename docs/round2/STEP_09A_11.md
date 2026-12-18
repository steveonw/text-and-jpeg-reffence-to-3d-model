# Step 09A.11 — ambiguity-driven brush measurement selection

The 09A.10 brush proposes shapes, but cannot determine source intent. Here it predicts where plausible alternatives have differing calibrated first hits. Those predictions choose requests, never supply measurements.

## Frozen pilot

48 synthetic cases (two fresh seeds; eight returning and four new geometry families; paired alteration and intentional geometry), 38 distinct public input/availability groups. The public candidate includes an approximate bounded stroke and a supplied part count, sign and axis. All arms share available signed cameras (six except the limited-cavity family: one opposite pair). Exact calibrated simulated first-hit samples, not natural JPEG depth. Candidate variants are fixed/caliper/fitted, unanimous-change consensus and no-change, deduplicated by grid identity. Candidate-only held-out interior donor sections are predicted from remaining neighboring sections and compared by occupied-union error. This checks local fit, not source truth.

All five policies spend exactly 4 and 16 distinct signed rays per case (192 and 768 per policy; four are the prefix of 16). The legacy policy uses the 09A.10 designated stroke depth view. Candidate-only ranks geometric depth jumps and supplied silhouette residuals across available cameras. Disagreement ranks pairwise predicted first-hit inequality across distinct occupancy variants; weighting adjusts votes using held-out donor fit, floors weights, and retains no-change. The staged policy starts with exactly the weighted arm's four rays, freezes replies, rules out variants inconsistent with those exact first hits, then reprioritizes 12 more. If no predicted disagreements remain, the candidate cue fills the matched budget. An indistinguishable status is limited to the tested candidate alternatives and allowed views, not a certificate that every possible geometry agrees. A no-camera input returns no requests. Initial plans and variants, prefix replies, follow-up plans, and outcomes have separate seals. Source simulator and independent scoring retain the private answer key.

All outputs use **the same unchanged evidence-only verifier**, with the same stroke/sign, and no raw brush hypothesis is committed. No default renderer, carver or Kai export changes.

## Findings

| Policy | 4 rays/case corrected | 16 rays/case corrected | 16 ray true candidate first-hit mismatches | Verified harm |
|---|---:|---:|---:|---:|
| Mask only (no extra rays) | 510 | 510 | — | 0 |
| Legacy stroke-depth | 555 | 681 | 229 | 0 |
| Candidate-only | 528 | 538 | 103 | 0 |
| Disagreement | 589 | 700 | 214 | 0 |
| Donor-weighted disagreement | 589 | 719 | 222 | 0 |
| Staged 4+12 | 589 | 598 | 128 | 0 |

Initial error 5,943 cells. All 528 verified case-policy-budget outcomes (including 48 masks-only) harmed zero previously correct cells in this synthetic trial. Weighted vs legacy: five wins, four losses, 39 ties, +38 cells (5.6% over legacy). Sparse recovery remains limited: 5,224 wrong cells remain under weighted. The held-out donor error over occupied union is caliper 827/28,835 (2.87%), fixed 1,036/29,083 (3.56%), fitted 1,636/29,277 (5.59%); 136 held-out sections per method across unique public groups. Fitted complexity is not justified by local donor fit here.

Staged vs identical-initial weighted: 1 win, 9 losses, 38 ties; 121 fewer corrections. After four replies all variants contradicted in 13 cases, one range-compatible variant in 26, two in nine. Only one case retains a predicted first-hit disagreement after the prefix, so the uncertainty objective frequently collapses to generic cues before useful source coverage is acquired. A visible exact mismatch is not necessarily a verified editable cell (protection, connectivity, evidence regressions can veto). In four unwanted sealed-cavity cases, even six signed first-hit images agree with the candidate; no verified correction. The corresponding intentional controls stay unchanged. In the weighted arm 24 cases end with one compatible tested variant (all exact in this pilot), 16 none, eight multiple; this is not a truth certificate. Mask-only already has three sole-compatible but wrong geometries. Never assume a complete hypothesis set.

## Review tool

```bash
python kit/brush_measure_cli.py plan PUBLIC_CASE initial.json --policy weighted
python kit/brush_measure_cli.py plan PUBLIC_CASE staged.json --policy staged
python kit/brush_measure_cli.py follow PUBLIC_CASE staged.json prefix-reply.json followup.json
python kit/brush_measure_cli.py review PUBLIC_CASE staged.json final-reply.json NEW_REVIEW_DIR --followup followup.json --prefix prefix-reply.json
```

Use actual trusted exact calibrated source readings (camera, pixel_xy, code; range kind exact_calibrated_synthetic_first_hit, version 1); do not return candidate-rendered codes. CLI checks requests and coordinate order, verifies staged prefix, rejects tampering or overwritten paths, and exports a separate verified NPY plus compatibility receipt. Use original evidence journal for rollback. API reports incompatibility/ambiguity for review only. 25 new policy and four CLI tests passed; 235 loadable tests passed including the separate CLI run (11 historical fixture scorer tests blocked by missing scikit-image). Public numeric evidence only; full generator, per-case observations, seals, and viewer privately retained.

## Proposed 09A.12 — distinguish, then certify
Separate information seeking (eliminate incompatible alternatives) from verification seeking (measure remaining predicted useful free/hit cells). Do not abandon local correction evidence when all hypotheses are contradicted or only one remains. Keep an explicit unknown alternative, reserve measurement budget for certification and test matched quotas, coverage, paired harm and abstention on new families/seeds. If no obtainable first-hit measurement can resolve a sealed interior, defer to different source evidence or user intent. Do not automatically commit any candidate-inferred geometry.
