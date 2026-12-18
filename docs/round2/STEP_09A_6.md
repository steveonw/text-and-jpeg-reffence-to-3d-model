# Step 09A.6 — paired active-observation pilot

## Decision

The agent is potentially useful as an evidence investigator, not yet as an autonomous sculptor. Keep the existing 09A.5 deterministic transaction, evidence localization, non-regression and rollback gate. No renderer, mesh export, production carver or model default changes.

## Pre-registered experiment

[Protocol](09a6/PROTOCOL.md) and generator, selection policy and independent scoring code were hashed before either arm selected a view. A fresh committed 63-bit seed generated 18 synthetic 64³ occupancy-grid cases (14 distinct initial input groups, 16 distinct agent post-observation groups). The same anonymous diagnostic inputs, candidate renders, semantic notes, source availability and typed proposal menu were supplied to both arms; one additional source observation and one proposal maximum per case, or abstain. The rule-based arm used the 09A.4 ranking, explicit functional-axis notes and observed-deficit fallback. The other arm was one actual independent AI sub-agent with no conversation history, given only the anonymous packets and then its own source replies and menu. Separation was cooperative in a shared workspace, not hardened OS isolation. The truth grids were not written until both arms' outputs were sealed; the seed and nonce were then revealed. Identical input groups must make identical choices.

Source evidence is calibrated orthographic binary masks or ideal exact first-hit range (not depth inferred from natural RGB). Additional axis foreground witnesses are protected. Dry-run typed edits must be directly certified by free/hit cells, improve supplied evidence, respect the 4,096-cell limit, not increase connected solid components, and not regress supplied masks or range. No unsupported addition, freeform geometry editing or candidate rendering as source evidence. Exact inverse replay protects the immutable base. Independent scoring validates receipts and source measurements.

## Paired findings

| Measure (18 matched cases) | Deterministic | Actual AI agent |
|---|---:|---:|
| True erroneous cells initially | 3,029 | 3,029 |
| Additional source requests | 7 (6 masks, 1 range) | 13 (10 masks, 3 range) |
| Unique requesting initial groups | 5 | 9 |
| Committed/improved cases | 6 | 8 |
| Exact corrections | 4 | 5 |
| Abstained | 12 | 10 |
| Rejected selected proposals | 0 | 0 |
| Previously correct cells harmed | 0 | 0 |
| Clean controls changed (3 per arm) | 0 | 0 |
| Exact rollbacks | 6/6 | 8/8 |
| Cells corrected | 1,476 | 1,572 |
| Remaining true errors | 1,553 | 1,457 |

Two AI wins, sixteen ties, zero losses. The AI corrected 96 more cells, leaving 6.18% fewer errors, at the expense of four more masks and two more exact range observations. Both arms shared the same maximum per-case budget, but actual sensor expenditure was unequal. Neither model achieved general reconstruction.

- Finger surface without initial localization: control abstained (20 error cells); agent requested z+ exact range and restored 15 certified hits, leaving five.
- Ambiguous two-channel passage without an explicit intent note: control abstained (81 error cells); agent requested z+ mask and removed 81 certified excess cells.
- Explicit functional-axis notes resolved equivalent channel cases for both arms. The visible bridge remained partly wrong (88 → 24) for both, while the boss ranged from 30 to 25 errors for both. Contradictory prong web, missing source, fully enclosed void and deeper blind recess remained unresolved.
- The AI also queried unnecessary views for some clean, already measured and enclosed-void cases. An extra observation is not automatically valuable. Exact range stops at the first hit; it does not prove the hidden interior.

**Posthoc matched-observation diagnostic (not another blinded trial):** run the original deterministic menu selector on precisely the agent's acquired evidence, requesting nothing new. All 16 group selections match and all 18 final grids are byte-identical. This localizes the observed advantage to active source acquisition (and additional spending), not geometry choice or superior sculpting. It does not establish that the AI is more efficient at equal actual cost.

## Verification and reproduction

- [Aggregate paired score](../../results/round2/09a6/measurements.json), [count-only review](../../results/round2/09a6/summary.html), [matched-observation numbers](../../results/round2/09a6/matched-observation-replay.json), [reproduction status](../../results/round2/09a6/reproduction.json). The full preregistration receipts, case-level score and recorded choices are reserved for the private evidence archive.
- Nine new tests; all 123 loadable kit tests passed. Eleven historical tests could not load because scikit-image was unavailable. Private offline reviewer tested across all 18 cases, camera switching, rationale and withheld-source reveal via Node DOM interaction harness (not a real-browser layout test).
- Replayed recorded choices, both sealed receipts and paired numeric score byte for byte from scratch; this is **not** a second model inference run. The private Library archive includes initial and revealed packets, source views, truth, rationale summaries, shared gate receipts, exact rollbacks, replay and offline viewer; public findings omit source images and private rationales.

The public kit contains the common policy harness and aggregate-report generator. The separate private archive contains all nine pilot tests and the fresh recorded-decision replay, including the fixture generator, independent scorer and sealed record. Run from the unpacked private archive with kit dependencies installed:

```sh
python -m unittest discover -s tests -p test_agent_trial.py
python kit/reproduce_agent_trial.py results/recorded-choices.json /tmp/cpu3d-09a6-replay
cmp /tmp/cpu3d-09a6-replay/score.json results/measurements.json
```

One small, cooperative, one-agent pilot, not an adversarial blind trial or a statistically meaningful population estimate. Actual source requests differed; exact model token count, energy and compute were unavailable. Controlled masks and exact synthetic range do not establish natural-photo reconstruction, arbitrary camera performance, noisy-sensor robustness, SDF/mesh edits or production safety.

## Proposed next investigation: 09A.7 matched-cost active observation

Before any additional experiment, preregister actual comparable sensor cost tiers (mask vs range), equalized view counts/costs and stopping criteria; distinguish the ability to decline an uninformative view from unequal spending. Develop an improved deterministic active-view policy on a separate development family, then freeze it before scoring a fresh sealed family. Repeat independent agent decisions over multiple seeds/runs; include noisy/calibrated camera observations, disagreement, and unobservable controls. Compare error reduction per observation/cost, worst-region/axis error, unnecessary requests, correct abstention and exact rollback. Evaluate negative space, procedural CAD and adaptive local resolution separately. Do not begin Step 10 rigging by assuming unresolved fingers or other anatomy are repaired.
