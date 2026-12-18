# Step 09A.5 · Evidence-guided reversible local edits

**A correction that looks better in one camera can still be geometrically wrong.** A mask is an existential observation along a ray; trusted background can certify emptiness, but a foreground pixel does not locate material. This experiment builds a bounded deterministic transaction kernel, not a free-form sculptor or a production reconstruction replacement.

[Public count-only review](../../results/round2/09a5/summary.html) · [Measurements](../../results/round2/09a5/measurements.json) · [Public worker](../../kit/fixture_edits.py) · [Supervisor](../../kit/check_edits.py) · [Tests](../../tests/test_edits.py)

## Fresh seed 9505; replays 901 and 9404

| Check | Per seed |
|---|---:|
| Anonymous cases | 21 |
| Original 09A.3/4 fixture cases | 15 |
| Extended measured/unmeasured cases | 6 |
| Accepted evidence-only transactions | 5 |
| Exact true occupancy corrections | 5 |
| Removed certified excess cells | 282 |
| Restored independently measured hit cells | 96 |
| Exact rollback hashes and replay | 5 |
| Clean controls changed | 0 / 6 |
| Unresolved incorrect cases retained | 10 |
| Harmful foreground-removal / free-space-add probes rejected | 42 / 42 |
| Mask-compatible wrong-depth thumb hypotheses rejected | 2 / 2 |
| True cells harmed / held-out axis mask regressions | 0 / 0 |

The visible finger bridge loses 64 excess cells. An independently visible one-layer mechanical bore web loses 109; both are correct subtractions. Sparse exact source first-hit range measurements support a 30-cell boss restoration and a 36-cell organic finger-surface restoration. A mixed mechanical transaction removes a 109-cell web and restores a 30-cell boss. The boss and finger surface have identical original masks in the corresponding unmeasured cases, which abstain; the full thumb's two minimal-depth variants both satisfy the initial outline yet each has 754 true error cells on seed 9505 (vs 762 in the original). Neither is eligible.

On each seed the five accepted patches match truth exactly after independent scoring, and the 16 retained cases include six clean and ten incorrect models. This is deliberately not a claim of whole-model reconstruction: seed 9505 total true error cells fall from 17,910 to 17,532. No candidate-generated camera observation or shading becomes source evidence. The sparse range samples are ideal exact calibrated synthetic first-hit measurements, **not monocular depth**, not inferred from masks or simulated clay, and not available for the unmeasured controls. Two fresh runs produced identical prior, hypothesis and edit receipts, scores and private reviewer HTML.

## Protocol

1. Start from the exact six-file packet and verified public 09A.3 / 09A.4 outputs. The only new public input is a hashed JSON file of source range samples; each sample has camera, integer pixel coordinates and first-hit boundary code 0–64 in the existing calibrated convention. Zero means an empty ray; positive code proves the one hit cell and cells toward the camera free, not material behind it. Empty sample list means no source range. Opposite masks count once. Conflicts block all commits conservatively.
2. Keep the Boolean grid as immutable authoritative base for this experiment. Propose `subtract_observed_empty` and/or `restore_measured_hit`, with sorted C-order cell indices, half-open XYZ ROI, 4,096 changed-cell maximum, base SHA-256, evidence SHA-256 and proposed-result SHA-256. Every proposal is dry-run on a disposable copy. Proposals from 09A.4 and targeted harmful counterexamples are challenged independently, not promoted automatically.
3. Require per-cell evidence. Protect measured occupied witnesses and the last foreground ray support. Check pointwise non-regression of all available mask rays, exact range samples, observed-free / measured-occupied cells, nonempty solid and no increase in 6-connected solid components (fixture-specific policy). Require strict evidence improvement without trading one failed ray for another. Pure shading, candidate-only clearance, a plausible shape, and a unique surviving hypothesis cannot authorize anything.
4. Commit only the deterministic union of supported additions and subtractions if every gate passes. Store typed proposal, verdict, prior/result hash, evidence hash and proposal receipt. Rollback verifies the current result then inverts exactly the typed cell changes; replay recomputes eligibility and compares the receipt. Tests reverse a two-transaction stack and reject stale bases, altered proposal, evidence, ROI, repeated cells, oversized edit and out-of-order rollback.
5. Freeze the entire journal and result for each anonymous case. Supervisor verifies all three receipts, observations and range hashes before opening any private evaluator data. Independently derive free/hit constraints, verdicts, result and rollback and score true occupancy and all three axis projections. The fixture truth and actual held-out images are never available to the worker. Identical inputs, including range sample availability, generate identical outputs.

This is a controlled occupancy experiment, not yet a general SDF, CSG or mesh transaction system. It does not guarantee topology beyond the specified component guard; no free-form additions, hidden geometry restoration, arbitrary cameras, noisy range, natural-photo inference, topology repair or AI agent was evaluated. Prior reports and all renderer/default carver/Kai exports are preserved. Public GitHub artifacts contain numeric scoring and receipts only; the full reviewer and figure that include withheld synthetic pixels remain in the private Library archive.

## Reproduce

Python, NumPy, SciPy and Pillow; Matplotlib only for the private figure. Use a fresh seed for blind agent tests; the published fixture definitions/seeds are no longer blind.

```sh
python kit/make_edit_fixtures.py out/cases --seed 9505
mv out/cases/evaluate out/private
pseal=$(python kit/check_clearance.py freeze out/cases/inspect out/prior)
hseal=$(python kit/check_hypotheses.py freeze out/cases/inspect out/prior "$pseal" out/hypotheses)
python kit/check_edits.py freeze out/cases/inspect out/prior "$pseal" out/hypotheses "$hseal" out/cases/measurements out/edits > out/edit-log.txt
eseal=$(tail -1 out/edit-log.txt)
mv out/private out/cases/evaluate
python kit/check_edits.py score out/cases out/prior "$pseal" out/hypotheses "$hseal" out/edits "$eseal" out/score.json
python kit/edit_public_review.py out/score.json out/summary.html
# Evaluator-only outputs, keep private:
python kit/edit_review.py out/cases out/edits out/score.json out/review.html
python kit/edit_figure.py out/cases out/edits out/score.json out/edits.png
python -m unittest discover -s tests -p 'test_edits.py' -v
```

14 new tests and all 114 loadable kit tests passed. The 11 historical fixture-score tests are blocked locally by unavailable scikit-image. The offline viewer passed a Node DOM harness (all case/trial controls, axes, source reveal/hide, rollback), not an actual browser layout check. Stage workers in a genuine OS sandbox for untrusted agent trials; neutral temporary folders isolate imports, not file permissions.

## Next: 09A.6 · Compare deterministic and agent-guided proposals

Pre-register independent held-out fixtures and decision metrics (correct change, harmed cells, correct abstention, evidence requests, worst region/view, timing and budget). Give both arms identical packets, tools, permissions, evidence availability and action budgets. Preserve the deterministic gate; forbid post-freeze access to truth, tuning on the final evaluation split or special-casing known fixtures. Include no-agent baseline, noisy/contradictory inputs, unseen ambiguous controls and tests where a semantic hypothesis could add value. A negative result is legitimate. Do not treat synthetic source range as a natural-image capability. Defer broader SDF/CSG, adaptive resolution, and negative-space reconstruction research to separately tested extensions.
