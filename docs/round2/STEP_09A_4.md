# Step 09A.4 · Compare explanations; ask for discriminating evidence

**The next useful source observation can reject a whole set of plausible geometries. It cannot certify the remaining shape, and sometimes no proposed geometry survives.** The inspector must be allowed to abstain, retain the candidate, or broaden its hypothesis set instead of forcing a correction.

[Public count-only review](../../results/round2/09a4/summary.html) · [Measurements](../../results/round2/09a4/measurements.json) · [Public hypotheses](../../kit/fixture_hypotheses.py) · [Supervisor](../../kit/check_hypotheses.py) · [Tests](../../tests/test_hypotheses.py)

The full reviewer-only instance contains candidate predictions and the actual withheld source image, **opened only after freezing**. It is retained in the private Library evidence archive and intentionally not published with the source-image pixels. The public count-only summary is generated from the scored report without reading any images or grids. In the hidden plate hole and thumb cases, the new observation eliminates every initially compatible alternative. In the offset-web case it leaves one mask-compatible geometry, not a certificate of full source geometry.

## Fresh seed 9404

| Check | Result |
|---|---:|
| Anonymous inputs | 15 |
| Distinct geometry variants across cases | 68 |
| No-change remains mask-compatible | 13/15 |
| Diagnostic source-view requests | 13 |
| Requests with pairwise mask discrimination | 13/13 |
| Actual withheld masks eliminate at least one proposed model | 13/13 |
| After the new mask: one compatible geometry | 5 |
| After the new mask: multiple compatible geometries | 6 |
| After the new mask: no proposed geometry matches | 2 |
| Complete exact source occupancy was present in initial variant set (evaluator only) | 11/15 |
| Edit authorizations | 0 |

The two no-change contradictions are the visible bridge and missing thumb. The bridge's hypothetical subtraction is supported only on observed-empty rays; it is not an applied edit. The intact hand has no demonstrated defect, so it receives no camera request. The missing thumb's two deliberately minimal one-hit depth alternatives fit the initial outlines but neither matches the newly revealed Y mask. They are not anatomical reconstructions.

For all nine plate cases and three offset cases, the selected direction is Z. A second side direction (Y) cannot distinguish the generated slab-depth alternatives by silhouette. For the thumb, both unused axes distinguish its two depth alternatives, but the Y projection has 22 pixels of pairwise mask disagreement versus 6 on X. It is selected by the frozen ranking, not by reading the private answer key. In this case Y is the sealed evaluator group; it is scored privately and never released to the blind worker.

| Example | Predicted mask-separated hypothesis pairs: selected vs other axis | Actual selected mask survivors |
|---|---:|---:|
| Solid candidate, hidden through-hole | Z: 3/6 vs Y: 0/6 | 0/4 |
| Offset bore with one-cell web | Z: 19/28 vs Y: 0/28 | 1/8 |
| Missing thumb | Y: 1/1 (22 pixels) vs X: 1/1 (6 pixels) | 0/2 |

The exploratory disk inferred from a solid slab is smaller than the hidden through-hole in seed 9404. The correct result is **outside proposed set**, not a forced choice. The offset web example illustrates the other possibility: a single initially missing through-bore alternative survives the additional mask. Even then, occupancy along shared rays remains unproved.

## Method and public boundary

- Every hypothesis set includes no change. Deduplicate geometry by SHA-256 and preserve aliases. A painted/material-only mark remains an explicitly untested appearance alternative; this six-file benchmark has binary masks and depth-derived simulated clay, not arbitrary albedo.
- Verify the original public packet and 09A.3 output digests. Recompute 09A.2 evidence from the packet before using it. No source data, defect labels, seed, held-out views, private probe positions or original case ID enter the staged worker.
- On observed-empty rays, generate a hypothetical subtraction of only the certified occupied excess. On missing foreground rays, generate two illustrative single-hit placements at different depths, not a recovered surface. Do not fill all possible positions.
- For a slab-like candidate, discover up to two enclosed apertures in its candidate end sections. If none is present, sample a declared central disk (not an observed feature). Compare filled, shallow, deep and through versions. Each changes only one footprint; the search is not exhaustive. Keep the candidate unchanged and record every hypothetical changed cell count and candidate-only gauge width.
- Compare each variant to valid, nonconflicting supplied mask rays, once per opposite-direction group. Conflicts trigger reconciliation, unavailable rays supply no negative evidence. Record relief differences separately and do not reject geometry solely because brightness differs.
- Rank unsupplied axis groups by number of mask-separated pairs, smaller largest unresolved class, total mask-differing pixels, then controlled-relief discrimination. Request **one** source image in the chosen axis (sign selected by predicted synthetic-relief discrimination); the opposite mask is redundant. No ranking uses the source truth or inferred depth from shade. If no mask-discriminating view exists, controlled relief is separately labeled; otherwise abstain.

The public report and disposable variant arrays are frozen. The supervisor checks *both* the original 09A.3 receipt and 09A.4 receipt before opening any private folder. It independently recomputes supplied-mask contradictions and new-axis ranking via XYZ occupancy projections, verifies held-out image files against truth, and scores survivors after the actual new mask. The new-camera simulated clay comparison is separate, not an independent physical lighting validation. One surviving model is still not certification.

## Reproduction

Use Python, NumPy, Pillow and SciPy. Matplotlib is needed only for the figure. The reviewed examples are published; never reuse them for a blind agent challenge.

```sh
python kit/make_clearance_fixtures.py out/cases --seed 9404
mv out/cases/evaluate out/private
pseal=$(python kit/check_clearance.py freeze out/cases/inspect out/previous)
hseal=$(python kit/check_hypotheses.py freeze out/cases/inspect out/previous "$pseal" out/hypotheses)
mv out/private out/cases/evaluate
python kit/check_hypotheses.py score out/cases out/previous "$pseal" out/hypotheses "$hseal" out/score.json
python kit/hypothesis_review.py out/cases out/hypotheses out/score.json out/review.html
python kit/hypothesis_figure.py out/cases out/hypotheses out/score.json out/alternatives.png
python kit/hypothesis_public_review.py out/score.json out/summary.html
python -m unittest discover -s tests -p 'test_hypotheses.py' -v
```

For a single neutral packet with its prior public outputs, use `python kit/fixture_hypotheses.py packet previous result`. No actual candidate is changed. Public outputs list assumptions, aliases, mask constraints, camera rankings, recommendation, unresolved status, and a separate array of hypothetical occupancies. Use genuine OS-level isolation for an untrusted agent; staging directories are not a system sandbox.

Seeds 901, 9303 and 9404 each produce 68 variants, 13 mask-discriminating requests, and 13/13 selected views reducing the mask-compatible set. Source occupancy is present in 11, 12 and 11 of the 15 variant sets respectively; the new mask eliminates all candidates in 2, 1 and 2 cases respectively. Three identical-input plate triplets keep byte-identical public predictions across hidden worlds. Two fresh runs reproduce both receipts, score JSON and offline review byte for byte.

Nine new tests passed; all 100 loadable tests passed. As in 09A.3, 11 historical fixture-score tests were blocked because the scikit-image dependency could not be fetched locally. Previous renderer CI completed all four configurations. The review passed a Node interaction harness; a real-browser test is still unavailable locally. The test domain is exact, axis-aligned orthographic synthetic image pairs, not real photos, oblique views, semantic model generation, or demonstrated autonomous reasoning. No edit, repair accuracy, NBV speedup or production-ready camera planner is claimed.

## Next: 09A.5 · Reversible candidate edits

Implement a journal with pinned base hash, typed additive/subtractive region operators, protected evidence-supported features, scoped change bounds, material/connectivity diagnostics and exact rollback. Demonstrate one accepted supported subtraction, an evidence-supported additive correction using sufficient source information (not a speculative thumb depth), one rejected harmful change, and unchanged originals. Reject stale base, unsupported geometry, cross-view damage and ambiguous proposals. Keep hypothesis search, evidence, and acceptance distinct. No autonomous agent until 09A.6.
