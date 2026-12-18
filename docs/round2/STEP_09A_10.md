# Step 09A.10 — adaptive comparative scale brush (pilot)

The artist's reverse paintbrush idea is a bounded 3D measuring tool: compare nearby cross-sections, infer local width, center, gap and independent thickness, and propose adding or removing only within the stroke. It is not a source-depth sensor.

## Matched experiment

48 synthetic occupancy models (12 families, two repetitions, each altered model paired with an intentional-geometry control); 40 distinct initial public groups. A supplied stroke specifies axis, bounded interval, transverse window, expected component count and allowed sign. The synthetic generator knows the approximate defect location; discovering it is not tested. Candidate-only proposals use up to three contiguous usable donor sections on each side. No extrapolation without brackets. Fixed uses one donor stamp; caliper scales a nearby mask to interpolated centers/widths/thickness; fitted estimates bounded quadratic profiles. No-change and evidence-only baselines use the same stroke. Mask-only and 16 shared calibrated signed first-hit samples per case are compared (768 sampled rays total). The latter requests are computed from public candidate, raw intents and mask residuals, not the answer key. Opposite directions need not be independent.

Freeze raw intents and requests before simulated source replies, then freeze replies and outcomes before separate scoring. Private archive retains the complete case generation, packets, source truth and receipts; public report contains only aggregate evidence. Exact simulated range is not depth extracted from RGB. No AI arm, one synthetic seed and related families.

## Findings

| Method | Raw cells corrected | Raw harm | Mask-only verified corrected | Sparse-16 verified corrected | Sparse-16 verified harm |
|---|---:|---:|---:|---:|---:|
| No change | 0 | 0 | 0 | 0 | 0 |
| Evidence only | — | — | 992 | 1,169 | 0 |
| Fixed stamp | 5,361 | 7,029 | 992 | 1,148 | 0 |
| Comparative caliper | 5,229 | 6,853 | 932 | 1,113 | 0 |
| Fitted profile | 5,087 | 7,595 | 902 | 1,079 | 0 |

All verified outcomes have zero previously correct cells harmed on this trial. Raw caliper reduced harm slightly relative to fixed, but reduced correct changes too. Raw profiles fail intentionally joined geometry; thinner changing sections sometimes benefit from adaptive scaling. Fitted complexity did not generalize. Evidence-only wins this matched test. The original verifier is unchanged: restrict brush proposals to measured-hit and certified-free support, then apply its original evidence, protection and boundedness checks. A separate non-commit preview checks known contradictions and regressions but may retain unsupported cells. It is **not a verified repair**. All three sparse-16 previews have 754 correct / 490 harmful changes, including 490 cells in two intentional enclosed cavities whose public evidence matches unwanted cavities. First-hit measurements cannot establish occupancy inside a sealed object. All missing-tip cases lack donor brackets and abstain. Contradictory evidence blocks editing. No-change remains permitted.

## Experimental tool

From the kit repository root:
```bash
python kit/brush_cli.py run PUBLIC_CASE NEW_REVIEW_DIR --method caliper --range-doc TRUSTED_RANGE_JSON --obj
python kit/brush_cli.py undo NEW_REVIEW_DIR verified restored.npy
python kit/brush_cli.py undo NEW_REVIEW_DIR inferred_preview restored-preview.npy
python -m unittest discover -s tests -p 'test_comparative_brush.py' -v
python -m unittest discover -s tests -p 'test_brush_cli.py' -v
```

PUBLIC_CASE contains a calibrated fixture packet and stroke.json (version, axis, across, start, stop, cross_lo, cross_hi, parts, operation). Range document optional, must be actual calibrated evidence, not candidate-rendered depth. Tool writes original, verified and inferred_preview NPY arrays, hashes and journal; optional separate OBJ surfaces, with edge-incidence counts. Fresh output directory only; no mutation of source or production defaults. Undo checks grid hashes and recovers original exactly. OBJ is a voxel inspection surface, not a rigged or production-ready mesh.

30 new tests passed; 206 loadable historical-plus-new tests passed. 11 historical fixture scorer tests were blocked locally by missing scikit-image. Replay matched the frozen score byte for byte.

## Proposed 09A.11
Use disagreement between conservative candidate variants to prioritize source measurements under matched quotas; compare evidence-only and fixed/adaptive/fitted choices, check held-out donor sections, and abstain if all obtainable first-hit views are identical. Keep an inferred variant merely as reversible review; never silently promote it. Test new families/seeds and intentional geometry, distinguish real source evidence from candidate clues; keep the unchanged verifier.
