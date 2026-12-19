# NS.1 — Negative-space safety and provenance

18 December 2026. Independent of the existing 10A.1 joint-deformation queue.
This is a reconstruction-tool gate, not a new renderer release or an automatic
repair. The renderer pin and archived assets stay unchanged.

## Policy

`kit/r2_carve.py` has three explicit cutout policies.

| Policy | Binary candidate | Observed pixel evidence |
|---|---|---|
| `legacy` (default) | Original threshold, opening, largest component and small-hole rule | None from RGB |
| `flat-render` (opt-in) | Also fill an enclosed region if fewer than 90% of its pixels are within RGB L1 distance 2 of the declared flat background | None from RGB |
| `explicit-mask` (opt-in) | Use a supplied binary mask unchanged, including disconnected foreground | Explicit background/foreground labels, conditional on the supplied mask's validity |

`flat-render` is a *hypothesis* for calibrated, lossless, constant-background
images, not a detector for real gaps. A background-colored painted region and
a real opening may have identical pixels; a noisy or slightly different
background may be incorrectly filled. Use independently justified masks if
available; never feed hidden scoring truth to an experimental agent.

For the RGB policies even exact-background enclosed pixels are not promoted
to observed empty. An explicit mask must be a monochrome 0/255 PNG named
`R2-NN.mask.png` in a separately specified folder. Missing masks or invalid
values fail rather than silently falling back. Color and depth-source images
are also subject to the selected policy.

```sh
python kit/r2_carve.py --outdir out/ns1 --out legacy
python kit/r2_carve.py --outdir out/ns1 --out flat --cutout-policy flat-render
python kit/r2_carve.py --outdir out/ns1 --out masked --cutout-policy explicit-mask --cutout-mask-dir my-verified-masks
```

Use distinct output names. Non-default policies automatically create
`<out>_cutout/`; add `--cutout-audit` to legacy to get the same audit. Each
per-view NPZ contains boolean candidate and legacy masks, added/removed pixels,
all enclosed regions, and integer pixel labels (0 unknown, 1 explicit background,
2 explicit foreground). The manifest records the policy, RGB-array hash, explicit
mask file hash, region statistics, counts, and whether the original legacy
segmentation succeeded. If legacy failed in explicit-mask mode, its empty
comparison array is a placeholder, not a recovered legacy result. An existing
nonempty audit directory is rejected. Original assets are read only.

## Ray and volume evidence

The new `negative_space.py` module accepts declared pixel labels with an
availability mask and a caller-provided projection validity mask.
Out-of-frame, clipped, nonfinite, and unavailable coordinates cast no vote.
A background ray can exclude material along that line; a foreground ray
does not establish a cell's depth. The visual hull is a permissive candidate
domain, not verified solidity. Do not pass silhouette RGB proposals as observed
labels. If two upstream observations disagree for the same ray, mark that ray
unknown before fusion; observations of different rays through a cell can be
compatible even if one shows foreground and the other background.

| Volume state | Meaning |
|---|---|
| Unknown | No sufficient evidence for the claimed state |
| Observed empty | At least one explicitly labeled background ray through the cell |
| Inferred empty | Caller-declared removal hypothesis with an available observation |
| Candidate surface | Model-predicted visible surface with foreground support; not measured solid |

A candidate occupying an observed-empty cell is separately flagged. No
candidate array is modified by the state-map operation. This contract replaces
the unsafe pattern of interpreting the complement of any proposed hull as
measured emptiness. Full metric depth corroboration is a future, distinct input.

## Synthetic validation

Five paired tests use 1,009 enclosed pixels. Identical colors are deliberately
assigned different geometric meanings. The explicit-mask column is a control
with known synthetic masks, **not** an ability to infer those masks.

| Truth | Legacy open | Flat-render open | Explicit-mask open |
|---|---:|---:|---:|
| Exact-background gap | 1009 | 1009 | 1009 |
| Exact-gray surface paint | 1009 | 1009 | 0 |
| Near-gray shading | 1009 | 0 | 0 |
| Slightly shifted real gap | 1009 | 0 | 1009 |
| Noisy real gap | 1009 | 0 | 1009 |

RGB-originated observations are zero in every case. A 144-cell cropped-ray
fixture contains 16 foreground rays and no background rays. All 128 outside
cells remain unknown and zero are called empty. Sixteen candidate-visible
cells are labeled as predictions, not measured material. Tests also cover
nonfinite projection, explicit validity and availability, inconsistent
hypotheses, unchanged legacy mask arrays, and actual CLI mask/provenance writes.
Private reference replays and the separate supplied solver adapter are retained
in Library; no new private images, meshes or answer keys are published here.

### Reproduce

```sh
python -m pip install numpy scipy pillow scikit-image
python -m unittest discover -s tests -p 'test_negative_space*.py' -v
python kit/negative_space_trial.py --output /tmp/ns1-measurements.json
cmp /tmp/ns1-measurements.json results/round2/ns1/measurements.json
```

The recovered exact pinned public code tree and required published test fixtures passed all **458** discovered kit tests, including 26 new focused tests (Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-image 0.26.0, Pillow 13.0.0). The synthetic measurements replay byte for byte. This is a local suite check, not a fresh renderer 290-view CI run.

## Next: NS.2

Build and score competing local hypotheses (paint, shallow groove, blind cavity,
connected hole). Require actual 3D empty-path connectivity for a through-hole,
not a single empty slice. Refine circular and free-form rims equally before
comparing; vary light direction, albedo, background and holdout camera.
Freeze predictions before private scoring; protect known empty gaps and
unchanged material. Use the existing scale-brush tools for bounded reversible
edits only after evidence passes. An ambiguous case stays unresolved. Do not
change the default, promote a Kai repair or claim real-photo accuracy here.
