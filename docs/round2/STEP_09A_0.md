# Step 09A.0 · Keep depth and surface evidence together

**The depth fit is now independent of point order.** On the standard padded voxel recipe, the body grid and the two resulting meshes stayed byte-identical. The signed recipe with 1.5 pixels of padding changed 435 body cells. Accuracy improved in some trials and declined in others. Keep the published Kai models.

[Depth selection](../../kit/r2_depth.py) · [Synthetic checks](../../tests/test_depth_support.py) · [Report tests](../../tests/test_support_report.py) · [Measured results](../../results/round2/09a0/measurements.json) · [Step 08G](STEP_08G.md)

![Added and removed body cells projected from the front and side](../../results/round2/09a0/changes.png)

## What went wrong

[Round 2](../../kit/r2_carve.py) fits a depth estimate to visible surface points supported by the outline of at least one other camera. A voxel can span several pixels. The former fit spread the largest signed depth and largest point ID independently. If point 12 has depth 0.8 and point 99 has depth 0.3, the front depth comes from point 12 while the support decision can come from point 99.

For each footprint, find the nearest supported depth and nearest unsupported depth. The larger signed value is closer. Both groups use the same square footprint and ignore off-image centers. The maximum of the two values is the original depth. Use an anchor only when the supported value wins strictly inside the existing three-pixel eroded mask. Exact float32 ties with conflicting support are omitted from the fit, including collisions at a single pixel. Equal-depth agreement is safe. Empty pixels stay at negative infinity. This decision uses no point IDs.

## Evidence before fitting

| Body method | Padding | Wrong depth owner | Contested ties | Changed trust decisions | Cells added | Cells removed |
|---|---:|---:|---:|---:|---:|---:|
| Voxel | 1.5 px | 246,829 | 0 | 0 | 0 | 0 |
| Signed | 1.5 px | 250,105 | 3,592 | 19,020 | 121 | 314 |
| Voxel | 0 px | 246,238 | 8,187 | 28,314 | 517 | 131 |
| Signed | 0 px | 248,153 | 7,913 | 27,824 | 507 | 121 |

The first three count columns refer to eligible pixels across eight cameras. The last two count changed grid cells after voting and component selection. A mismatched point can have the same support flag. In the padded voxel case every eligible pixel had support, explaining the unchanged grid.

In the padded signed case, 1,495,185 eligible pixels yielded 1,390,682 trusted anchors before and 1,383,852 after. The new rule removed 12,925 and admitted 6,095. The preliminary diagnostic counted 17,582 changes by choosing the largest ID among equal-depth winners. This release instead abstains on disagreement. The body changed from 1,141,126 to 1,140,933 occupied cells. The separate detailed head never uses the depth fit.

Every full-frame depth map matched the historical depth projection. For each of 32 camera and body combinations, reversing and then independently shuffling the input order preserved all depth, support and disputed-tie maps. These 64 checks run with `--audit-support`. The default path skips the old computation.

## Fixed evaluation

The paired and historical runs used the same 26 inputs, body and head grids, model weights, settings, cameras and renderer. No evaluation depth or intermediate angle was used to choose parameters. All 48 historical camera scores matched the [08G record](https://github.com/steveonw/cpu3d-phyon/blob/4ec1c29d2d19a36e3bd73c21dc43449a580d6a5b/tests/carving/results/paired-scores.json). Two independent builds produced identical corrected occupancy files and all six corrected mesh archives. The legacy control also reproduced the archived signed padded body OBJ, NPZ and packed grid byte for byte.

Each pair below reads **historical → corrected support**. The extra inward offset is the original 08G adjustment. Outline IoU and mean absolute axial depth error are percentages, with depth measured as a fraction of body height on foreground pixels shared by the reference and both candidates. Views have equal weight. Lost and recovered pixels are totals across all eight angles, counted only on the reference foreground.

| Trial | Outline IoU | Common depth error | Lost / recovered | Open edges |
|---|---:|---:|---:|---:|
| Voxel, 1.5 px | 94.8913 → 94.8913 | 0.59507 → 0.59507 | 0 / 0 | 378 → 378 |
| Voxel, 1.5 px + offset | 96.2406 → 96.2406 | 0.43915 → 0.43915 | 0 / 0 | 378 → 378 |
| Signed, 1.5 px | 94.3553 → 94.3562 | 0.67811 → 0.67780 | 18 / 10 | 378 → 379 |
| Signed, 1.5 px + offset | 96.4810 → 96.4806 | 0.41398 → 0.41437 | 61 / 22 | 378 → 379 |
| Voxel, 0 px | 94.5887 → 94.5965 | 0.48204 → 0.48159 | 47 / 278 | 383 → 383 |
| Signed, 0 px | 94.8539 → 94.8539 | 0.48788 → 0.48834 | 11 / 143 | 360 → 362 |

The two unaltered padded voxel models serve as controls. Of the four other trials, two improved both metrics and two worsened both at full precision. The nose measurements were unchanged. Signed trimmed meshes gained one or two boundary edges. These are experimental head/body joins. Neither published sealed export was replaced. This one-subject check establishes the point-order fix and leaves mesh quality, the glove and the seam open for later steps.

## Reproduce

The normal `r2_carve.py --depth …` path uses `--depth-support paired`. Use `--depth-support legacy` only for historical replay. The command `r2_trials.py paired` names the **paired clay input group** and retains the frozen 08G policy unless the new option is supplied. No-depth runs are unaffected.

Run from the kit root using fresh paths. The 49 small tests do not require a trained model. For a full comparison, use the [08G dependencies and pinned weights](STEP_08G.md#reproduce-on-linux), Python 3.12 and the [0.8.5 renderer checkout](https://github.com/steveonw/cpu3d-phyon/tree/4ec1c29d2d19a36e3bd73c21dc43449a580d6a5b). The recorded builds ran locally with telemetry disabled and network sockets denied to the model process. The kit disables ONNX Runtime telemetry before creating the session. OS isolation is separate.

```sh
python3 -m unittest discover -s tests -v
export CPU3D_PYTHON=/path/to/cpu3d-phyon
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
python3 kit/r2_trials.py paired out/legacy
python3 kit/r2_trials.py paired out/paired --depth-support paired
python3 kit/r2_support_report.py out/legacy out/paired out/support.json
# Only after freezing the policy, include the historical benchmark and regional audit.
python3 kit/r2_support_report.py out/legacy out/paired out/evaluation.json --evaluate
```

The [comparison tool](../../kit/r2_support_report.py) accepts the original 08G paired trial directory as its first input. It checks input hashes, versions, flags, grids, head meshes and counts. The optional evaluation adds per-view scores, common foreground error, lost and recovered coverage, edge checks and distances from the 18 reference point sets. These published angles remain historical regression data. Keep fresh verification examples separate for 09A.1.
