# Step 08G · Carving Kai

The optional `--method signed` in [r2_carve.py](../../kit/r2_carve.py) measures distances to each outline. Keep the original voxel default. Signed carving improved both aggregate measures in two of six matched comparisons. It took longer in each recorded carve. The strongest result still had an open seam.

[Download the comparison](../../results/round2/08g/study.html) and open it locally. Pick a group, a setting and a region. The last two tabs show errors for each of the eight withheld angles. [GLB](../../results/round2/08g/kai-compact.glb) · [OBJ.GZ](../../results/round2/08g/kai-compact.obj.gz) · [Export checksums](../../results/round2/08g/exports.json) · [Full results](https://github.com/steveonw/cpu3d-phyon/tree/main/tests/carving)

## Matched trials

Each cell reports outline intersection over union (%) and mean absolute axial depth error (% of character height). Higher overlap and lower error are better. The scorer averages the eight views equally. Depth uses each prediction's shared foreground with the reference. Compare missing and extra pixels separately.

| Inputs | Outline padding and correction | Voxel | Signed |
|---|---|---:|---:|
| 8 colors | None | 91.49 / 1.054 | 91.85 / 1.048 |
| 8 colors | 1.5 px | 90.03 / 1.242 | 89.63 / 1.294 |
| 8 colors | 1.5 px + correction | 93.43 / 0.890 | 93.25 / 0.893 |
| 18 colors + clay | None | 94.59 / 0.482 | 94.85 / 0.488 |
| 18 colors + clay | 1.5 px | 94.89 / 0.595 | 94.36 / 0.678 |
| 18 colors + clay | 1.5 px + correction | 96.24 / 0.439 | 96.48 / 0.414 |

The [recipes](../../kit/r2_trials.py) freeze both groups before scoring. The first uses cameras 1–8 with a 0.0025 grid and no depth input. The second carves the body with 1–8 and 14–18, estimating depth from clay pictures 19–26. The 0.000833 head grid uses 1–18 without depth to protect the nose. Both methods reuse the same cameras, masks, grid, zero missed votes, component policy and smoothing. The extra correction moves the vertices inward by the original per-part offset. Scores on the rebuilt voxel mesh can differ slightly from the archived OBJ. Both originals remain available.

[Signed carving](../../kit/r2_field.py) uses two distance transforms, a half-pixel edge convention and bilinear sampling. Add padding in image pixels and divide by camera scale before combining views. Use the smallest visible distance with zero misses. With k misses, use the (k+1)th smallest. Out-of-frame cameras abstain. Signed carving rejects locations with too few votes, while the legacy path can retain unseen voxels. The test boxes have covering views. A narrow band preserves fractional crossings through smoothing and marching cubes. This field approximates a visual hull and cannot recover hidden concavities.

## Reproduce on Linux

Use Python 3.12 and fresh output directories. The full experiment uses native geometry libraries. PyMeshLab needs the system OpenGL runtime. No Node installation is required. If GitHub archive access fails, install a sibling CPU3D checkout at the revision in `requirements-render.txt` and install the other pins in `requirements-trials.txt` without its include line.

```sh
python3 -m pip install -r requirements-trials.txt
python3 -m unittest discover -s tests -v
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
python3 kit/r2_trials.py eight out/eight
python3 kit/r2_trials.py score out/eight
python3 kit/r2_audit.py out/eight

# Only the paired run needs the pinned depth model.
bash tools/setup.sh
python3 kit/r2_trials.py paired out/paired
python3 kit/r2_trials.py score out/paired
python3 kit/r2_audit.py out/paired

# Join intact solids, verify both exports, then measure them separately.
python3 kit/r2_export.py out/paired
python3 kit/r2_audit.py out/paired --exports
for model in sealed compact
do
  python3 kit/r2_score.py "out/paired/score-$model" --model "out/paired/$model.npz" --method triangles --inputs paired-clay
done
python3 kit/r2_study.py out/eight out/paired out/study
```

Open `out/study/study.html`. Keep the six JSON files, crops, per-model score folders and build logs. The study checks model hashes and all maps before packaging. The cameras at 22.5° plus multiples of 45° and the measured depth PNGs are evaluation data only. Use separate validation data for future tuning.

## Mesh you can load

The 96.48% trial has 378 open edges. For a clean export we used the original, unpadded signed solids without vertex displacement. The [exporter](../../kit/r2_export.py) joins them over y = 0.842–0.852, keeps the main shell and simplifies it. The first reduction flagged three intersecting faces. The retry protects their neighborhoods and starts again from the master. Both outputs passed round trips, edge, winding, fan, duplicate, degeneracy and self-intersection checks.

| Model | Triangles | Components | Open edges | Overlap | Depth error |
|---|---:|---:|---:|---:|---:|
| Unpadded, trimmed | 638,012 | 5 | 360 | 94.854% | 0.488% |
| Sealed master | 438,352 | 1 | 0 | 94.852% | 0.489% |
| Compact | 50,000 | 1 | 0 | 94.846% | 0.488% |

The reduction itself cost only 0.006 percentage points of overlap. The larger gap to 96.48% comes from changing the starting geometry. Compare the master and compact using 50,000 area-weighted samples in each direction, seed 807. The 99th-percentile distance to the opposite triangle surface was about 0.012% of height both ways.

The OBJ stores sRGB vertex colors. The GLB stores linear vertex colors and normals. There are no UV maps or bones. The glove still has touching fingers, the neck is rough and the collar paint is soft. A closed mesh alone does not establish animation quality.
