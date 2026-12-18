# Step 09A.1 · When does a model need another view?

**The same candidate and the same two pictures can support three different answers.** A plate seen edge-on can be solid, have a blind recess or contain a through-hole. In this test a new picture of the source from the front distinguishes the three designs. Rotating the candidate cannot reveal what the source looked like.

[Build](../../kit/make_fixtures.py) · [Public comparison](../../kit/fixture_views.py) · [Evaluator](../../kit/check_fixtures.py) · [Case measurements](../../results/round2/09a1/measurements.json) · [Timings and hashes](../../results/round2/09a1/benchmark.json) · [Generator tests](../../tests/test_fixture_generator.py) · [Scoring tests](../../tests/test_fixture_score.py)

![Measured plate outlines, relief and center sections, followed by the intact hand, finger bridge and missing thumb](../../results/round2/09a1/fixtures.png)

Each row uses the same scale across its three examples. The section cuts the plates through the center. The colored hand overlay marks the difference from the intact source. This sheet and the results are for the evaluator.

## Twelve controlled comparisons

The default seed is 901. In the plate family, pair each of three designs as the source with each of the same three designs as the candidate. Each candidate occurs once as a clean control and twice as a mistake. In the hand family the source always has four separated fingers and a thumb. Test it intact, with a bridge across the center gap and with the thumb missing.

| Initial result | Cases | What can be concluded |
|---|---:|---|
| Clean and compatible | 4 | All foreground, relief and depth checks agreed on all six cameras. |
| Damaged but compatible | 6 | The side observations give no grounds for a plate repair. |
| Visible disagreement | 2 | Both hand changes affect a supplied outline. |

For **each fixed plate candidate**, the full six-file inspector input is byte-identical across its three possible sources. That includes the candidate itself. The independent front observation of the source changes the result.

| Front-view pair | Different outline pixels | Different clay pixels |
|---|---:|---:|
| Solid and blind recess | 0 | 92 |
| Solid and through-hole | 208 | 256 |
| Blind recess and through-hole | 208 | 256 |

The clay image contains simulated relief. The mask alone cannot separate a recess from a flat face. In this controlled family a single additional front image suffices. The top and bottom cameras see the same outer plate in all three worlds.

## Local measurements

| Model | Change in occupied cells | Front outline change | Clear width | Tunnels |
|---|---:|---:|---:|---:|
| Solid | 0 | 0 | 0 | 0 |
| Blind recess | −2,704 | 0 | 0 | 0 |
| Through-hole | −4,160 | 208 lost | 12 | 1 |
| Intact hand | 0 | 0 | 4 | 0 |
| Bridged fingers | +64 | 16 extra | 0 | 1 |
| Missing thumb | −762 | 114 lost | 4 | 0 |

The plate rows use the solid as a comparison scale. All three designs can be intentional. Hand differences use the intact hand. Every model has one connected solid and no enclosed air cavities. The bridge leaves **99.00%** front silhouette overlap (1,592 / 1,608) while closing the center gap. The missing thumb leaves the tunnel count and center clearance unchanged. Keep local and global checks together.

Clear width is the largest even square gauge that passes along the entire designated straight path, up to 24 cells. Measure the bore along Z at X = Y = 0 including both ends. Measure the finger corridor along Y from 6 to 21 at X = 1 and Z = 0, in cells relative to the center. The gauge cannot slide around the outside. This fixed test measures the prescribed passage only. Tunnels use six-connected material, 26-connected air and the Euler characteristic. A zero through-clearance is correct for an intentional recess.

## Separate inspection from scoring

Each volume uses a 64 × 64 × 64 Boolean XYZ array in the unit cube centered at zero. Cells are 1/64 unit wide. Pixel centers are half-integer, screen Y points down, and each orthographic image is 64 × 64. Each group keeps both opposite directions, binary masks and clay observations together. Clay is grayscale shading computed from local changes in visible depth. The public packet omits raw reference depths.

| Location | Plate | Hand | Access |
|---|---|---|---|
| `inspect/ID/` | ±X | ±Z | Candidate, two source masks, two source clay images and camera calibration |
| `evaluate/ID/independent/` | ±Z | ±X | Additional source evidence, withheld initially |
| `evaluate/ID/sealed/` | ±Y | ±Y | Evaluation only |

The supervisor keeps the index, source grids, signed candidate-minus-source deltas, parameters and evaluation cameras. The PCG64 seed selects bore radius, floor thickness, bridge height and opaque case IDs. Keep a record of the seed on the evaluation side. The public comparison accepts only the six expected files. It reports **compatible** or **disagreement**. Compatibility means the supplied pictures agree. It cannot certify unseen geometry.

For a blind exercise, generate a fresh seed, copy the contents of **one** inspect directory into a new neutral directory and give the inspector only that copy and [the public script](../../kit/fixture_views.py). Keep the original ID, suite, other candidates, generator, report and this guide outside its workspace. Published IDs and hashes can be looked up. Folder separation alone cannot isolate a process that can read the answer key. Record the first response before releasing any independent group. Reserve unseen models for future evaluation.

## Reproduce

Run from the kit root with fresh output paths. The fixture suite needs NumPy, Pillow, SciPy and scikit-image. It works offline without model weights, Kai pictures, Node or a compiler. Python 3.12 and exact package versions appear in the [run record](../../results/round2/09a1/benchmark.json).

```sh
python3 -m pip install numpy pillow scipy scikit-image
python3 kit/make_fixtures.py out/fixtures --seed 901
python3 -m unittest discover -s tests -p 'test_fixture*.py' -v
# Example for the supervisor. The public comparator runs on one packet alone.
python3 kit/fixture_views.py out/fixtures/inspect/908ad3cc5675bd59
python3 kit/check_fixtures.py out/fixtures out/score.json
```

To verify the rays with CPU3D, use [renderer 0.8.5](https://github.com/steveonw/cpu3d-phyon/tree/2b8929a6b453b7b05a7db035a14568631e12d81b) and its dependencies. The source override is optional if the package is installed. The first command also writes six labeled meshes for human review. Leave out `--native` when the compiled backend is unavailable. The figure uses optional Matplotlib.

```sh
export CPU3D_PYTHON=/path/to/cpu3d-phyon
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
python3 kit/fixture_raster.py out/fixtures out/raster.json --backend numpy --export out/objects
python3 kit/fixture_benchmark.py out/benchmark.json --native
python3 kit/fixture_figure.py out/fixtures out/fixtures.png
python3 -m unittest discover -s tests -v
```

[The triangle check](../../kit/fixture_raster.py) extracts outward-facing voxel boundaries without smoothing. Each mesh edge has two incident triangles. CPU3D rasterized all six solids from all six axes on both NumPy and native. Each backend matched all 147,456 coverage samples and 39,980 foreground depths per run within one millionth of a world unit. Tests also check winding, volume, axis orientation, opposite silhouettes, input isolation, changed labels and corrupt deltas.

[Three fresh builds](../../kit/fixture_benchmark.py) in one process produced identical hashes for the 217 fixture files plus the score report. Median times were 129 ms to generate, 424 ms to evaluate, 610 ms to check NumPy and 406 ms to check native. The latter two include mesh construction and edge counts. Times are local observations. PNG compression may differ across environments. Across the repository, 70 tests passed including 21 new fixture tests.

## Limits and next step

These are clean synthetic images with known cameras. The result measures observability and the test harness. No autonomous inspector was evaluated and no mesh was repaired. The [09A.0 results](STEP_09A_0.md), existing carver, published Kai exports and historical evaluation angles remain unchanged.

In **09A.2**, trace each disagreement to its camera and pixels, separate known empty space from uncertain occupancy, record conflicting views and preserve an explicit unknown result when the evidence runs out. Keep the scoring side independent.
