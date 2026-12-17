# Text and JPEG reference to 3D model

Turn a set of reference pictures of a character (made by an image AI from a text prompt, or drawn) into a coloured
3D model on an ordinary CPU, with no GPU and no large 3D-generation model. The test subject is Kai, an original
anime-style character.

![Round 2 turntable](results/round2/turntable.gif)

## Render the saved models with Python

Python is the default renderer. Start in this folder with Python 3.10 or newer and a GCC-compatible C compiler. Pip installs [cpu3d-phyon](https://github.com/steveonw/cpu3d-phyon), NumPy and Pillow and builds the native renderer. OpenMP is optional. Rendering saved models requires no Node installation, separate engine checkout or depth network.

```sh
python -m pip install -r requirements-render.txt
python kit/render.py mug --buffers
```

Open `out/mug/gt/views/00.png`. The mug includes 12 views, depth files, a camera list and an OBJ file. To try the two published Kai reconstructions, run either command below.

```sh
python kit/kai_view.py replay --archive results/round1/kai_round1.obj.gz
python kit/r2_shots.py results/round2/kai_r2_final.obj.gz out/demo 1,10,18 --buffers
```

- Round 1 writes 82 views in `out/round1/render_replay` plus `out/round1/replay_compare.png` and `out/round1/replay_face.png`.
- Round 2 writes `out/demo/R2-01.png`, `R2-10.png` and `R2-18.png` with the model and job files. Add `--turn 72` for a full turntable.
- To replay existing files run `python kit/render.py round2 out/demo/job.json` or `python kit/render.py round1 MODEL.json OUTDIR` in the original working directory. Relative paths in a job resolve from there.

New reconstructions pass the same rounded arrays to Python and the saved JSON. NPZ export swaps triangle corners 2 and 3 once. The archived colored OBJ files already use render order and retain their published precision.

**Optional buffers.** Add `--buffers` to a Python render to write a column-major view and projection matrix per shot in `matrices.json`, a white foreground mask in `NAME.mask.png` and raw little-endian float32 reciprocal view depth in `NAME.depth`. The mug always writes depth. Each buffer has image dimensions and rows run from the top down. Zero is background. For a foreground pixel, divide one by its value to recover positive camera-space depth. The separate 1280 × 1280 Round 2 reference PNGs encode signed depth along the orthographic camera axis. For nonzero samples use `(float(q) - 32768) / 54500`. Keep the original PNGs for scoring.

### Match the Round 2 cameras

Use Python 3.10 or newer. On Linux the command is usually `python3`. If GitHub archive downloads are blocked, install the matching [cpu3d-phyon](https://github.com/steveonw/cpu3d-phyon) checkout next to this folder with `python3 -m pip install ../cpu3d-phyon`. Use the revision in `requirements-render.txt` for reproducible results.

```sh
python3 kit/r2_shots.py results/round2/kai_r2_final.obj.gz out/ortho 1,10,14,18 --orthographic --unlit --depth-png --buffers
python3 kit/render.py round2 out/ortho/job.json --buffers
```

Open `out/ortho/R2-10.png` to inspect the head crop. The new job preserves each calibrated camera at 1280 × 1280, including its scale, orientation and crop offset. The older narrow-lens jobs still default to 640 × 640. Calibrated views use the Python renderer.

- `--unlit` skips added lighting. Colors painted onto the model keep any shading already in them. Omit this flag for a lit preview.
- `--depth-png` selects orthographic projection and writes `R2-10.depth.png` in the reference format. Zero means background. A value of 32768 lies on the view origin plane. Larger values are nearer the camera. The optional raw `.depth` file above uses different units.
- `--buffers` adds the masks, matrices and raw depth files. Repeat it on replay. Use a separate output directory to preserve the original reference files.

[Step 08E](https://github.com/steveonw/cpu3d-phyon/tree/main/tests/ortho) checked the projection and depth encoding against all 18 distinct camera records. Step 08F will compare triangle rendering with the existing point sampler on the same mesh and eight held-out angles. The scores below still use the original method.

### Compatibility and checks

**Optional Node comparison.** With Node 18+ installed, run `bash tools/setup.sh --node` once to fetch the pinned JavaScript renderer. Add `--renderer node` to a render command and omit `--buffers`. Both paths use the same output names. The explicit `--renderer python` option still works. Developers can set `CPU3D` for the JavaScript checkout or `CPU3D_PYTHON` for a built renderer source tree. Without an override the kit looks for the installed Python package first, then a sibling `cpu3d-phyon` checkout.

**Checks.** The [290-view comparison](https://github.com/steveonw/cpu3d-phyon/tree/main/tests/kit) covered Round 1, both Round 2 meshes and the mug. At one and eight Python workers every color, inverse depth and coverage bit matched Node. See the [installation tests and timings](https://github.com/steveonw/cpu3d-phyon/tree/main/tests/install). Reconstruction quality is scored separately by `r2_eval.py`. Run the eleven offline checks with `python -m unittest discover -s tests -v` after installing NumPy, SciPy and Pillow.

## How it works

1. **Cut-outs.** Separate Kai from the background in each picture.
2. **Carving.** Start from a solid block of small cubes and, for every picture, remove what falls outside Kai's
   outline from that camera. What's left fits every outline at once (a "visual hull").
3. **Depth step.** Depth Anything V2 Small guesses near and far in each picture. Its guess is fitted to points the
   outlines already pin down, and used to carve hollows that no outline can see.
4. **Colour.** Paint each point from the picture that sees it most directly.
5. **Checks.** Render the model from the input angles and new ones. When true depth is available, score the model
   against it.

## Results so far

| Round | Input | Result |
|---|---|---|
| Mug test | cpu3d-rendered mug, 12 views | Carving works. The depth step struggles with the open top (see docs/PROGRESS.md) |
| 1 | 8 drawn turnaround pictures | Outlines match 91%. The face is smeared, because the drawn views disagree with each other |
| 2 | 26 pictures rendered from one 3D pose, plus camera file and true depth | Within **0.14%** of Kai's height (about 2.4 mm on a 1.7 m person) of the true surface. **97.7%** of the surface is within 1%. A real face |

On 8 held-out angles that no model was built from:
- With the same 18 pictures, our model scores 96.2% outline match and 0.44% depth error.
- The other AI's "Reference-to-3D Studio" tool scores 96.0% and 0.50%.
- See [docs/COMPARISON_reference_to_3d_studio.md](docs/COMPARISON_reference_to_3d_studio.md).

![Round 2 comparison](results/round2/body_compare.png)

## Layout

- `kit/`: all scripts. Paths are relative to the repo; outputs go to `out/`, which is ignored by git.
- `data/round1/`: round-1 pictures (P1 = 8 turnaround views plus a sheet, P2 = the "high angle" set that wasn't
  used).
- `data/round2/`: the 26 round-2 pictures, `cameras.json`, true depth maps, the image AI's handoff note, and
  `holdout/` with 8 extra test views.
- `results/`: comparison sheets, error maps, turntables, scores (JSON) and the final models (`.obj.gz`, vertex
  colours, units where Kai = 1 tall).
- `docs/`: progress log, the feedback and requests sent to the image AI, round-2 report, comparison notes.
- `tools/setup.sh`: downloads the depth model for carving. Use `--node` for the optional JavaScript checkout only.

## Setup for a new reconstruction

```bash
python -m pip install -r requirements.txt
bash tools/setup.sh        # Depth Anything V2 Small (ONNX, 99 MB)
```

## Reproduce round 2 (about 2 minutes on 2 cores)

```bash
# body: 8 level views + 4 high + 1 top, every view must agree, depth step guessed from the clay renders
python3 kit/r2_carve.py --carve 1-8,14-18 --miss 0 --box=-0.34,0.34,-0.01,1.01,-0.15,0.15 \
    --depth 1:19,2:20,3:21,4:22,5:23,6:24,7:25,8:26 --out body
# head: all 18 cameras at 1/1200 of Kai's height; out-of-frame cameras don't vote; no depth step (it flattened the nose)
python3 kit/r2_carve.py --carve 1-18 --miss 0 --colour 1-13 --cboost 9-13 \
    --box=-0.125,0.125,0.80,1.008,-0.125,0.125 --vs 0.000833 --keep all --out head
# join them and pull the surface in by the carving's known outward bias
python3 kit/r2_final.py out/round2/body.npz out/round2/head.npz out/round2/kai_r2_final
# score against the true depth, then render the input cameras and a turntable
python3 kit/r2_eval.py out/round2/kai_r2_final.npz
python3 kit/r2_shots.py out/round2/kai_r2_final.npz out/round2/render 1,2,3,4,5,6,7,8,9,10,11,12,13 --turn 72
```

## Reproduce round 1

```bash
python3 kit/kai_carve.py --sign 1 --tol 2 --depth 1 --out kai4    # 8 views from data/round1
python3 kit/kai_view.py kai4                                      # renders and comparison sheet in out/round1
python3 kit/overlays.py                                           # where each picture disagrees with the others
```

The round-1 kit also runs on the round-2 pictures:

```bash
python3 kit/kai_carve.py --indir data/round2/images --outdir out/round2_kit1 \
    --views R2-01,R2-02,R2-03,R2-04,R2-05,R2-06,R2-07,R2-08 --sign 1 --tol 2 --depth 1 --out base
```

## Next steps

See [docs/PROGRESS.md](docs/PROGRESS.md). The plan:
1. Merge in the distance-based carving idea from the other AI's tool, in our own code.
2. Make the kit a reusable skill.
3. "Sneak the robot inside": embed the cue-3d-video robot skeleton in the mesh, so Kai can be posed and animated.
