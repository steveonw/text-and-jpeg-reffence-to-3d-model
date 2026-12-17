# Text and JPEG reference to 3D model

Turn a set of reference pictures of a character (made by an image AI from a text prompt, or drawn) into a coloured
3D model on an ordinary CPU, with no GPU and no large 3D-generation model. The test subject is Kai, an original
anime-style character.

![Round 2 turntable](results/round2/turntable.gif)

## Render the saved models with Python

Node remains the default. A second renderer uses Python and the native CPU preview from [cpu3d-phyon](https://github.com/steveonw/cpu3d-phyon). It can replay the published meshes without Node, the carving pipeline or the depth network. Start in this repository with a C compiler and Python 3.12.

```sh
git clone https://github.com/steveonw/cpu3d-phyon.git ../cpu3d-phyon
python -m pip install -r ../cpu3d-phyon/requirements.txt
python ../cpu3d-phyon/build_native.py
python kit/kai_view.py replay --archive results/round1/kai_round1.obj.gz --renderer python
python kit/r2_shots.py results/round2/kai_r2_final.obj.gz out/demo 1,10,18 --renderer python --buffers
python kit/render.py mug --renderer python
```

The scripts look for a sibling checkout named `cpu3d-phyon`. Set `CPU3D_PYTHON` to its root if it lives elsewhere. The existing `CPU3D` variable still selects the JavaScript checkout. Omit `--renderer python` and `--buffers` for the original Node path.

| Input | Output |
|---|---|
| Round 1 | Eight level views, two additional angles and 72 turntable frames in `out/round1/render_replay`. See `out/round1/replay_compare.png` and `replay_face.png`. |
| Round 2 | `out/demo/R2-01.png`, `R2-10.png` and `R2-18.png` plus the model and job files. Add `--turn 72` for a full turntable. |
| Mug | `out/mug/gt` contains the same 12 view names, depth files, camera list and OBJ layout as `kit/gt.mjs`. Both paths write here. |

For a new reconstruction, append `--renderer python` to the existing `kai_view.py` or `r2_shots.py` command. A kit NPZ exports triangles with corners 2 and 3 swapped once. The saved colored OBJ archives already have that winding. Archive replay uses their published precision. It does not recreate the original unrounded NPZ.

To reuse an existing JSON job, run `python kit/render.py round2 out/demo/job.json --renderer python` from the directory where it was made. Relative model and output paths use the working directory. For a Round 1 model, use `python kit/render.py round1 MODEL.json OUTDIR --renderer python`.

**Optional buffers.** Add `--buffers` to a Python render to write a column-major view and projection matrix per shot in `matrices.json`, a white foreground mask in `NAME.mask.png` and raw little-endian float32 reciprocal view depth in `NAME.depth`. The mug always writes depth. Each buffer has image dimensions and rows run from the top down. Zero is background. For a foreground pixel, divide one by its value to recover positive camera-space depth. The separate 1280 × 1280 Round 2 reference PNGs encode signed depth along the orthographic camera axis. For nonzero samples use `(float(q) - 32768) / 54500`. Keep the original PNGs for scoring.

**Checks.** [The 290-view comparison](https://github.com/steveonw/cpu3d-phyon/tree/main/tests/kit) covered Round 1, both Round 2 models and the mug. At one and eight Python workers, Node and Python agreed on every RGBA value, inverse depth and coverage bit. This compares the renderers on shared inputs. Reconstruction quality is measured separately by `r2_eval.py`. For the seven offline checks install NumPy, Pillow and SciPy and run `python -m unittest discover -s tests -v`.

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
- `tools/setup.sh`: downloads the depth model and cpu3d.

## Setup

```bash
pip install -r requirements.txt
bash tools/setup.sh        # Depth Anything V2 Small (ONNX, 99 MB) and cpu3d at 122de8a; Node 18+ for the default renderer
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
