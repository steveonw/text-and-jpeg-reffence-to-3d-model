# Comparison with "Reference-to-3D Studio" (the other AI's skill)

The image AI that made the round-2 pictures also wrote a reconstruction skill, Reference-to-3D Studio. Its code is
**not** included in this repo, because it came with no licence. These notes describe what it does and how it
scored.

## What it does

- **Signed-distance carving.** For each picture it measures how far each point is from the outline, and keeps the
  smallest value across all pictures. The surface then lands exactly on the outline edges, with no voxel
  puffiness. Our yes/no voxels needed a hand-made bias correction to match that.
- **Several settings tried automatically.** It tries strict, expanded and one-miss settings and keeps the best
  outline score.
- **One sealed shell** (no holes, one piece), exported as GLB, OBJ, STL or Blender.
- **Optional true depth.** It removes empty space in front of each measured surface.
- **Correction mode** (`--prior`): it nudges an existing mesh to fit the pictures. This could help with rigging
  later.
- **Single-picture lathe mode**, for round objects.
- Its cut-out step refuses pictures whose border isn't mostly background, such as head close-ups cropped at the
  shoulders. We worked round this by passing it masks made with its own rule.

The code was checked before running: no network access. It compiles one small C++ triangle rasteriser and calls
FFmpeg, and Blender if available. It needs VTK.

## Scores on 8 held-out angles (22.5°, 67.5° … 337.5°)

Scored with its own judge script, on views none of the models were built from.

| Model | Built from | Outline match | Mean depth error (% height) |
|---|---|---|---|
| Their B | 8 pictures + true depth | 98.4% | 0.10% |
| Their C | 18 pictures + true depth | 98.5% | 0.12% |
| **Ours, final** | 18 pictures + camera file (no true depth) | **96.2%** | **0.44%** |
| Theirs | the same 18 pictures, no true depth (run by us) | 96.0% | 0.50% |
| Their A | 8 pictures | 91.7% (92.0% when rerun here) | 1.03% |
| Ours, calibrated | 8 pictures only | 90.0% | 1.24% |
| Ours, round-1 kit | 8 pictures | 88.3% | 1.42% |

Scores: `results/round2/scores/holdout_all_models.json` and `holdout_same_18_pictures.json`.

## Takeaways

- With the same 8 pictures, their signed-distance carving beats our voxel carving (92% against 90%).
- With the same 18 pictures, ours is slightly ahead. That comes from our depth step, bias fix and high-detail head:
  their 18-picture model still has an egg-shaped face at 360 samples per height.
- Their B and C models were built with the true depth maps (the answer key), so they aren't a like-for-like
  comparison for picture-only reconstruction.
- Plan: keep our head pass, depth step and scoring, and rebuild the carving on signed distances in our own code.
