# Progress log

## Step 09A.2 · 17 December 2026

[Ray tracing for inspection](round2/STEP_09A_2.md) linked the bridge to 64 candidate cells. For the thumb, 114 rays showed possible missing material without fixing a depth. Four controls matched and six plate errors remained unresolved. Three runs reproduced the fresh frozen predictions. [Viewer](../results/round2/09a2/inspect.html) · [Results](../results/round2/09a2/measurements.json). Next, measure cross-sections and local clearance.

## Step 09A.1 · 17 December 2026

[Six controlled models](round2/STEP_09A_1.md) produced 12 comparisons. All four clean controls matched. Both hand changes were visible. Six plate errors shared the same inputs as clean cases. One independent front relief image separated the plate designs. Three runs reproduced the same 218 files with scores. Both CPU3D backends agreed with the grid projections. [Results](../results/round2/09a1/measurements.json) · [Timings](../results/round2/09a1/benchmark.json). Next, trace evidence without editing.

## Step 09A.0 · 17 December 2026

The optional depth fit now uses only the closest samples. Mixed support at tied depths abstains. The standard padded voxel trial was byte-identical. Three other body grids changed by 435 to 648 cells each. Regional and held-out results were mixed. Keep the published models and replay the historical recipe when comparing to 08G. [Method, order checks and all six trials](round2/STEP_09A_0.md).

## The idea

Use pictures from an image AI (or drawings) of a character from several angles. Carve a 3D model from their
outlines ("silhouette carving"), add a depth guess for hollows the outlines miss, colour it from the pictures, and
render it with cpu3d. Everything runs on a CPU.

## Mug test (synthetic, `kit/gt.mjs`, `kit/prep_views.py`, `kit/carve.py`)

- cpu3d rendered a mug from 12 views (8 at 25° up, 4 at 60° up) with true depth, so every step could be checked.
- The outline carving worked. The open top was hard:
  - The inside of a cup is a hollow no outline can see.
  - The depth fit got contaminated, because the opening covers about 40% of the high views.
  - Even with the true depth, a wedge under the base stayed uncarved, because no camera looked from below.
- Lesson: carving is only as good as the angles. Depth guesses need a careful fit to trusted points.

## Round 1: drawn turnaround (`data/round1`, `results/round1`)

- Asked an image AI, with a request pack (`docs/round1/PROMPTS.md`, `MASTER_PROMPT.txt`), for 8 views of Kai every
  45°, plus a sheet and some "high angle" views.
- The kit:
  - rembg cut-outs
  - each view scaled to the same height and centred on the legs
  - voxel carving with a little slack, one disagreeing view allowed
  - a depth step
  - colour from the most head-on view, choosing views with smoothed normals
- Result: outlines match 91% on average. The diagonals at 135°, 225° and 315° were drawn flatter than a true 45°
  turn (81–86%). Hands changed between pictures, and the face came out smooth, like an egg.
- Feedback sent back to the image AI: `docs/round1/README_FOR_IMAGE_AI.md` and `NEXT_ROUND_REQUEST.md`, with angle
  diagrams and per-view disagreement overlays (`results/round1/overlays`).

## Round 2: rendered from one 3D pose (`data/round2`, `results/round2`, `docs/round2/RESULTS_R2.md`)

- The image AI built a 3D model of Kai and rendered 26 pictures:
  - the 8 turnaround views
  - 5 head close-ups
  - 4 views 30° up and 1 from straight above
  - 8 clay renders
- It also sent its camera file and true depth maps, so the model could be scored against the real shape.
- The round-1 kit unchanged: 96.6% outline match. Against the true surface, 0.57% of Kai's height off.
- The new calibrated kit (`kit/r2_carve.py`):
  - uses every camera exactly as stated
  - cut-outs from the flat background colour, keeping the gap between the legs
  - adds the high and top views, and requires every view to agree
  - depth step from the clay renders
  - a separate high-detail head from the close-ups (cameras that don't cover a point don't vote)
  - pulls the surface in by the known bias of carving (slack plus half a voxel)
- Result: 0.14% median error, 97.7% of the true surface within 1%, a recognisable face.
- What each change bought (median distance of the true surface from the model):

  | Step | Error |
  |---|---|
  | Round-1 kit | 0.56% |
  | Calibrated cut-outs and finer voxels | 0.33% |
  | Adding the high and top views | 0.26% |
  | Depth step | 0.24% |
  | High-detail head and bias fix | 0.16% |

- Depth guessed from the clay renders was no better than depth from the colour renders, which already had soft
  shading.
- On the head, the depth step scored slightly better on average but shaved the anime nose off, so the final head
  leaves it out.
- What's still wrong (`results/round2/error_map.png`):
  - hollows no outline can see stick out by up to about 2.5 cm: beside the backpack straps, the inner thighs,
    under the fringe
  - the hair is puffy
  - the fingers are near-mittens
  - the shoes are slightly over-trimmed
  - the colours have the picture shading baked in

## Comparison with the other AI's tool

See `COMPARISON_reference_to_3d_studio.md`.

## Step 08G · 17 December 2026

[Signed outline distances, matched trials and sealed exports](round2/STEP_08G.md) are available. The correction still helped the padded signed surface. Results depended on the view set, so the original voxel method remains the default. Ground-truth depths and the eight published test views stay outside fitting and tuning.

## Next

- Compare render cost for the original and compact Kai. Validate any new correction on separate views.
- Retain the close-up head pass. Check the glove, nose and collar before adopting another mesh.
- Package the workflow and test weighted bones on the 50k model. Attach the hair to the head and the backpack to the upper back. The current GLB is static.
