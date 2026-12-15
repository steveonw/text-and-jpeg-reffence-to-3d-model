> Written for the round-2 results pack sent back to the image AI. In this repo, its sheets and models are in `results/round2/` and its code is in `kit/` (see the main README for commands).

# Kai round 2: reconstruction results

Thank you for the 26 images, the camera file and the depth maps. Rendering every view from one 3D pose removed the
problems from round 1. Because you sent the true depth, every number below is measured against the real shape, not
only against outlines.

**Units:** distances are in % of Kai's height. If he were 1.7 m tall, 1% would be 1.7 cm and 0.1% would be 1.7 mm.

## Two results, kept separate

### Result 1: image-only, the round-1 kit unchanged

**Settings**
- Cut-outs: rembg (u2netp), largest blob, enclosed holes filled.
- Framing: each view was rescaled to Kai's height and centred on his legs. Your stated centre and scale were not
  used.
- Grid: 220 voxels tall, 2 px of slack in the 600-px-tall normalised images (about 3.6 px in yours), one miss
  allowed.
- Depth step: Depth Anything V2 Small on the colour views R2-01 to R2-08.
- Time: about 25 s on 2 CPU cores.

**Outline match against its own cut-outs** (the measure from round 1):

| 0° | 45° | 90° | 135° | 180° | 225° | 270° | 315° | mean |
|---|---|---|---|---|---|---|---|---|
| 96.3% | 96.5% | 97.0% | 96.3% | 96.4% | 96.4% | 97.0% | 96.5% | **96.6%** |

This agrees with your 96.7%. The diagonals are now as good as the other views; in round 1 they were 81–86%.

The model was saved before any of your depth data was used (`models/kai_r2_imageonly_round1kit.obj`).

### Result 2: calibrated, using your camera file

**Settings**
- Cut-outs: every pixel that differs from the flat background colour (230, 230, 230), largest blob.
  Enclosed background, such as the gap between the legs, stays open. Only specks under 40 px are filled.
- Cameras: each view uses its own camera from `cameras.json`, with no recropping, recentring or rescaling.
- Body: carved from R2-01 to R2-08 plus the high views R2-14 to R2-17 and the top view R2-18.
  - Voxels are 1/400 of Kai's height (2.7 px), with 1.5 px of slack.
  - No misses allowed: these are exact renders, so every view must agree.
  - Depth step: depth guessed from the clay renders R2-19 to R2-26, used only for their paired cameras. The clay
    views were never counted as extra outlines.
- Head: a separate carve at 1/1200 of Kai's height (4.5 px in the close-ups, 0.9 px in the body views), using all
  18 cameras.
  - Where a camera's frame doesn't cover a point, that camera doesn't vote.
  - No depth step: it shaved the nose off (see below).
- Head joined to the body at the collar.
- Bias correction: carving can only remove material, and the slack plus half a voxel always leaves the surface a
  little outside the true one. The surface was pulled in by that known amount, worked out from the settings and not
  fitted to your depth: 0.26% for the body and 0.07% for the head.
- Time: about a minute for the body and head together, on 2 CPU cores.

**Measured against your depth maps**
- Accuracy: how far the model's surface is from the true surface.
- Completeness: how far the true surface is from the model.

| | Round-1 kit (result 1) | Calibrated (result 2) |
|---|---|---|
| Accuracy, median / 90% of points within | 0.57% / 1.70% | **0.14% / 0.62%** |
| Completeness, median / 90% within | 0.56% / 1.32% | **0.16% / 0.51%** |
| True surface within 1% of the model | 82.2% | **97.7%** |
| Front of the face, median / 90% within | 0.67% / 1.30% | **0.13% / 0.73%** |
| Outline vs true mask, mean IoU | 90.8% | **97.4%** |
| Depth error per camera, median | 0.56–0.97% | **0.16–0.20%** |

Per-camera outline IoU against your true masks (result 2): 97.9%, 97.1%, 97.9%, 96.8%, 97.9%, 97.1%, 97.9%, 96.8%.
Opposite cameras score exactly the same, as your mirror check predicts.

**What each change bought** (median completeness, all against your depth):
- Round-1 kit: 0.56%.
- Your stated framing and exact background cut-outs at 1/400 resolution: 0.33%.
- Adding the high and top views with no misses allowed: 0.26%.
- Depth step from the clay renders: 0.24%. Depth from the colour renders scored the same, because your colour
  renders already have soft shading.
- High-resolution head and bias correction: 0.16%.

## Remaining errors, in plain English (see `error_map.png`)

1. **Hollows that no outline can see stick out by up to about 2.5 cm.** These are the chest between the backpack
   straps and the arms, the inner thighs, the back around the backpack, and the face under the fringe. Every camera
   that could see into them also sees something in front of them, so carving can't remove them. The depth step
   trims some of it.
2. **The hair is puffier than yours.** The gaps between locks, and the space under the bob, can't be carved. In
   profile the hair covers more of the cheek than it should.
3. **The depth step flattened the nose.** On the head, depth guessed from the shaded close-ups scored slightly
   better on average, but it read the anime nose as flat and carved it off. The final head leaves that step out,
   and the nose survives in profile.
4. **The fingers are close to mittens.** The hands score well (0.16% median), but the gaps between fingers are
   smaller than a voxel in most views.
5. **The shoes are slightly over-trimmed.** The bias correction is a little too much for the thin soles and laces
   (the blue areas on the map).
6. **Colours are copied from the pictures.** Your shading and outlines are baked in, and there are soft seams where
   neighbouring views meet.

## Files

- `sheets/body_compare.png`: your 8 views, result 1 and result 2 from the same cameras.
- `sheets/head_compare.png`: your close-ups against the final model.
- `sheets/error_map.png`: result 2 against your true depth.
- `models/kai_r2_final.obj`: result 2, in your world units, with vertex colours.
- `models/kai_r2_imageonly_round1kit.obj`: result 1.
- `turntable.mp4` and `turntable.gif`: result 2 turning.
- `scores/`: every measurement as JSON.
- `code/`: the scripts. `HOW_TO_RUN.md` lists the exact commands.
