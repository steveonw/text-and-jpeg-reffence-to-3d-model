# Kai · Round 2 reconstruction handoff

## Message to paste into the other AI

> I have 26 corrected Kai images, all rendered from one fixed 3D pose. Please use the eight color views R2-01 through R2-08 first. They are 1280 × 1280 orthographic images, rotating from 0° to 315° in 45° steps to Kai’s own left. At 90° you see his right side. Preserve the full frames, the center at x = 640, and the scale of 1,090 pixels per body height. Keep the opening between the legs. Compare opposite masks after a horizontal flip, then inspect the hands, the gap between the shoes, the backpack and the face.
>
> Please run an image-only reconstruction first. Report the segmentation method, voxel resolution, tolerance, allowed misses, and per-view silhouette IoU, especially at 135°, 225° and 315°. Save the result before using any supplied depth. Then use the camera settings and 16-bit depth maps in the tools ZIP as a separate reference check. A zero depth code means background. Decode each nonzero q as (float(q) − 32768) / 54500, positive toward the camera relative to that view’s origin.
>
> The five head crops need their own calibration. Views 14–17 look down 30° and 18 looks straight down. Keep the true projected heights. Views 19–26 are clay renders paired with 01–08, so do not count them as extra cameras. Please show the two results separately, label what was measured, and explain remaining errors in plain English.

## What changed and why

Imagine taking eight photos of one statue as it turns. A fingertip stays attached to the same hand even when the camera can barely see it. Eight independent drawings can all look convincing while putting that fingertip in slightly different places. A carving algorithm can cut it away because several pictures vote that the fingertip is outside the body.

I used the first Kai sheet, front, side and back views, plus the supplied disagreement overlays, as visual references. I generated a wider pose guide and a detailed face guide. Then I built a fresh 3D model with a fixed 40° arm angle, open gloved hands, a fixed stance, modeled facial features and the backpack attached. The rendered pose governs all 26 images. Each eye and the mouth use artwork from the face guide. The nose, eye sockets, cheeks, chin and hair locks have actual depth.

The new character is a 3D interpretation of the first drawings. The bangs, jaw, folds and shoe shapes differ slightly. The supplied reconstructed OBJ was a diagnostic reference. I built the new geometry separately and left the original files intact.

### Three checks worth keeping

1. **Test opposing views.** Imagine looking through a paper cutout from behind. At 0° and 180° the outside shape should be the same once one is flipped horizontally. Pair 01 with 05, 02 with 06, 03 with 07, and 04 with 08. Flip the masks only. The colors on the front and back should differ. All four pairs of rendered geometry masks agreed pixel for pixel.
2. **Protect real openings.** The supplied carving and overlay scripts call `binary_fill_holes`. If the sneakers touch in a diagonal picture, the gap between the legs becomes an enclosed island. Filling it adds a solid bridge between the legs. I adjusted the shared stance and shoes until the minimum measured gap across rows 1140–1179 was 14 pixels in every diagonal. For the reference pass, `q > 0` already gives a mask. For the image-only pass, preserve enclosed regions that consist mostly of the true background color.
3. **Keep camera scale fixed.** An orthographic camera keeps distant and near objects at the same scale. When the camera looks down 30°, a vertical line projects to about 87% of its former length. Stretching that view back to full height would distort the body. The high views therefore occupy fewer rows. The top view shows the crown, shoulders, backpack, hands and parts of the shoes. The rest lies behind those surfaces.

## What I measured

Both rounds went through the same image-only check. I isolated Kai against the flat gray background, kept the largest connected component, and filled enclosed regions only when fewer than half their pixels were the exact background color. I carved a grid 220 voxels tall, with 2 pixels of outline tolerance at 1280 × 1280 and one allowed miss. I projected the surviving shape back to each camera and compared its outline with the corresponding mask.

**IoU** is the shared area divided by all the area covered by either outline. A score of 100% means perfect silhouette overlap. It tells us how well those same views fit the carved shape. A high score can still hide a flat nose or an incorrect shape at an unseen angle.

| Camera | First set | Round 2 |
|---|---:|---:|
| 0° | 93.8% | 96.6% |
| 45° | 93.6% | 96.6% |
| 90° | 94.0% | 96.9% |
| **135°** | **82.6%** | **96.6%** |
| 180° | 94.5% | 96.6% |
| **225°** | **90.5%** | **96.6%** |
| 270° | 93.6% | 96.9% |
| **315°** | **85.1%** | **96.6%** |
| **Mean** | **91.0%** | **96.7%** |

The average gain was 5.7 percentage points. The largest change was 14.0 points at 135°. The separate check using the supplied depth masks averaged 96.73%. These tests use my own fixed-camera silhouette check. I did not rerun the original rembg and Depth Anything pipeline. The original pack’s values use a different procedure.

## Per-image notes

All files are 1280 × 1280 RGB PNGs on #E6E6E6. Each level color and clay figure runs from row 95 through 1184 inclusive. The head camera uses a 4.92× enlargement, with the iris centers placed at y = 560. Small differences in visible eye contours are due to the viewing angle and the fringe.

| File | Camera | Check |
|---|---|---|
| R2-01.png | Front | Arms are 40° from vertical. The edge-on fingers overlap in the front projection. |
| R2-02.png | 45° | Both shoes are separate. The far hand looks narrower from this direction. |
| R2-03.png | 90° | Kai’s right side. The far arm and leg are hidden behind the near ones. |
| R2-04.png | 135° | The right sleeve stays plain and the backpack turns with the body. The shoe gap stays open. |
| R2-05.png | Back | The pack is centered. The sleeve pocket is on Kai’s left. |
| R2-06.png | 225° | The pocketed sleeve is nearest the camera. The shoes stay separate. |
| R2-07.png | 270° | Kai’s left side. The far limbs overlap the near ones. |
| R2-08.png | 315° | The stance is unchanged. The fringe partly hides the far eye. |
| R2-09.png | Head, front | Soft cheek, nose and chin shading. The fringe differs slightly from the original drawing. |
| R2-10.png | Head, 45° | The far eye is partly hidden by the nose and fringe. |
| R2-11.png | Head, 90° | One eye is visible in profile. The nose and chin have modeled depth. |
| R2-12.png | Head, 270° | The opposite profile uses the same eye line and scale. |
| R2-13.png | Head, 315° | The far eye is partly hidden, with the same head position. |
| R2-14.png | High front | The figure projects shorter at 30°. The head remains level. |
| R2-15.png | High right | The near and far shoes project to different rows at 30°. |
| R2-16.png | High back | The crown, shoulders and top of the pack are visible. |
| R2-17.png | High left | The sleeve pocket stays on the near arm. The far shoe projects higher. |
| R2-18.png | Directly above | The head is centered. The shoulders and forefeet are visible, with the torso partly occluded. |
| R2-19.png | Clay, front | Geometry matches 01. Eyes have sculpted relief without painted irises. |
| R2-20.png | Clay, 45° | Geometry matches 02, including the hands and shoe separation. |
| R2-21.png | Clay, 90° | Geometry matches 03. The far limbs overlap. |
| R2-22.png | Clay, 135° | Geometry matches 04. The diagonal gap stays open. |
| R2-23.png | Clay, back | Geometry matches 05, including the backpack. |
| R2-24.png | Clay, 225° | Geometry matches 06, including the left sleeve pocket. |
| R2-25.png | Clay, 270° | Geometry matches 07. The far limbs overlap. |
| R2-26.png | Clay, 315° | Geometry matches 08, including the hand position. |

Each clay map matched its color partner’s 16-bit depth map exactly. The turntable shows the source geometry used for the pictures. The video demonstrates how the pose turns. A reconstruction from the pictures is a separate experiment.
