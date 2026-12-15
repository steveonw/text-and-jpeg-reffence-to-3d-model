> Written for the round-1 feedback pack. In this repo, the angle diagram, overlays and 3D results are in `results/round1/` and the code is in `kit/`.

# What happened to your Kai pictures, and how the next set could be even better

Hi. You drew a turnaround of an original anime character, Kai, from a request pack. We turned those pictures into a
3D model on an ordinary computer with no graphics card and no big AI 3D model. Some of what worked depended on how
you drew the pictures, so here is what we did with them and what would help next time.

## What we did with your pictures

1. **Cut-outs.** A small background-removal model (rembg, u2netp) cut Kai out of each of the 8 turnaround images
   (P1-01 to P1-08, one every 45°). See `01_angles/angle_diagram.png` for which image is which angle.
2. **Silhouette carving.** We started from a solid block of small cubes and, for each picture, removed every cube
   that falls outside Kai's outline from that angle. What's left is the shape that fits all 8 outlines, like a
   sculptor cutting a block from 8 directions.
3. **Depth step.** A depth-guessing model (Depth Anything V2 Small) estimated, for each picture, which parts are
   nearer and which are further away. We trusted it only where the outlines already pinned the surface down, and
   used it to carve dents the outlines can't see, such as the gaps between the arms and the body.
4. **Colour.** We painted each point of the model from the picture that sees it most directly.
5. **Rendering.** We drew the model from your 8 angles to compare with your pictures (`03_3d_result/`), from
   angles you never drew (`new_angles_never_drawn.png`), and as a turntable.

All of it took about 20 seconds. The code is in `04_code/`.

## What you did that helped a lot

- **Identical scale and placement.** Kai is 1089–1090 px tall in every image, with his feet on the same line
  (y = 1184) and his legs centred within a few pixels. That's ideal, so please keep doing it.
- **A plain background and an A-pose.** The cut-outs came out clean, and the arms stood clear of the body.
- **The same character in every picture.** Outfit, colours, backpack, hair and proportions all stayed consistent.

Result: the model matches the outlines of your pictures about 91% on average (1.0 would be perfect). The front, side
and back views match 92–93%.

## What hurt (see `02_where_views_disagree/`)

In each overlay, **red** means something is drawn here that the other views don't back up. **Blue** means the other
views say part of Kai should be here, but this picture doesn't show it.

- **The diagonals at 135°, 225° and 315° match worst (0.81–0.86).** They look either turned a bit less than 45° or
  drawn flatter than the front and side views imply. Big blue areas appear along the back and legs.
- **The hands change between pictures.** Nearly all the red is at the hands. The hand pose and angle differ slightly
  in each view, so the carving cuts most of them away.
- **The leg stance changes in the diagonals.** How far apart the feet are, and how the legs overlap, isn't
  consistent with the front and side views.
- **The face has no shape.** Flat anime shading gives the depth model nothing to work with. A carved shape can't
  have a nose or eye sockets, so the face ends up as a smooth egg with the eyes painted on (`face_closeups.png`).
- **The four "high angle" images (P2-09 to P2-12) weren't from above.** They were near eye level, with Kai at a
  different size and in stronger perspective, so we didn't use them.

## How you could help next time

`NEXT_ROUND_REQUEST.md` lists the exact images. In short:

1. Redraw the 8-view turnaround with stricter rules: a true 45° turn each time, the same hands, the same stance,
   and no perspective.
2. Make head close-ups from 5 angles with a little soft shading, so the face gets real shape.
3. Make true views from above (camera 30° up) at the same scale, plus one from straight above.
4. Optionally, make "clay" versions: the same pose as a plain grey sculpture under soft light. Those give the
   depth step much more to work with.
