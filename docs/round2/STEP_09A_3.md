# Step 09A.3 · Measure the candidate, not the source's intent

A local clearance measurement answers a geometric question about the supplied candidate. It is not a repair decision. **The finger bridge closes the measured gap; removing the thumb leaves that gap unchanged. A thin web can also close an offset bore while no supplied image distinguishes it from a through-bore.**

[Reviewed offline section viewer](../../results/round2/09a3/review.html) · [Section figure](../../results/round2/09a3/sections.png) · [Measurements](../../results/round2/09a3/measurements.json) · [Freeze receipt](../../results/round2/09a3/freeze.json) · [Public reader](../../kit/fixture_clearance.py) · [Supervisor](../../kit/check_clearance.py) · [Tests](../../tests/test_clearance.py)

![Matched candidate cross-sections and confined width profiles](../../results/round2/09a3/sections.png)

Dark solid is candidate occupancy; red is occupied material on observed-empty rays, gold is possible missing material. Green dashed boxes constrain the designated corridor. Orange outlines show the first failing even square (or the corridor cap). These cuts are through the **candidate**, not the unseen source.

## Fresh seed 9303

The 12 existing 09A.1 cases plus three offset-bore cases give 15 anonymous packets. The offset fixture includes a 12-cell decoy bore; a gauge must remain centered in the *other* bore. Two clean offset controls include a smooth through-bore and a narrow throat; a single axial-cell web closes the third while leaving the decoy open.

| Candidate | Minimum width (cells) | Candidate fact | Supplied source evidence |
|---|---:|---|---|
| Intact hand | 4 | Center passage open | Compatible, unresolved |
| Finger bridge | 0 | Center passage blocked at Y = 46–49 | 16 occupied bridge rays; 64 extra cells localized by 09A.2 |
| Missing thumb | 4 | Same gap as intact | 114 missing rays; source depth unknown |
| Solid plate | 0 | No through-clearance at center | Compatible, unresolved |
| Blind recess plate | 0 | Floor closes passage by design in its clean control | Compatible, unresolved |
| Through plate | 10 | Centered square fits | Compatible, unresolved |
| Offset through-bore | 8 | Designated passage open | Compatible, unresolved |
| Offset one-cell web | 0 | Blocked at Z = 33; larger decoy bore remains open | Compatible, unresolved |
| Offset narrow throat | 4 | Narrowest at Z = 33–34 | Compatible, unresolved |

A width of zero means even a 2×2 square fails; this does **not** establish that no one-cell opening or differently shaped route exists. Widths are in cells; world units are cells/64. The cap is the smaller of 24 cells and the largest centered even square contained in the specified corridor. A capped result is a lower bound, not an unbounded maximum. On seed 901 the plate bore measured 12 cells, while seeds 9202 and 9303 measured 10.

The bridge's first failing 2×2 gauge contains 16 occupied cells across the four bottleneck slices; all 16 link to 09A.2 observed-excess rays. The full evidence tracer still localizes 64 extra bridge cells. The narrowest section and its blockers need not account for the complete defect. The web's first failing gauge also intersects solid cells, but the side observations certify none of them as excess. Do not equate a blockage with source error.

## Blind public measurement

The six-file input remains unchanged. No probe positions, case labels, source grid, deltas, held-out views or private metadata enter the public worker. It reports all three axial directions at all 64 cell-center sections and all 65×65 transverse **boundary** centers. A summed-area table tests even, centered squares of increasing side length, independent of source observations. Widths never translate or leave the grid. The private query selects a fixed center, half-open axial interval and transverse bounds; the minimum along that center determines the passage width. No search around the object is permitted. A separate per-section occupancy and evidence count records position, axis, area and units.

| Frozen output | Contents |
|---|---|
| clearance.json | Original packet and candidate SHA-256, calibration units, 192 section records and source status |
| atlas.npy | uint8 [axis, slice, u-boundary, v-boundary], 811,200 values per packet |
| evidence.json, states.npy | Unchanged 09A.2 evidence contract, including conflicts and unavailable rays |
| sections.png | Nine labeled fixed candidate cuts for review |

After verifying every digest and receipt the evaluator checks the atlas using a separate maximum-filter algorithm, then uses explicit direct square scans at the private probe locations, including source scans **only for evaluation**. It independently reprojects linked camera pixels. The measurement report records minimum, complete profile, bottleneck indices and world centers, corridor, cap, blocker counts and evidence associations. The reviewed viewer provides individual sections and links to the underlying ray records. Connected material and enclosed air are checked separately (6/26 connectivity); no new Euler or tunnel-count claim is made.

Per seed: all **12,168,000** atlas values, **2,880** section records and **321** private profile positions matched. All 15 profiles matched. Six controls, two visible hand changes and seven unresolved errors (six plates and one offset web) remained. Each of the three plate candidate triplets produced byte-identical predictions regardless of hidden source. Two fresh seed-9303 runs produced byte-identical score JSON and freeze receipts on this machine.

## Reproduce

Run from the kit root in Python with NumPy, Pillow and SciPy. Matplotlib is needed only for the comparison figure.

```sh
python kit/make_clearance_fixtures.py out/cases --seed 9303
# Reviewer: move evaluate outside the inspector workspace.
receipt=$(python kit/check_clearance.py freeze out/cases/inspect out/frozen)
# Reviewer: restore evaluate for scoring; do not release its contents to inspector.
python kit/check_clearance.py score out/cases out/frozen "$receipt" out/score.json
python kit/clearance_review.py out/cases out/frozen out/score.json out/review.html
python kit/clearance_figure.py out/cases out/frozen out/score.json out/sections.png
python -m unittest discover -s tests -p 'test_clearance.py' -v
```

For an isolated neutral packet, run `python kit/fixture_clearance.py packet output`. The worker copies only three public Python modules to a fresh directory. This is ordinary data separation, not an OS security sandbox. Run an untrusted agent in an isolated environment. The scored examples are published and unsuitable as a blind agent challenge. Replay seeds 901 and 9202 using separate paths; never treat their old fixture grids or scores as replaced.

Nine new tests and all 23 archived 09A.2 tests passed. The broader local run passed all 91 loadable tests; the historical `test_fixture_score.py` module could not load because scikit-image was unavailable and the package fetch timed out. The previous published 93-test baseline remains intact; do not describe this as a complete new full-suite pass. The offline review script passed a Node DOM/canvas interaction harness; local Chromium was unavailable, so no new real-browser layout pass is claimed.

## Next: 09A.4 competing explanations

For each concern, compare at least two hypotheses including *no change*. Distinguish a certified contradiction from a measurement and from a conjecture. Request the smallest discriminating source observation where possible; defer any choice when the current packet cannot distinguish the alternatives. Keep evidence and diagnostics frozen and postpone editable patches, journals and autonomous repair evaluation.
