# Step 09A.2 · Follow the evidence back to the image

**The bridge can be located in 3D. The missing thumb cannot be placed from its outline alone.** In the controlled hand example, two opposing pictures identify precisely 64 candidate cells crossing known empty space. The views of the missing thumb constrain 114 lines of sight but leave thousands of possible positions along them.

[Offline viewer](../../results/round2/09a2/inspect.html) · [Public tracer](../../kit/fixture_evidence.py) · [Supervisor](../../kit/check_evidence.py) · [Fresh results](../../results/round2/09a2/measurements.json) · [Original seed](../../results/round2/09a2/replay-901.json) · [Public tests](../../tests/test_evidence.py) · [Supervisor tests](../../tests/test_evidence_score.py)

Download the viewer and open the HTML locally. Choose an example, click a pixel or use the arrow keys, then switch cameras. Each square in the strip is one cell along the selected ray. The three examples contain only information derived from public packets. They have already been inspected and are for review.

![Two calibrated views trace extra material across a gap to 16 distinct rays](../../results/round2/09a2/overlay.png)

## What the tracer can conclude

The [09A.1 synthetic packets](STEP_09A_1.md) supply a fixed candidate and two opposing orthographic images of a source. Each known background pixel certifies an empty line through the unit cube under the exact masks and calibration of this benchmark. A foreground pixel says only that something lies on the line. The tracer combines mirrored pixels once and keeps both camera records. The two brightness comparisons are separate.

| Observation | Ray constraint | Meaning in the cell map |
|---|---|---|
| Background, empty candidate | observed_empty | Code 1 along the line |
| Background, candidate hit | excess | Code 2 on candidate material, 1 elsewhere |
| Foreground, candidate hit | foreground_unknown | Code 0 throughout. Source depths remain unknown. |
| Foreground, empty candidate | possible_missing | Code 3 throughout. At least one hit is needed, with no preferred depth. |
| Opposite masks disagree | conflict | Code 4 throughout. Withhold conclusions on that ray. |
| Both masks unavailable | unobserved | Code 5 throughout. No occupancy claim. |

Only the 09A.2 reader allows mask value 128 with companion clay value zero to represent unavailable evidence. Black still means observed background. One valid side can supply evidence, and the report counts singly observed rays separately. The six files and exact calibration remain required. A missing file or malformed companion fails validation. The original 09A.1 comparator retains binary masks.

Clay relief is brightness on shared foreground. It can flag a disagreement and never changes occupancy. The global status gives conflicts priority, followed by outline differences, relief differences, incomplete observations and compatible but unresolved input. The local maps retain simultaneous findings.

## Frozen predictions and independent scoring

Seed 9202 varies the plate bore, floor and bridge position from the published seed 901. Both gave the following results. Each suite covers 49,152 distinct rays and 3,145,728 candidate cells. Four controls showed no visible disagreements. Six plate errors remained unresolved. The two hand changes were visible.

| Case | Inspection result | Scoring after predictions were frozen |
|---|---|---|
| [Bridged fingers](../../results/round2/09a2/evidence.json) | 16 excess rays, 64 occupied cells and 8 additional rays with relief differences | All 64 extra cells were localized with zero false positives. |
| [Missing thumb](../../results/round2/09a2/missing.json) | 114 empty candidate rays need a hit. They span 7,296 possible cells. Another 20 rays show relief differences. | Of 762 missing cells, 746 lie on the flagged rays. The other 16 lie on rays that still have candidate material. |
| Three plate candidates | For each fixed candidate, three sources give the same public files and byte-identical predictions. | Each triplet contains one control and two errors. No member can be picked out from these observations. |

The 7,296 positions are a search region. Filling it would invent material. The evaluator can count the 746 true losses there only because it opens the reference grid after inspection. The tracer has no such information. No geometry was changed. The six hidden plate failures are a reason to preserve uncertainty. A compatible result does not certify an object.

![The missing thumb leaves 114 foreground rays without a hit in the candidate](../../results/round2/09a2/missing.png)

**Example ray.** In the fresh bridge run, candidate cell (32, 43, 31) maps to pixel (32, 20) in z+ and (31, 20) in z−. Both masks report background. At X = 32 and Y = 43, the candidate occupies Z indices 30 through 33. The JSON stores this span as `[30, 34]`, with an exclusive end. The remaining 60 cells on this ray are unoccupied in the candidate.

## Reproduce

Run from the kit root with Python 3.12, NumPy and Pillow. The inspector needs no trained model, CPU3D installation or network connection. The full kit tests also use SciPy and scikit-image. Use fresh output paths. The commands below replay the public example.

```sh
python3 kit/make_fixtures.py out/cases --seed 9202
receipt=$(python3 kit/check_evidence.py freeze out/cases/inspect out/frozen)
python3 kit/check_evidence.py score out/cases out/frozen "$receipt" out/score.json
python3 -m unittest discover -s tests -p 'test_evidence*.py' -v
python3 -m unittest discover -s tests -v
```

The supervisor stages one anonymous folder in a fresh temporary directory per case. It runs a new Python process with isolated imports and copies only the [packet reader](../../kit/fixture_views.py), [tracer](../../kit/fixture_evidence.py) and [overlay code](../../kit/evidence_overlay.py). The public worker gets neither the original ID nor the answer key. The score command checks the supplied SHA-256 of the [freeze receipt](../../results/round2/09a2/freeze.json) and every input and output digest before opening the index and source grids. It independently compares the cell map with the grid projections and reprojects findings using the calibration vectors. No independent or sealed images, historical Kai views or defect deltas are used.

This separation prevents ordinary data leakage. It is not an operating system sandbox. For a blind agent run, generate an unpublished seed and give the agent access to only one anonymized packet. Keep receipts and labels with the reviewer. Repeated builds on the same machine produced identical scores and prediction bytes on three runs of seed 9202. Font rendering and PNG compression can change digests across environments. Preserve the receipt from your own run.

### Inspect one packet

Copy a packet to a neutral name. Use an output folder outside the packet. Omit the optional cell coordinates for the standard report.

```sh
cp -R out/cases/inspect/9529f4c65a391546 out/packet
python3 kit/fixture_evidence.py out/packet out/inspection --cell 32 43 31
python3 kit/evidence_viewer.py out/review.html out/packet
```

The [viewer builder](../../kit/evidence_viewer.py) also accepts several packets for a review after scoring. The published example uses 9529f4c65a391546, 3488af5d14153392 and 08c32f13905eb3bb in that order.

| Output | Contents |
|---|---|
| `evidence.json` | Candidate and packet SHA-256, camera basis, distinct ray counts, cell counts, paired observations and optional cell query |
| `states.npy` | 64 × 64 × 64 unsigned bytes in XYZ order, one constraint per cell |
| `overlay.png` | Both source and candidate views with labeled differences, missing evidence and conflicts |

Pixel XY is zero-based from the upper left. Cell XYZ starts at the minimum corner of the cube. Each finding records an origin with the direction coordinate zero. Follow the positive world axis to index 63. Candidate spans list every occupied run in that order, even when viewed from the opposite side. The JSON lists all conflicts, disagreement, relief and incomplete rays. Query any quiet cell with `--cell`. None of the outputs contains repair instructions.

All 93 kit tests passed, including 23 new tests. The interactive viewer passed camera switching, pixel selection, reset and keyboard checks at 1440 × 1030 and 390 × 844. These are controlled, pixel-aligned synthetic observations. Camera noise, segmentation error and autonomous agent decisions remain untested.

**Next, 09A.3** will measure local sections and clearance on the candidate, keeping physical measurements separate from evidence about which shape the source actually needs.
