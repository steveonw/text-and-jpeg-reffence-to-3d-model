# Step 09A.16 — practical evidence transfer

Step 09A.16 tests the 09A selective brush on a controlled defect transfer from an existing reconstructed Kai mesh and separately inspects image-only evidence. The known source is the already-reconstructed mesh converted to a voxel grid, not an independently measured real character.

Frozen certification corrected more cells at the same 16-ray budget. Both matched-budget experimental checkpoints passed the known-voxel transfer gates. Neither result authorizes editing the original mesh or ordinary image-only reconstruction.

## 1. Original mesh versus discrete test geometry

The higher-density sealed mesh supplies the known surrogate. Its compact predecessor is preserved separately and is not repaired here. The independent edge/vertex topology counts below do not prove absence of self-intersection or skinning readiness.

64³ cell-center parity agreed independently along all three axes with 0 odd-exit rays. It classified 3,572 occupied cells in 4 six-connected voxel components, despite one vertex-connected triangle shell. Grid volume difference relative to mesh signed volume: -0.287%. Thin or diagonally connected features can fragment during conversion.

On the same coarse calibration, compact occupancy is 3,571 cells, 3 XOR cells from sealed (99.92% IoU). This is coarse occupancy similarity, not surface equivalence.

A 128³ sampling check classified 28,856 occupied subcells (+0.690% volume difference). 1,637 coarse cells contain mixed subcell votes; center-sample versus four-or-more occupied subcells disagrees at 222 cells with 371 ties at four votes. Subvoxel geometry remains uncertain; the coarse grid is not a native character mesh.

| Original triangle asset | Triangles | Vertices | Connected components | Open edges | Nonmanifold edges | Winding conflicts | Degenerate faces |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sealed | 438,352 | 219,146 | 1 | 0 | 0 | 0 | 0 |
| Compact | 50,000 | 24,970 | 1 | 0 | 0 | 0 | 0 |

## 2. Frozen protocol and cell outcomes

16 controlled cases in 8 paired defect/control families, including 8 unchanged controls. Regions, signs and strokes are predeclared; these are deliberately introduced voxel defects, not newly diagnosed defects in a photograph.

Only one orthogonal signed pair supplies initial masks and clay views. Exact first-hit codes are available in two axes (four signed directions), and the third axis (both signed directions) is completely reserved until independent scoring. The two signed views on an axis are distinct depth directions, not independent silhouette evidence.

Both policies share the initial four actual range replies and the first follow-up four; frozen requests 12 more at once (4+12) while sequential requests successive groups of four (4+4+4+4). Hypothetical codes do not count as observations. Every checkpoint is reviewed against the original candidate using the unchanged selective split verifier; cap 48. Scores count corrected wrong cells and formerly correct cells made wrong (harm). Eligible is direct evidence within the permitted signed stroke; supported but uncommitted cells are not all residual cells.

202 wrong cells at baseline across the cohort. At 16 rays, sequential minus frozen corrected cells is -5; case-level paired comparison includes clean controls. No result claims a full repair.

The earlier 09A.15 synthetic experiment favored sequential by 16 corrected cells (2,537 versus 2,521 across 48 cases). Here the result reverses. Keep frozen certification as the lower-planning baseline for practical pilots; sequential remains an experimental option rather than the automatic default.

1 non-clean case was indistinguishable from the source across the available first-hit views and was left unchanged at every checkpoint. Unobservable defects do not become repair instructions.

| Strategy / checkpoint | Rays / case | Corrected | Residual wrong | Eligible | Eligible uncommitted | Exact fixes | Harm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mask only | 0 | 51 | 151 | 51 | 0 | 2 | 0 |
| Shared prefix | 4 | 52 | 150 | 53 | 1 | 2 | 0 |
| Frozen / 8 | 8 | 65 | 137 | 65 | 0 | 3 | 0 |
| Sequential / 8 | 8 | 65 | 137 | 65 | 0 | 3 | 0 |
| Frozen / 12 | 12 | 76 | 126 | 76 | 0 | 3 | 0 |
| Sequential / 12 | 12 | 75 | 127 | 75 | 0 | 3 | 0 |
| Frozen / 16 | 16 | 84 | 118 | 85 | 1 | 3 | 0 |
| Sequential / 16 | 16 | 79 | 123 | 80 | 1 | 3 | 0 |

| Checkpoint | Sequential relative to frozen | Correction difference |
|---|---:|---:|
| 8 | 0 wins / 16 ties / 0 losses | +0 |
| 12 | 2 wins / 13 ties / 1 loss | -1 |
| 16 | 1 win / 14 ties / 1 loss | -5 |

## 3. Independent held-out axis and safety gates

Global held-out counts sum disagreeing first-hit codes or binary outline pixels over the two reserved signed cameras for every case; local counts restrict those same comparisons to rays intersecting the stroke (not the whole character). Opposite-view outline disagreements count twice in signed-view sums. No comparison uses these values to select or validate a proposed edit before freeze.

On these exact surrogate measurements, there were zero newly disagreeing reserved-ray first-hit codes and zero newly disagreeing reserved outline pixels, zero harm, zero out-of-stroke changes, and zero changed clean controls for all eight arms. These are bounded empirical safety findings, not guarantees on noisy image inputs.

For this cohort the projected local and global holdout counts coincide, and both full-budget strategies finish with identical held-out code and outline counts despite different cell correction totals. Six-connected component count never increased. Surface mismatch compares occupied boundary voxels with the coarse source; it is not triangle quality, topology repair or pose readiness. A correct cell edit may leave other defects unresolved.

Both matched-budget experimental checkpoints passed the known-voxel transfer gates. Full correction is not required by this experimental gate. 128 frozen outcomes were validated with 101 distinct within-case evidence audits; 22/22 mutation checks passed. The largest observed subset search used 2 attempts.

| Checkpoint | Global code wrong before → after | Local code wrong before → after | Global outline wrong before → after | Local outline wrong before → after |
|---|---:|---:|---:|---:|
| Mask only | 73 → 61 | 73 → 61 | 58 → 50 | 58 → 50 |
| Shared prefix | 73 → 61 | 73 → 61 | 58 → 50 | 58 → 50 |
| Frozen / 8 | 73 → 56 | 73 → 56 | 58 → 44 | 58 → 44 |
| Sequential / 8 | 73 → 56 | 73 → 56 | 58 → 44 | 58 → 44 |
| Frozen / 12 | 73 → 53 | 73 → 53 | 58 → 42 | 58 → 42 |
| Sequential / 12 | 73 → 55 | 73 → 55 | 58 → 44 | 58 → 44 |
| Frozen / 16 | 73 → 53 | 73 → 53 | 58 → 42 | 58 → 42 |
| Sequential / 16 | 73 → 53 | 73 → 53 | 58 → 42 | 58 → 42 |

| Full policy | Sum of components before → after (reference) | Boundary voxel mismatch before → after | Rollbacks verified | Held-out code improved cases |
|---|---:|---:|---:|---:|
| Mask only | 63 → 63 (64) | 271 → 206 | 16 | 1 |
| Frozen / 16 | 63 → 63 (64) | 271 → 178 | 16 | 3 |
| Sequential / 16 | 63 → 63 (64) | 271 → 181 | 16 | 3 |

## 4. Matching budget, distinct planning overhead

Aggregate source replies and planning counters are compared at the same full 16-ray quota. Planner calls below exclude the shared initial one per case and count follow-up planning; additional subset gate checks are not full verifier cost or wall time. Results from one source do not justify choosing a production default from these small paired trials alone.

| Acquisition metric | Frozen | Sequential |
|---|---:|---:|
| Changed followup | 0 | 11 |
| Final group gate checks | 2 | 2 |
| Group gate checks | 2 | 2 |
| Measured disagreement | 21 | 23 |
| Planner calls | 16 | 48 |
| Ranking slots | 192 | 320 |
| Rays | 256 | 256 |
| Reviewed prefix group gate checks | 1 | 1 |
| Scenario builds | 16 | 48 |

## 5. Separate image-only track — no edits

Kestrel paired front, side and rear montage panels were segmented from the available screenshot using a perimeter-color threshold (primary maximum-channel RGB difference 20; sensitivity 15 to 25), removal of tiny components and no hole filling. Each foreground bounding box was independently scaled uniformly to a common height and aligned to its baseline. This can hide absolute scale or offset differences; shading and anti-aliasing can affect masks.

The mean approximate screenshot IoU was 94.46%. The original montage labels its different input-mask score 96.2%; this is NOT a numerical replication. Novel-angle panels are not a matching camera pair; raw masks, calibrated cameras, reference depth and mesh identity are unavailable from the montage.

The direct Kai illustration pair is not comparable: full-body front reference versus oblique head/shoulder crop. No IoU or depth value is claimed for that pair. Visual collar, face and hair irregularities warrant inspection, not repair.

Historic 08F and 08G registered outline maps are separately audited using archived pixel counts, not re-rendered. The 08F outline masks derive from finite independent reference-depth and triangle-hit maps; this audit did not make a new depth measurement. They are historical registered outline metrics, not the 09A.16 reserved surrogate axis or the approximate montage IoU.

4 image-only comparison items received inspect-only scope receipts; all unchanged, zero range measurements and zero committed cells. Geometry authority: none.

| Kestrel screenshot view | Missing normalized mask pixels | Extra normalized mask pixels | IoU | Threshold sensitivity |
|---|---:|---:|---:|---:|
| Front | 389 | 775 | 95.02% | 93.48% – 96.03% |
| Side | 274 | 681 | 93.65% | 92.01% – 94.44% |
| Rear | 366 | 867 | 94.70% | 93.03% – 95.45% |

| Historical registered Kai asset | Views | Triangles | Mean outline IoU |
|---|---:|---:|---:|
| 08F | 8 | 668,896 | 96.24% |
| 08G / COMPACT | 8 | 50,000 | 94.85% |
| 08G / SEALED | 8 | 438,352 | 94.85% |

## 6. Experimental CLI and decision

The public practical_transfer.py CLI separates scope, review and image-only. See python practical_transfer.py --help. Scope declares trusted source identity and calibration, a two-axis availability split and a distinct held-out axis. Review checks a frozen acquisition chain and actual ordered replies before generating an isolated voxel candidate with supported/committed layers. The CLI does not authenticate physical source provenance and does not use reserved evidence for committing changes.

Image-only emits an inspect-only receipt; candidate and reference hashes bind file identity, not geometric truth. No mask or depth is inferred as repair authority. Future image-only work needs comparable calibrated views, independently measured depth, or explicit user intent to model an artistic assumption separately.

Aggregate arithmetic and held-out view sums independently reconstructed from the private score. No asset, image, per-case result, coordinate, source hashes or raw reply is exported here. 380 loadable kit tests passed. All 20 new focused tests passed (included in those loadable tests). Full test discovery also reported one import error: scikit-image is unavailable in this environment; 11 historical fixture-score tests were blocked, so this is not a complete-suite pass. The full private trial replay reproduced the sealed scores.

Proceed to Step 10A: a mesh-readiness and skeleton/skin pilot on the preserved original compact triangle mesh, only if actual topology and local quality inspection support it. Check hands, shoulder and hip deformation regions, neutral-pose skeleton/weights and bounded bend tests; do not use the 64³ voxel edits as a rig-ready mesh or make automatic repairs to the source.

The private evidence is intentionally separate from these public aggregate results.
