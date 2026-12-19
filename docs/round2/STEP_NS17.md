# NS.17 — Bounded non-lattice local occupancy and source boundary correspondence

18 December 2026. Read-only research prototype; **no material edit command**.

## Motivation

NS.16 staged signed volume changes only on an exact lattice. A typical reconstructed triangle mesh is not that lattice: a thin tilted wall or gap can lie between sampled centers. Before proposing a local Boolean-like edit, map individual original triangles to the neighborhood, reserve a conservative boundary band, and compare two resolutions over the same physical region. The map describes the **supplied mesh**, not unseen target geometry, silhouettes, camera pixels, or physical depth.

## Method and limits

- Static identity, single indexed GLB primitive; bounded one-million source vertices/faces, coarse grid dimension 2–8, fine dimension 4–16, 60,000 face-cell associations, normalized coordinate cap. Original index/attribute data remain immutable. No weld or repair of invalid topology.
- Audit original edge incidence, orientation, degenerate/duplicate triangles and each vertex link cycle. Failing audit withholds all occupancy but still maps the local triangle overlays. The audit is **not global geometric self-intersection checking**; overlapping shells are adversarial controls.
- ROI defines an orthonormal basis, world-unit pitch and center. Both grids occupy the same box. For every axis, scan full-source transverse AABBs, with no crop along ray depth. Cluster coincident consistent incident-face crossings, require alternating signs, withhold grazing, ambiguous hits and surface contacts; all three axes must agree at a center.
- Expand each cell by a fixed 0.05 coarse pitch in each local direction at both scales. Conservative padded triangle-box separating-axis checks retain contact. A cell whose padded box touches any source triangle is unknown, including if its center's state is otherwise known. Empty/material labels are conditional on a valid oriented non-self-intersecting source and finite numerical tolerances. This is not an exact arithmetic certificate, signed distance, occupancy confidence or target evidence.
- Clip the original triangle against each cell in original ordered barycentric coordinates (numeric pad 1e-8 coarse pitches); retain triangle ID, ordered vertex IDs, weights and normalized area. Boundary contact can map to multiple cells; not welded or stitched. Verify child-face union, padded-band subset and clipped area per face vs parent. Coplanar repeated area or other mismatches withhold correspondence reconciliation rather than guess ownership. All-eight matching known children required for a stable parent. Explicit protected faces, near-coincident IDs, non-area-weighted normals, UV inventory, normal maps and custom/tangent attributes are diagnostics, not permission to edit.
- Simulated first-hit acquisition is a separately frozen request of both signed directions and three nonparallel axes per declared family B/C, not source tracing masquerading as target measurements. A solid source cell's **center point** may be contradicted by empty prefixes on two different axes across two declared lineages. These are points, not target-cell volume; a common faulty acquisition can still fool both families. No range authentication or physical sensor.
- Source receipts require external pins and exact replay; input files and existing output files are not rewritten. Synthetic case targets only enter the response/scoring stages after public maps and request plans freeze.

## Experimental protocol

19 fixture families, two independently seeded instances each (seed 1703026, 38 synthetic sources). Two coordinate frames per source yield 76 maps. Geometry includes slanted box, curved convex ellipsoid, torus, thin tilted wall, 0.12/0.48 gap (scaled with pitch), sealed cavity, interior-only ROI, exactly aligned contact, protected face, custom normal, split seam, open mesh, pinched vertex, overlapping shells, visible extra/intended bridge pair and hidden target cavity/solid pair. Fresh permutations, translations and common physical scales; each family is intentionally constructed, not a representative random sample of real meshes. Source-paired target alternatives have byte-identical source GLB/spec/map receipts. Same 125 world-coordinate probes per pair of frames compare containing fine cells. Independent solid-angle winding and plane/barycentric contact oracle checks every center and all eight corners; mixed means at least one of these samples disagrees with the proposed cell label, **not** an exhaustive geometric proof. Independent Möller-Trumbore target first-hit oracle; deliberately missing C, one false B, and shared false B/C controls, 1,728 attempted first-hit rows per journal (including missing). No adaptive targeting in this bounded diagnostic study.

## Measured results

| Measure | Coarse 6³ | Fine 12³ |
|---|---:|---:|
| Cells over 76 maps | 16,416 | 131,328 |
| Center-known | 13,326 | 106,600 |
| Center oracle disagreements | 0 | 0 |
| Center-known label disagrees with at least one sampled corner | 7,104 | 29,504 |
| Guarded whole-cell known | 5,348 | 71,438 |
| Guarded label disagrees with any sampled center/corner | 0 | 0 |
| Guarded known with unknown oracle point | 0 | 0 |
| Padded boundary cells | 10,284 | 44,908 |
| Exact clipped contact cells | 9,807 | 40,163 |

Of 119,926 known center labels, 36,608 could not be extended to whole cells based on corner samples; 76,786 guarded labels retained with zero observed disagreement. Unknowns are valid outcomes. 5,348 stable coarse cells, zero coarse-known withheld by children in these fixtures; 9,807 mapped coarse parents, zero face-ID, padded-band or area reconciliation mismatches. Twelve invalid-index-topology maps withhold all labels while preserving correspondence overlays; overlapping shells are not globally rejected (the origin probes remain unknown). For the 4,750 shared world probes: 2,568 both known and same, 398 one unknown, 1,784 both unknown, 0 opposite. No claim of orientation invariance for unknowns.

Both scales withhold the four thin-wall and four narrow-gap origin-containing probes; independent origin points are material and empty respectively. Wider gap remains unknown coarse, becomes empty fine in both axis-aligned frames, remains unknown in both tilted frames. In the whole ROI buried inside a larger source mesh, all cells remain material although no local surface is present; full-depth rays matter.

| Simulated acquisition | Disputed center points | Actually target material (false empty) |
|---|---:|---:|
| Honest two-lineage range (8 journals) | 48 | 0 |
| Missing C (8 journals) | 0 | 0 |
| One false B (2 intended-bridge controls) | 0 | 0 |
| Both share false range (2 intended-bridge controls) | 48 | 48 |

Identical hidden cavity and solid targets have identical outer first hits and zero disputed points; neither concealed interior is reconstructed. True bridge discrepancies are localized at points, not certified as whole-cell removals. Shared false measurements defeat corroboration; do not authorize edits. All 20 range journals are simulation, all outputs overlay only. All source receipts and response overlays replayed against original inputs before scoring; 34 new focused tests passed.

## Reproduce

From kit root, with project requirements and Python/SciPy:

```sh
PYTHONPATH=kit python kit/negative_space_ns17_trial.py --out /tmp/ns17 --seed 1703026 --count 2
cp /tmp/ns17/pins.json /tmp/ns17-external-pins.json
PYTHONPATH=kit python kit/negative_space_ns17_trial.py --out /tmp/ns17 --rescore --expected-pins /tmp/ns17-external-pins.json
python -m unittest discover -s tests -p 'test_negative_space_ns17.py'
```

Inspect one source with explicit source hash and JSON spec (keys source_sha256, origin, basis, pitch, n, protected_faces):

```sh
python kit/negative_space_ns17_cli.py inspect --mesh source.glb --spec spec.json --expected-source SHA256 --out receipt.json
python kit/negative_space_ns17_cli.py verify --mesh source.glb --spec spec.json --expected-source SHA256 --receipt receipt.json --expected-receipt RECEIPT_SHA256
```

Receipt statuses are always `overlay_only`, `authorized:false`, `mesh_edit:false`, `physical_evidence:false`. No hidden target or physical range is necessary for a source-only map. No automated model operator or renderer runtime changes.

## Next: NS.18

First establish deterministic shared cut-interface ownership (including exactly coplanar contacts), preserve original face and seam records, and test bounded conforming trim/stitch **on synthetic triangles**. Before any unapproved local material preview, require explicit protected boundary, unchanged original outside arrays, independent target evidence with honest/false controls, topology/clearance and rollback. Unknown source cells, hidden target depth, and unverified provenance stay unresolved. General triangle Boolean, untrusted geometry and arbitrary material/seam transfer are not established. 10A.1 is separate.
