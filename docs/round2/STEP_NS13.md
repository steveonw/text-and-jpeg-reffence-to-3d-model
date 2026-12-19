# NS.13 — Dense mesh local brush and protected normal refresh

18 December 2026 | Plan v1.65 | Synthetic preview only; no production edits.

NS.12 limited the full mesh to 20,000 faces and left stale authored normals. NS.13 separates local patch size (512 faces, 128 moved vertices) from dense-source cap (1,000,000 faces and vertices). The source remains an indexed, static, single identity primitive with closed consistently oriented edges; complete global edge/duplicate/zero-area audit and local vertex-link checks, not a global self-intersection or global vertex-link certificate. Source triangle IDs do not change. A caller supplies a local scale in world units; displacements, brush radius, and range tolerance are then expressed in local-scale units. Bounds on dynamic range and actual float32 projection drift guard small regions.

## Geometry and appearance

- The same convex-projected disk predicate, fixed boundary, signed displacement, linear brush falloff, quantized candidate and 60-degree face normal cap as NS.12. Full-scene conservatively padded triangle-AABB filtering identifies every triangle potentially intersecting the swept prism, then NS.12 half-plane tests on the original face IDs. No centroid pruning or cropped geometry authorization. A separate padded transverse-AABB line filter retains potential barycentric/grazing hits; same continuous first-hit oracle, scene-wide for both old and proposed surfaces.
- Index all vertex incidence. Normal-support vertices are every vertex of a changed face; every face incident on them must be inside the patch and none protected. All normal-support vertices must be strictly interior. Refuse near-coincident split vertices (EPS in local-scale units), changes through fixed boundary, unknown custom vertex attributes, active tangents, normal textures, and nonpacked/aliased position or normal accessors (including one accessor reused by multiple attribute semantics). Packed float32 source NORMAL must be unit length and agree within 0.5 degree with the area-weighted source neighborhood. This is a restricted smooth shading policy, not a custom-normal or UV seam reconstruction algorithm.
- Recompute only those area-weighted normal rows over complete incident triangles. Preserve every index, nonedited position/normal row, UV/color/material and embedded image byte. Update accessor extrema where present; append explicit ns13_preview marker with authorized=false. No tangent regeneration, texture reprojection, topology edit, full-scene self-intersection guarantee or source write-back. No approval/apply command.
- Two distinct declared families and two nonopposite directions must each support every changed vertex and changed-face centroid. Same continuous range comparison, now normalized by scale (EPS=2e-6 local-scale units). Source mask/RGB is not a measured physical range. Missing range, wrong range or occlusion leaves overlay-only or refuses. Distinct family names are not authenticated, and samples are not a dense physical surface certificate.

## Experiment and results

Seed 1302026; 11 sources, 14 journals; one 547,596-triangle source (273,800 vertices), ten 23,100-ish triangle sources. Synthetic slabs with alternating triangulation, local slope, rotation, true area-weighted normals, UV, RGBA and embedded image. Public source/proposal, truth, requests, responses and previews frozen separately before scoring. Independent Moller-Trumbore intersections on held-out truth simulate range. Proposals scripted, not an AI or sensor benchmark.

- Three honest previews (raise, lower, dense raise); max moved position error 1.17e-10 world units. Each moves one vertex, affects eight faces, refreshes nine normals with 32 incident support faces. On dense source, 547,588 other faces geometrically unchanged (24 additional faces may change shading) and all 547,596 indices retained. Maximum normal error on the nine refreshed vertices drops from 10.686 degrees to less than 0.001 degree; only packed selected position and normal rows differ in BIN.
- Six guard refusals: protected normal support, insufficient patch halo, authored normal, detached swept obstacle, remote ray occluder, and repeated family.
- Four overlay-only journals: missing range (2), truthful wrong proposal, and one fabricated family with one truthful. One deliberately false preview survives two fabricated matching ranges, error 0.003 world units. No authorization. Eight exact verified rollbacks.
- 25 new regression tests cover broad phase vs unfiltered ray queries, grazing, normal seam, full-scene blockers, mask-only and uncertainty refusal, source binding, candidate and receipt tamper, and exact attribute preservation. Frozen replay exact.

## Replay and file interface

    python -m unittest discover -s tests -p test_negative_space_ns13.py
    python kit/negative_space_ns13_trial.py --out ns13-run --seed 1302026
    python kit/negative_space_ns13_trial.py --out ns13-run --rescore

JSON measurements: [numeric report](../../results/round2/ns13/measurements.json).
CLI: python kit/negative_space_ns13_cli.py --help. For request, supply source, proposal and new output path. Request digest is canonical JSON SHA256 (sorted keys, compact separators, no trailing newline). For preview supply source, proposal, request, response, pinned request/response digests, new receipt path and new candidate path. Response schema ns13-response-v1; request_sha256 and ordered rows {index,family,range,uncertainty}; null means unavailable. For rollback supply same paths plus new original-copy output. No overwrites.

## NS.14 gate

Dense size is no longer the limiting gate on these fixtures. Investigate deterministic adaptive region formation on irregular triangle neighborhoods, using original topology, projected boundary and fixed normal support. Preserve conservative swept and ray checks; do not weaken convexity/normal/independent-range rules to force a repair. Test deliberately irregular, nonconvex and seamed synthetic meshes first; read-only real-model eligibility remains separate. Independent authentic range and further actual-agent tests remain open. 10A.1 remains separate.
