# NS.14 — Adaptive fixed-boundary triangle regions

18 December 2026 | Plan v1.66 | Read-only region discovery; no production edits.

NS.13 accepted source meshes up to 1,000,000 faces/vertices but used caller-supplied convex projected disks. NS.14 constructs a patch from an original source triangle ID. Choose its closest-to-centroid original vertex (explicit ID tiebreak), collect its complete affected-face vertex star and the complete incident shading-normal support halo. No new triangles or vertices. Preserve original IDs.

## Constructor

- For the required normal halo, set the origin to the seed vertex and the world scale to the maximum distance of the halo's vertices from it. Try at most three distinct right-handed frames: seed area-weighted normal, seed-face normal, halo area-weighted normal. Deduplicate within 0.25 degrees; the local movement direction is NOT determined by the constructor. No supplied reference depth or hidden truth is consulted.
- Require all halo faces initially; grow only by original incident faces. Enforce at most 512 faces, all vertices within three halo radii, no protected face in the patch, and at most 96 distinct candidate states per frame (including invalid ones). Caps may be lowered, not raised. A batch closure path (up to 18 steps) adds actual neighboring triangles across every nonsupporting boundary edge, then recomputes concavity. A bounded priority queue ranks remaining candidates by maximum and total support-line violation and face count. At up to three reflex corners, try the complete incident fan or either original boundary-edge neighbor. No hull face creation, arbitrary remeshing, relaxed EPS, or claim of optimal/minimum region.
- Check candidate projections and simple oriented boundary for search ordering. Acceptance runs unchanged NS.13 region, normal_scope, and full-scene stationary clear_prism; complete convex projected disk, fixed boundary, local vertex-link checks, protected normal halo, near-coincident seam and authored-normal refusal. Stationary clearance only, not a swept displacement certificate. A region may pass but a later proposed edit can fail. Full source and all indices remain unchanged. No depth inference, topology repair, automatic edit/agent or authorization.
- Receipt includes source digest, original seed face/vertex, required halo, tried frames and bounded search counts, original patch face IDs, boundary and normal-support IDs if accepted. A refused search is not a proof that no possible region exists. Replay reconstruction with source, receipt, externally pinned canonical JSON digest. CLI exclusively creates receipt; no mesh write.

## Paired frozen experiment

Pilot with single-corner search exposed limited success on heavily jittered surfaces. Added batch closure and evaluated a fresh fixed seed **1403026**, two variants of 16 families plus one dense source: 33 static source GLBs. Regular uniform-diagonal controls, jittered grids, Delaunay triangulations of irregular points, harder irregular grids, wrong/missing evidence, protected normal halo, authored normal, coincident split seam, folded geometry, radius/face caps, detached obstacle and remote occluder. Largest source 547,596 triangles. Same seed face and vertex for original NS.13 one-, two-, three-ring baseline and NS.14 adaptive method; radius/face budget controls intentionally restrict adaptive construction. Frozen source and hidden synthetic geometry separately; decisions and scripted displacement requests frozen before independent Moller-Trumbore simulated ranges; responses and previews frozen before scoring.

| Stationary region result | Count |
|---|---:|
| Three-ring baseline eligible | 8 / 33 |
| Adaptive eligible | 17 / 33 |
| Newly eligible | 9 |
| Baseline regressions | 0 |
| Adaptive guard | 16 |

All eight jittered/Delaunay add/cut source variants gain certified regions (40–126 faces), plus one dense source (28 faces). Two harder jittered sources exhaust search; two each protected, authored normals, seam, fold, radius budget, face budget and swept stationary obstacle refuse. Two remote ray occluders pass stationary construction but fail unchanged NS.13 displacement request/visibility check.

## Downstream evidence transfer

15 constructed regions generate a scripted one-vertex NS.13 range request. This is not proposal-generation evaluation: synthetic correction is predeclared along world Z; the script moves along the chosen seed frame and honest held-out ranges can veto. 21 journals: nine correct unapproved previews (max moved-vertex error 1.31e-11 world units), ten overlay-only, two deliberately false previews where both declared families fabricate matching range (error 0.0015 world units). Both alternate-frame Delaunay proposals were vetoed by truthful ranges, despite eligible regions: constructing the boundary and choosing the correct displacement direction are distinct tasks. Missing range and one false family also stay overlay-only. All 21 transactions restore original bytes exactly; all preview indices and unrelated position/normal/UV/color/material/image bytes retained. No actual sensor, authenticated evidence independence or authorization.

26 new regression tests cover deterministic construction/replay, tamper, fixed normal support, monotone existing-face closure, budget caps, seam/normal/protection, obstacle/occluder, honest transfer and missing evidence. Frozen numeric report: [measurements](../../results/round2/ns14/measurements.json).

## Reproduce

    python -m unittest discover -s tests -p test_negative_space_ns14.py
    python kit/negative_space_ns14_trial.py --out ns14-run --seed 1403026 --count 2
    python kit/negative_space_ns14_trial.py --out ns14-run --rescore

    python kit/negative_space_ns14_cli.py construct source.glb ORIGINAL_FACE_ID receipt.json
    python kit/negative_space_ns14_cli.py verify source.glb receipt.json PINNED_CANONICAL_JSON_DIGEST

The dataset is procedural; archive contains frozen source, synthetic truth, request/response/preview records and exact scores. Region selection must not be confused with authentic depth, defect identification, repair or global geometric certification.

## NS.15 gate

Local smoothing / directional proposal selection on an eligible fixed-boundary patch. Protect authored edges, thin positive/negative spaces, fixed boundary and complete normal support. Test against innocent detail and wrong orientation controls; score only after independent range freeze. Smoothing must not manufacture material or destroy a genuine gap. Repeat read-only realistic model probes where useful; no real-model edit without independent geometric support. 10A.1 remains separate.
