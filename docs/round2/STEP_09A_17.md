# 09A.17 — local triangle-density and appearance brush (opt-in bridge to 10A)

## Purpose

A real-character repair pilot motivated separating surface sampling density from artistic RGB placement. This step generalizes the technique without publishing private reference images or character meshes. It is an experimental array-mesh tool, not an automatic repair mode, not a rigging implementation, and not a new renderer release. Step 10A remains the next larger milestone.

## Tools

* `kit/mesh_appearance.py`: explicit face selection + maximum edge length + face budget. Deterministic conforming midpoint splits share one midpoint per edge, preserve original positions/order and planar surface, interpolate RGB, record the original parent of each triangle and include neighboring splits needed for conformity. Reject invalid, open, inconsistently wound, duplicate or degenerate edge topology; fail atomically on budget/pass limits. The edge-manifold audit is not a full vertex-link or self-intersection check.
* `paint`: explicit vertex selection + caller-aligned orthographic RGB guide(s) + trusted pixel mask. Tests geometry-derived model visibility at each projected vertex ray, rejects back/grazing, masked, out-of-frame and occluded/unresolved samples; conflicting valid colors abstain. RGB interpolation only, no vertex/index movements. A single aligned picture can supply artistic color, not measured depth. Common color space and alignment are caller responsibilities. Projection is orthographic only, samples nearest pixels, visibility uses the candidate not the reference surface; near boundaries/coplanar ties, transparent materials or incorrect registration can still mislead. It has no automatic blending/filtering, normal/UV/material/skin support or self-intersection guarantee.
* `kit/mesh_appearance_cli.py`: creates separate array transactions (`before.npz`, `after.npz`, `receipt.json`, optional `parent_face.npy`), refuses existing destination, verifies round-trip digest and supports exact array rollback. Hashes detect mismatches against the saved receipt, not malicious replacement of the whole receipt and arrays. No default behavior has changed. Do not use for an already rigged or textured model unless all missing attribute-transfer support is implemented.

## Reproduce

Dependencies: Python 3.10+, NumPy, SciPy, Pillow (benchmark preview only). From the kit repository root:

```sh
PYTHONPATH=kit:tests python -m unittest discover -s tests -p 'test_mesh_appearance*.py'
PYTHONPATH=kit python kit/mesh_appearance_trial.py output-09a17
```

Mesh NPZ: exact keys `positions` (N×3 finite), `faces` (M×3 integer indices), `rgb` (N×3 normalized common-space RGB in [0,1]). Selection NPY: bool array of length M for refine or N for paint. Guide Manifest: JSON array, each item has unique `name`, `arrays` (path to NPZ with H×W×3 normalized RGB and H×W boolean `valid`), `origin`, `right`, `down`, `toward`, `scale` (pixels/model unit), `centre` (pixel-edge coordinate). Camera axes must be orthonormal. User chooses selection and manual calibration. Geometry lengths and tolerance are in model units.

```sh
python kit/mesh_appearance_cli.py refine mesh.npz faces.npy refined --max-edge 0.045 --face-budget 30000
python kit/mesh_appearance_cli.py paint refined/after.npz vertices.npy painted --guides guides.json
python kit/mesh_appearance_cli.py rollback painted undo.npz
```

## Synthetic findings

Three analytic flat-face color fields (rings, diagonal bands, checkerboard) on a closed box; the paint guide uses a 160-pixel image and scoring uses an independently sampled 177-pixel grid with distinct offset/scale. Comparative arms: original, paint on original triangles, local refinement then paint. The outer border is the same gray as the source, so a corner-only coarse representation cannot reproduce the interior pattern. This is intentionally a sampling-density fixture, not a broad benchmark of direct painting or a novel view.

| Pattern | Original RGB MAE | Coarse paint RGB MAE | Refined + paint RGB MAE | Relative reduction |
|---|---:|---:|---:|---:|
| Rings | 0.193089 | 0.193089 | 0.050124 | 74.04% |
| Bands | 0.193161 | 0.193161 | 0.056605 | 70.70% |
| Checkerboard | 0.193412 | 0.193412 | 0.065161 | 66.31% |

12 to 2,182 triangles in this deliberately tiny box fixture. Euler characteristic 2, one component, area 4, signed volume 0.5, no open/nonmanifold/duplicate/zero-area faces or inconsistent edge winding before/after. Analytic same-plane mask IoU 1.0 on all three cases. Paint does not change mesh positions or indices. Exact array rollback for both passes. All three color fields are generated from code; no character asset is included. [Measurements](../../results/round2/09a17/measurements.json).

17 focused tests cover all eight triangle split cases, shared-edge conformity, source vertex retention, parent containment, area/volume, permissions of explicit selection, budget/pass-limit stops, invalid input, conflicting and matching guides, mask/outside/grazing abstention, occlusion by a second closed box, exact replay, CLI and altered transaction rejection. These are controlled fixtures and not proof of general appearance accuracy, no self-intersections, or real-world geometry recovery.

## Decision

Keep the tool opt-in. Preserve earlier artistic candidates separately. Do not promote finer mesh sampling or cleaner color into a geometry confidence claim. Next: 10A mesh readiness and controlled skinning, with original mesh/approved artistic output as separately identified variants, not interchangeable ground truth.
