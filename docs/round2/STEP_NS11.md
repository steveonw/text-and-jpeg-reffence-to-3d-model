# NS.11 — Read-only static GLB scene evidence adapter

18 December 2026 | Plan v1.63 | No production repairs or renderer runtime changes.

NS.10 traces canonical voxel rays and supports only certified exact-lattice previews. NS.11 is a separate scalable **surface visibility** path for real indexed or unindexed rigid triangle-list GLBs, with stable original scene, node, mesh, primitive and triangle identities. No quantization, simplification, welding, remeshing or repair. Even visible model depth is not measured reference depth. The NS.10 occupancy/preview gates are unchanged and do not automatically accept an NS.11 scene.

## Contract

- Strict existing GLB v2 embedded-buffer parser; one JSON and BIN chunk, no external buffer/image, sparse or compressed/extended geometry. Scene selection is explicit if ambiguous. Walk active nodes, reject cycles and repeated active parents, compose column-major matrices or TRS, including negative scale and nested instancing. Reject singular/projective transforms. No skinning, morph target or animation evaluation, required/used extensions, non-triangle modes or alpha-blended/masked materials. No external URI execution. Bounds checking, index/cardinality and stride checks, finite positions, resource caps (2M scene faces/vertices, 4.19M camera pixels).
- Keep original file bytes/hash, source node transform, accessor identity, original triangle winding/index order, raw attribute values and material ID. Interleaved and normalized supported standard scalar/vector attributes (position, normal, tangent, UV, color, custom); exact archival-copy command exclusively creates a file with identical SHA-256, including untouched embedded image bytes and metadata. No write-back/GLB reserialization, texture sampling, material graph validation, arbitrary extension preservation across edits or animation-ready topology guarantee. The array view is read-only and CLI reloads the source for every operation; it is not a cryptographic attestation of provenance.
- Indexed topology audit: raw connectivity, edges, Euler, boundaries, nonmanifold, inconsistent two-face winding, duplicate/zero-area triangles. No welding, vertex-link or global intersection certificate. Attribute seams may be counted as open raw edges; closed topology does not prove correct shape.
- Explicit registered orthographic pixel-center camera, orthonormal right/down/toward vectors, origin, center, pixels/unit, size. Bounded vectorized two-pass triangle raster: max model depth then deterministic lowest global triangle ID among near-equal hits; ties flagged. Two-sided geometric visualization, not material rendering or occlusion through transparency. Projected near-degenerate triangles excluded, not certified empty. Specific pixel trace re-evaluates all nondegenerate intersections ordered front-to-back and returns original IDs, local vertices, barycentric coordinates, world location, raw-normalized interpolated color/UV. A near-equal first hit or possible edge-on coincidence blocks a unique first hit. All outputs authorized=false. No parity or physical inside/outside claims. The raster is approximate floating-point geometry with finite tolerances, not exact predicates.
- Aligned RGB mask comparison uses NS.1's opt-in flat-render hypothesis; reports missing mask, extra mask, uncertain discrepancies, margin-qualified missing and near-background extra (RGB L1 <=2). Default margin >2 native pixels; unknown availability remains unknown and cannot justify the margin. RGB near background, painted dark areas, inconsistent drawings and silhouettes do not provide calibrated depth or independent masks. No automatic brush or edit authority.

## CLI

From kit root, set camera JSON to {"size":[1280,1280],"origin":[0,0.5,0],"right":[1,0,0],"down":[0,-1,0],"toward_camera":[0,0,1],"centre_px":[640,640],"pixels_per_unit":1090}. Registration is supplied, never estimated.

    python kit/negative_space_ns11_cli.py inventory --mesh model.glb --out inventory.json
    python kit/negative_space_ns11_cli.py copy --mesh model.glb --out exact-copy.glb
    python kit/negative_space_ns11_cli.py raster --mesh model.glb --camera camera.json --out surface-map.npz
    python kit/negative_space_ns11_cli.py trace --mesh model.glb --camera camera.json --pixel 640 640 --out ray.json
    python kit/negative_space_ns11_cli.py compare --mesh model.glb --camera camera.json --reference front.png --background 230 230 230 --out comparison.npz

Add --scene N for a different scene. All CLI outputs exclusively create; no overwrite. The array map includes face ID / depth / ties, source digest, scene, camera digest and authorization false; comparison records reference digest and RGB hypothesis provenance. On a tied ray, the display face is only a deterministic index, not an authoritative unique face. On a missing ray, no triangle ID or depth is inferred.

## Synthetic measurement

Fresh seed 1102026: 24 synthetic GLBs, each with two shared-mesh instances, random translations and signed nonuniform scales and orthogonal rotations beneath a translated parent; interleaved float positions/normals/custom, normalized UV/color, embedded PNG and material. Six orthogonal views per scene, 64x64 pixel centers. Independent signed-permutation analytic box bounds define expected mask and max depth, with exact source archive copies. The score checks 589,824 pixel rays, 28,636 foreground rays, 2,304 sampled full source traces; zero mask, depth or sampled ID errors, max absolute depth delta 8.88e-16. All 24 copies byte-identical. Exact score reproduced independently. This is a bounded box control, not general textured or self-intersecting mesh validation. All 775 kit tests passed, including 49 new tests. Focused tests cover tie, occlusion, raw seams, transforms, malformed inputs, unavailable mask, and copy/CLI refusal behavior.

Reproduce:

    python -m unittest discover -s tests -p test_negative_space_ns11.py
    python kit/negative_space_ns11_trial.py --seed 1102026 --cases 24 --out ns11-replay.json
    cmp ns11-replay.json results/round2/ns11/measurements.json

## Next gate

A private read-only character diagnostic uses the same adapter, with no source assets or private results in this repository. Next NS.12: guarded general triangle-surface proposals on synthetic non-lattice meshes, preserving local boundaries/attribute seams and exact untouched data, without automatic application. Establish independent geometric support, bounded changes, candidate topology and rollback before a private model or actual agent is permitted to stage edits. NS.10 exact lattice preview remains separately available; 10A.1 remains separate.
