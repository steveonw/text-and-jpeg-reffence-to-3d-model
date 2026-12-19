# NS.18 - Protected conforming signed height-graph trim and stitch

18 December 2026. Research prototype, not automatic repair, arbitrary triangle Boolean or topology-changing hole creation. No new renderer implementation.

## Goal

NS.17 mapped original triangles to local cells without converting them to a lattice. NS.18 establishes a bounded non-lattice interface experiment: split original triangles on a shared cut contour, keep the stationary outside triangles, and replace the inside surface with a signed height-graph cap. This changes material volume without globally remeshing the object. It is deliberately simpler than punching a through-hole, joining disconnected objects or Boolean subtraction.

## Method

- Static closed oriented identity indexed single-primitive GLB. Source maximum 100,000 vertices/faces; selected patch <=512 original faces; <=4,096 appended vertices and <=2,048 attempted range rows; use NS.17 original index and vertex-link audit, local near-coincident seam guard, NS.12 convex positive projected disk and NS.13 conservative full-scene swept-prism clearance. No global geometric self-intersection guarantee; source condition remains important.
- Model-unit frame, uniform scale, radius in [0.05,2] normalized units and signed displacement bounded at 0.25. Round or square brush is a scalar field sampled at original source vertices and linearly interpolated per triangle; this is a polygonal contour, not an exact circular cut. Outer patch loop strictly negative; all touched faces and their original vertex halo must avoid protected faces. Refuse near-zero but not exactly zero threshold and near-endpoint cuts.
- For each source edge with opposite signs, compute one canonical cut point from sorted original edge IDs and a single barycentric pair. Both incident triangles reuse that index. Split each parent triangle by the scalar sign; retain original untouched face indices in their original order, append stationary fragments and cap triangles with parent face IDs. Original positive vertices remain in the source prefix; append signed displaced clones. Exact zero endpoints reuse the original ID; an entire zero triangle is owned by the stationary side once. Do not weld. Interface must be a single closed directed loop, each edge owned once by each side with opposite winding. Positive cap must be a disk and the complete changed patch must still be an injective convex-projected disk, with the same fixed outer boundary. Floating-point quantization, topology, vertex links, component/Euler intent, protected halo, clearance and maximum face-normal change are checked.
- Preserve complete original GLB binary as a prefix, original inactive accessors and views, all original active vertex positions/UV/color bytes as prefixes of new active accessors, retained original face triples and original material, texture and embedded image records. Active face order is explicitly remapped; original positive vertices can become unreferenced. New edge UVs and colors interpolate from original edge weights; clones retain original UV/color. Normalized integer color rounds to nearest encoded unit (at most half one unit). This is parameterization transfer, not perception/texture reconstruction; original texture pixels remain unchanged. NORMAL, tangent, custom and normal-map attributes refuse, rather than silently keeping stale or destroying authored normals. Existing render/skin/morph/multi-primitive limits remain.
- No candidate export until **all** sampled cap triangle centroids have two resolvable nonparallel first-hit predictions, from distinct declared families. Freeze source, proposal, request inventory and candidate/certificate hashes before target acquisition, externally pin response/request, demand complete rows and uncertainty-bounded agreement with predicted candidate and disagreement with baseline. No physical depth, authenticated independent sources or autonomous acceptance. A matching range is not a complete volume observation. Candidate export is explicitly unapproved, no apply or overwrite. Verified rollback-to-copy returns byte-exact original GLB.
- Independent analytic target oracle in a separate trial: each original triangle defines two affine planes (original and displaced) and its linearly interpolated scalar sign selects the valid half. Moller-Trumbore ray intersection tests the original triangle domain and scalar sign, without copying the candidate mesh/clipping code. Independent exact integral of positive linear field gives signed volume change. 17x17 off-grid vertical ray samples per exported mesh plus volume comparison. Parameters were scripted and truth uses the same signed field family, not arbitrary unseen shapes or a learned repair agent.
- Independent post-score parent audit reads original/preview GLBs and face map only, solves original projected barycentrics at all output corners, checks stationary fragment heights, cap signed heights and per-parent projected area conservation. These are numerical checks, not exact predicates.

## Frozen experiment

Seed 1803026; 22 fixture families x two instances = 44 synthetic source cases. Includes curved/slanted additions and cuts, exact aligned square edge and entire-zero-face contacts, byte-identical intended/no-op pairs and hidden cavity, protected halo, scope boundary, near threshold, thin wall, obstacle, occluder, split seam, open mesh, original normals, aliased family, parallel view, folded source, detached far component and dense source (40,800 faces). Geometry, scale, rotation, offset/index permutations are seeded; exact contact controls preserve representable coordinates, each has independent original ID permutations. Bounded synthetic design, not representative real reconstructions.

| Outcome | Count |
|---|---:|
| Source cases | 44 |
| All journals incl. guards | 58 |
| Geometry/input/visibility guards | 24 |
| Range-rejected overlays | 16 |
| Honest correct unapproved previews | 14 |
| Honest wrong previews | 0 |
| Shared-false wrong unapproved previews | 4 |
| Exact rollback/replay journals | 34 |
| Authorized edits | 0 |

Six missing-lineage overlays (two B and four C); four one-false overlays; six honest intended/hidden cavity overlays; four shared-false wrong previews. Both intended-add and intended-cut controls are byte-identical to their corresponding proposed-change source/request; hidden-cavity source/requests and exterior first hits match the intended-add no-op. This is why independent target provenance remains a distinct open gate.

Across 14 honest previews: 42,764 original vertex records preserved; 85,018 untouched original triangles retained (including both 40,800-face dense cases' untouched regions); 446 touched original parents; 400 stationary fragments; 526 new cap triangles; 240 shared cut vertices; 126 displaced clones; 302 interface edges, of which 62 exact original zero edges; two whole zero faces kept stationary. All output meshes have unchanged component count and Euler characteristic, no indexed topology/link defect. 1,052 simulated first-hit requests and 4,046 independent target probes on correct previews. Maximum independent local-height error 2.3814e-8 normalized units; max signed-world-volume error 1.7236e-8 cubic model units. Max raw color interpolation error 0.498986 encoded unit. Independent per-parent audit of all 18 exported meshes (including intentionally false previews) tests 574 touched parent areas: max projected-area error 2.0890e-8 squared local units; max stationary-height error 2.6837e-8 local units; max cap-height error versus requested lift 2.8943e-8. Correct correspondence is not correctness of target intent: four shared-false previews still geometrically conform but are wrong, and remain unapproved.

40 new focused tests. Separate frozen rescore and complete fresh experiment regeneration reproduced score bytes and freeze pins exactly. No user model or renderer runtime changes.

## Reproduce

From kit root:

```sh
PYTHONPATH=kit python kit/negative_space_ns18_trial.py --out /tmp/ns18 --seed 1803026 --count 2
cp /tmp/ns18/pins.json /tmp/ns18-external-pins.json
PYTHONPATH=kit python kit/negative_space_ns18_trial.py --out /tmp/ns18 --rescore --expected-pins /tmp/ns18-external-pins.json
PYTHONPATH=kit python kit/negative_space_ns18_audit.py --trial /tmp/ns18 --out /tmp/ns18-parent-audit.json
python -m unittest discover -s tests -p 'test_negative_space_ns18.py'
```

CLI supports plan, preview, verify, rollback. Supply original source and explicit proposal, source hash and request/response external digests; see `python kit/negative_space_ns18_cli.py --help`. Candidate directory is exclusive. Verify/rollback also require externally retained receipt SHA-256. All outputs `authorized:false`; no apply path. The full evidence archive retains exact originals and candidate GLBs, private truth and frozen journals.

## Next NS.19

Dense original-face trim/stitch guard and normal support transfer. Carry over NS.13 protected normal-refresh semantics rather than enabling stale normals; preserve original outside normal/attribute bytes, exact shared cut points and source/seam records. Validate append-only split transfer, cap normals, explicit protected incident faces, texture/UV/color continuity and conservative full-scene clearance on dense synthetic fixtures; only then reassess a private model, read-only first. Maintain honest/missing/shared-false gate, source pin, exact rollback, and no arbitrary Boolean, topology change or automatic acceptance. 10A.1 separate.
