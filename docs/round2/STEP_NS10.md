# NS.10 — Guarded mesh evidence bridge

18 December 2026 | Plan v1.62 | Actual synthetic triangle meshes; read-only proposals.

NS.9 reviewed proposed occupied cells with first-hit range, not mesh geometry. NS.10 maps canonical rays back to source triangle identities and converts a registered, closed indexed triangle mesh to a conditional center-sampled occupancy grid. It joins the existing NS.8 frozen local proposal and NS.9 range review to a mesh preview, while protecting exact unaffected arrays. **No source edits, real-model repair, Boolean on arbitrary triangles, actual agent trial or automatic authorization.** Kai is unchanged.

## Input / mapping contract

- Lossless array format: NPZ positions float64 (N,3), faces int64 (M,3), per-vertex RGB uint8 (N,3), per-face material int32 (M), max 100,000 vertices and triangles. A restricted positive-index triangulated OBJ (optional vertex RGB) is supported for read-only inspection; unsupported normals, UVs, material directives, negative indices, polygons and other directives are rejected, not silently discarded. No GLB scene import/export, skinning, texture, UV, normals, smoothing groups or custom attribute transfer. The original physical frame and coordinate registration must be given explicitly: origin, scalar positive pitch, integer shape up to 64 per axis. Coordinates are grid units after subtracting origin and dividing by pitch; pixel rays pass through the centers of the two remaining axes in ascending order, with near -1/+1. Positions must lie within registered bounds. No perspective or registration inference.
- Audit source edges (two oppositely directed incident faces), duplicates, zero area, winding and vertex links (single connected cycle). Report Euler characteristic and referenced connectivity. Reject open, nonmanifold, degenerate or inconsistently oriented meshes. This is not a global arbitrary-triangle self-intersection test.
- Independently intersect every canonical axis ray with indexed triangles using projected barycentric intersections; retain sorted depths, sign and all participating original face IDs. Coincident seam hits only coalesce when their orientations agree and they share a source vertex. Coplanar/grazing, conflicting, nonadjacent coincident or nonalternating crossing rays abstain. Centers lying on the surface are unknown. Interior uses crossing parity. All three axes must be known and agree before marking a grid center occupied/empty. Unknown is a separate map, not empty. A bind refuses any unknown grid cell or shape mismatch. This conservative gate can block valid meshes and thin features; the scan result is sampled occupancy, not a physical occupancy certificate. It does not infer an image mask or depth truth.
- Bind the scanned grid to caller-supplied NS.8 reference-view masks, RGB grid, ROI and protected mask; the RGB grid is supplied separately, not a texture transfer. The preview re-computes scan and demands exact known occupancy agreement with the frozen packet. Source, grid registration, packet, journal, optional independent range request/response/registry and separate mask review are bound to a receipt. Trace supports original triangle ID inspection from either near direction, reporting ordered intersections, first hit and per-center state.

## Read-only candidate policy

- Only NS.9 conditionally **supported** additions (recomputed from the request, reply and independently pinned registry) and NS.8 explicit independent background removal witnesses can enter a mesh candidate. Mask-only foreground cannot approve additions; original/external conflicts quarantine, and positive range versus external empty is a conflict. Unknown, vetoed, unreviewed and other unresolved geometry stays as evidence overlays; paint is counted but not mapped to a mesh. No new brush cells. The optional external mask family is still a declared lineage; source truth/authenticity is not established.
- Actual local replacement mesh is permitted **only** after lattice certification: every input boundary face is a unit grid square tiled by exactly two outward triangles sharing its diagonal, all occupied-neighbor transitions equal the source grid's boundary, all vertex positions are distinct lattice corners to numerical tolerance 1e-8 grid units, and source topology passes. Arbitrary triangulated boxes, slanted or curved meshes may be inspected but receive only overlays; no tessellation approximation is silently substituted.
- Form the proposed occupied grid using reviewed supported additions and witnessed removals. Recheck NS.8 component count and projection/scope guards. Derive the exact changed squares; every adjacent cell on both sides of every changed square must be inside editable ROI and not protected. This includes faces that would disappear when adding material adjacent to an uneditable occupied cell. Require a scope halo; do not enlarge it automatically. Reject boundary changes outside grid.
- Retain every unchanged source triangle, original vertex index, original position and vertex RGB, and unchanged face material exactly. Original vertices retained even if unused after patch; retained face order maintained with explicit candidate-to-source face-parent IDs (new faces parent -1). New faces and vertices are diagnostic placeholders (material -1, RGB amber for new vertices); no inferred appearance. Audit reconstructed closed manifold, validate lattice boundary, rescan actual candidate, demand no unknown and exact intended center occupancy, compare depths/orientation on all rays not passing through a delta cell. Report topology and Euler; genus change is not by itself forbidden, since reopening a hole can legitimately change topology. Component-count guard remains conservative. No production mesh overwrite, apply command, or implicit permission.
- Candidate NPZ is explicitly marked as unapproved, linked to frozen receipt; the OBJ is a visualization-only, lossy attribute subset, never a source replacement. Verification recomputes the complete preview, verifies NPZ and exact generated display OBJ, and rollback-to-copy recovers exact original arrays. Exclusive-create outputs; rejected candidates emit receipt/overlay only. Hashes detect changed content relative to an externally retained digest; no authentication of physical inputs. A valid manifold with identical supplied observations can still be the wrong object.

## CLI (run from kit root)

    python kit/negative_space_ns10_cli.py audit --mesh mesh.npz --out audit.json
    python kit/negative_space_ns10_cli.py scan --mesh mesh.npz --spec grid.json --out scan-dir
    python kit/negative_space_ns10_cli.py trace --mesh mesh.npz --spec grid.json --axis 0 --near -1 --u 7 --v 7 --out ray.json
    python kit/negative_space_ns10_cli.py bind --mesh mesh.npz --spec grid.json --template reference-packet.npz --out bound-dir
    python kit/negative_space_ns8_cli.py propose --packet bound-dir/packet.npz --mode reconcile --out proposal.json
    python kit/negative_space_ns10_cli.py preview --mesh mesh.npz --spec grid.json --packet bound-dir/packet.npz --journal proposal.json --request request.json --response response.json --registry registry.json --expected-registry <pinned-registry-digest> --external-mask independent.npz --out preview-dir

Range arguments are all-or-none. Generate NS.9 requests/reviews using the existing interface; without range, additions stay unresolved. Without independent mask, removals stay unresolved. Use verify/rollback with same input arguments and --preview-dir instead of --out (rollback requires separate --out original-copy.npz). The lossless candidate has a distinct schema marker, intentionally rejected as an ordinary input. The diagnostic viewer (Library) is a separate offline visual inspector, not a renderer or editor.

## Frozen experiment

Development seed 1401 checked ten fixture families before adding a deliberate false-feature stress control. Final seed 9302026, three randomized translated/scaled/index-permuted and per-attribute variants of 11 families = 33 inputs: exact nub, finger bridge, mixed edit, protected neighbor, tight ROI, coarse non-lattice box, silhouette-hidden pocket, ordinary handle, misleading same-color handle, false nub, clean. All are actual triangle meshes, not just occupancy arrays; source geometry and true volume are synthetic. Baseline mesh, reference input and private truth are separate. Freeze public mesh-bound packet, NS.8 journal and NS.9 request before simulation; freeze range replies and mask/registry digest before preview; freeze previews before scoring; scorer verifies and reruns every preview and rollback, compares original lattice/coarse-box ray events to independent analytic transitions, and only then opens the hidden answer key. 54 journals include 33 honest and 21 deliberately manipulated/unavailable variants. Shared false-nub controls assume all source appearance/masks and both ranges agree on a nonexistent protrusion; truthful external mask control is included. No claim of autonomous AI or real measurement.

## Findings

| Honest cohort | Result |
|---|---:|
| Source triangle meshes | 33 |
| Frozen mesh previews | 9 |
| Overlay-only results | 24 |
| Independently checked source rays | 34,848 |
| Correct proposed additions, removals | 1,575 / 12 |
| Wrong proposed additions, removals | 411 / 0 |
| Correct additions and removals in previews | 6 / 12 |
| Wrong additions and removals in previews | 0 / 0 |
| Retained source triangles in accepted preview meshes | 6,468 |
| Removed source triangles / new triangles | 84 / 108 |
| Changed protected or out-of-scope cells | 0 / 0 |

All 54 journals (including fault controls) have authorized:false, zero outside/protected cell deltas and exact rollback. Nine honest mesh previews recover the entire intended local nub, bridge and mixed repair (three each); a confirmed added cell at a protected neighbor and tight ROI is blocked, three each, even though the edited cell itself is unprotected. Three coarse cubes receive conditional support but are non-lattice and overlay-only. Three clean controls and three hidden pockets make no geometry proposal; three false nubs with truthful review remain overlay-only. All six ordinary/misleading handle controls remain overlays: an isolated first-hit subset cannot justify full arch geometry and hits scope/component rules. Honest range evidence supports 285 true cells in total but only six reach valid local addition previews; 270 are from handles, and 9 are blocked by protected/tight/non-lattice limits. That is intentional conservatism, not a general mesh repair success rate. Of 411 wrong proposed additions, 48 vetoed, 3 conflict, 360 unresolved, zero honest supported. 1,572 true missing/excess cells remain after honest previews.

### Deliberate failure, not a safety proof

All three false nubs with truthful independent masks remain unmodified even when both simulated range sources lie. But with **all** source observations, external masks and both range channels sharing the false nub (declared families still distinct), all three structurally valid previews contain one incorrect added cell each; all have authorized:false. This demonstrates topology, exact attribute preservation and range agreement are insufficient for truth when source provenance is wrong. The three misleading-handle shared-range cases similarly carry 24 falsely supported overlay cells, but no candidate passes the local scope/component guards. Dishonest anchors can veto correct cells. Six unavailable-reference controls produce no geometry previews. The tool must not apply results automatically.

### Resolution and general-triangle inspection

Six two-box scans (gaps 0.25, 0.40, 0.60 world units at pitch 1.0 and 0.25) plus three independently analytically scored rotated boxes (17, 31, 45 degrees) have zero incorrectly classified **known** center cells. At pitch 1.0 a physical 0.25 gap merges two disconnected source mesh components into one sampled grid component, despite zero point-classification errors. Pitch 0.25 recovers two grid components. At gap 0.40 / pitch 1.0 the surface intersects centers, leaving 156 unknown cells; this grid cannot bind. Fine sampling has no unknowns on those controls. Connectivity of the known occupied subset is not a claim about unknown space. Rotated triangles are inspection only, not certified lattice preview surfaces.

Frozen SHA-256:
- Bound NS.8 proposals / NS.9 requests: 123931ece2816189e96bd558d23e59a88d0bf63d4180e9afcf044e546a6cc405
- Simulated replies: 3f4e189f86ba076d47bc72c7117b5c23ae40bcb290b07d505798f7bd0476f3c5
- Mesh previews: 71403892199a825a9e9e3ab0c3a4865bc5b3e2ab881db2c7eea47b76d554aace

## Next — NS.11

Implement a lossless, read-only GLB/OBJ scene adapter with explicit instance transforms, original primitive/triangle/vertex/attribute mapping, validated unit/axis alignment and separate texture/normal/skin handling; do not silently flatten or alter source assets. Run read-only inspection on Kai with the saved references, including resolution and mesh topology diagnostics. Then design localized non-lattice surface preview with seam/attribute preservation and global self-intersection checks before any actual independent agent repair trial. Keep the known shared-source corruption counterexample as a regression. No source model editing or production promotion.

## Verification receipts

Fresh preview and score replay reproduced the complete score report byte for byte, including the exact display OBJ verification gate. Score SHA-256: 9257594db5a7a327cc80d062f7447691f0f12a4ce884a217791777e8b56c2266. Resolution report SHA-256: 2ecb1e2c1a128372227e7dd1b5238c33fec89ff831fe27a248d3c286c3365a8c. The Library inspector has seven actual synthetic mesh fixtures, source/candidate orbit, wireframe/evidence toggles, ray coordinates and original triangle IDs. JavaScript syntax, interaction handlers and actual canvas raster tested in a mocked DOM at two canvas sizes. The local Chromium executable was unavailable, so a real-browser/viewport layout check was not completed. The screenshot board uses scored sections, not inferred appearance.

Final regression: all 726 kit tests passed (37 new). The 54-case review score report replayed exactly after adding the display-OBJ integrity check.
