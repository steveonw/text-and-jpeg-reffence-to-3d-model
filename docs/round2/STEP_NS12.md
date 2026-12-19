# NS.12 — Guarded non-lattice triangle scale-brush previews

18 December 2026 | Plan v1.64 | Proposal-only; no production edits or renderer change.

NS.11 supplied original triangle identity and registered read-only GLB inspection. NS.12 introduces a conservative local surface displacement preview on ordinary non-lattice indexed triangles. The user supplies a physical model-unit brush center/radius, a right-handed frame, maximum displacement, fixed patch face IDs, requested interior vertex IDs and signed displacements. Linear radial falloff bounds displacement magnitude; not an automatic local-shape solver. Raising and lowering surface vertices adds/removes local volume only on this height-graph patch; it does not add/delete mesh faces or solve holes, handles, thin bridges, cavities or arbitrary Booleans. NS.10 still handles certified lattice topology changes separately.

## Guarded geometry and appearance

- Static NS.11 GLB, one scene/node/mesh/primitive, identity transform (geometry itself may be arbitrarily oriented), closed consistently oriented indexed source with raw vertex links, at most 20,000 vertices/faces; no active skin, animation, morph, external resources, extensions, alpha material. Dedicated packed float32 POSITION bufferView, no aliased accessor/image/overlapping bufferView. Candidate-marked GLB refused as new source. Other original attributes are not changed.
- Patch max 512 triangles. Oriented convex-projected disk: one closed boundary loop, connected faces, Euler 1, manifold edge/vertex links, strictly positive projected triangle area, no duplicate projected vertices, convex boundary checked against hull/area, vertices strictly interior with numeric margin. Fixed boundary. Only requested interior vertices can move along the frame's positive/negative height direction; every incident face must belong to patch and not be protected. Max 128 moved vertices, bounded physical brush radius/falloff and displacement, actual float32 preview positions rechecked including projection drift and sign.
- Conservative swept-prism clearance for every nonpatch face: separated outside the open convex footprint, or wholly above/below swept heights; tightly constrained boundary-aligned neighbors tolerated only when near-boundary vertices are fixed or outside swept height range. Too-close unrelated surfaces refuse. Local candidate must pass patch certificate again and affected triangle geometric normal direction may not rotate >60 degrees. Finite floating tolerances, not exact geometric predicates, global self-intersection certification or proof of source correctness. Abstention on nonconvex/overlapping, overhang/prism-near, seam/unsafe topology is intentional.
- All triangle indices, unchanged positions, raw RGB, UV, normal/tangent, material and embedded image BIN bytes retained. Only moved float32 POSITION rows differ in candidate BIN; JSON reserialized, POSITION min/max updated and explicit root ns12_preview marker (authorized=false) appended. Normals/tangents are **not recomputed**; old shading data may be stale on changed faces or adjacent vertices, so the result is a diagnostic preview, not appearance-ready delivery. No texture resampling. Synthetic fixtures use explicit attribute values (including placeholder normal vectors), not a realistic appearance validation. Preserve unaffected data exactly; no write-back.

## Independent evidence protocol

Two declared independent source families and two nonopposite directions (absolute dot <0.95, both facing patch). Every changed vertex and every incident face centroid receives two continuous orthographic model line samples. Candidate point must be visible as first hit within EPS=2e-6 model units, old/new predicted ranges differ by >4 EPS; grazing/edge-on uncertainty or occlusion blocks the transaction. One family cannot be counted twice. Source/registration/request must be supplied, not inferred. Actual range replies must be finite with uncertainty <=EPS, match candidate and disagree with baseline at **all** samples; one unresolved reply blocks a preview. No automatic authorization or acquisition. Two distinct declared labels are not authenticated physical independence. The model range calculation is two-sided geometric intersection, not materials/depth sensing; reference RGB alone cannot satisfy this protocol.

Request hashes pin the source and proposal and exact ordered samples; freeze replies before preview, external digest required. Verify rebuilds request, candidate, receipt and exact candidate bytes; changed prediction/reply/GLB/receipt fails. Rollback writes an exact original-byte copy only after verification and never overwrites a file. No apply command. CLI outputs exclusively create.

    python kit/negative_space_ns12_cli.py request --mesh source.glb --proposal proposal.json --out request.json
    python kit/negative_space_ns12_cli.py preview --mesh source.glb --proposal proposal.json --request request.json --response response.json --expected-request REQUEST_DIGEST --expected-response RESPONSE_DIGEST --preview-dir unapproved-preview
    # verify: same arguments, command verify; rollback: same arguments + --out original-copy.glb

Proposal example: see synthetic public packets generated by trial. Response schema ns12-range-response-v1 with request_sha256 and ordered rows {index, family, range, uncertainty}; null range means unavailable. Digest means SHA256 of canonical JSON (sorted keys, compact separators, UTF-8), not newline-terminated file bytes. Preserve expected hashes outside the preview bundle. Synthetic simulator independent Moller-Trumbore intersections of withheld triangle truth, not actual sensors or a blind AI operator. Scripted proposal quality is not tested; only bounded preview/verification.

## Frozen experiment

Seed 1202026; four randomized variants of 14 families (56 source GLBs, 80 journals). Curved/nonuniform grids, rotated and slanted source positions; closed slabs with internal convex patch. Families: raise, lower, mixed, protected neighbor, fixed boundary, too-large displacement, repeated family, parallel directions, incorrect protrusion, nearby obstacle, missing range, slanted patch, brush radius violation, nonconvex patch. Separate public source/proposal and synthetic truth manifests; predictions frozen before simulator opens truth, responses frozen before preview, previews frozen before scoring. Rescore verifies each request, candidate and exact rollback before grading using truth.

- With honest ranges: 16 preview surfaces, 12 correctly raised vertices and 8 correctly lowered vertices, zero wrong moved vertices, 1,400 untouched triangles and 780 unchanged vertices retained. Maximum moved-vertex distance to truth 2.98e-8 model units (float32 rounding). All original indices and non-POSITION attribute/image bytes unchanged.
- 32 guard refusals (4 each: protected adjacent face, fixed boundary, displacement budget, repeated family, parallel directions, nearby swept obstacle, scale radius/falloff, nonconvex projection).
- 28 overlay-only journals: wrong proposal under truthful/one truthful source; missing range; dishonest veto. 4 deliberately false previews survive when both declared sources fabricate matching range; four wrong raised vertices (max error 0.09834 model units). No source changes or authorization; ordinary geometry correctness is not evidence authenticity.
- All 818 kit regression tests passed (43 new). 888 requested samples across reviewed journals; 48 full preview/overlay transactions verified and exact rollback; 32 guarded requests replayed. All 20 preview BINs differ only in intended POSITION rows. Frozen score replay matches byte-for-byte.

Reproduce (new output directory):

    python -m unittest discover -s tests -p test_negative_space_ns12.py
    python kit/negative_space_ns12_trial.py --seed 1202026 --cases 4 --out ns12-fresh
    python kit/negative_space_ns12_trial.py --out ns12-fresh --rescore

Public aggregate: results/round2/ns12/measurements.json. Full evidence is retained privately, including synthetic answer keys and deliberate false previews.

## Next NS.13

Scale the preview interface to a protected local regional adapter on a private high-density static mesh. Address cached scene primitives and source normal/tangent regeneration with exact outside-seam protection, and require genuine external range or explicitly abstain when only illustrations exist. Run read-only eligibility probes on Kai before candidate generation. General connectivity-changing repair, a private production edit, actual AI operator trial, and source authentication remain later gates. 10A.1 remains separate.
