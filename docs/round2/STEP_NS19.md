# NS.19 - Dense protected trim/stitch normal refresh

18 December 2026 · Research prototype. Plan v1.71.

## Result

52 synthetic sources, 66 journals; 16 honest correct unapproved previews, zero honest wrong; 30 guards, 16 overlays, 4 shared-false wrong previews, 36 exact rollbacks. Dense curved synthetic meshes: 547,596 triangles each. 318 refreshed and 550,214 unchanged original normal records across 20 previews; 1,099,536 outside-face normal records exact. 882 affected active vertex normal checks; max independent error 1.67e-06 degrees (carried max 11.65 degrees). No normal-map/tangent rebake, global self-intersection certificate, real depth, authorized edit or renderer runtime change.

## Method

NS.18's bounded non-lattice signed height-graph cut/stitch is reused with its original defaults and unchanged frozen NS.18 replay. NS.19 allows up to 1,000,000 source vertices/faces (local patch ≤512 original faces; ≤4,096 appended vertices; ≤2,048 range rows). Requires static identity indexed single-primitive closed, consistently oriented manifold with valid vertex links, packed exclusive float32 NORMAL, no tangents, customs or normal maps. All geometry and range guards from NS.18 still apply.

Source geometric normals are area-weighted from all incident indexed faces. A touched source normal inconsistent by more than 0.5 degrees, or nonunit beyond 1e-4, refuses. New cut/clone normals and active originals affected by touched faces are recomputed from complete candidate incidence. A changed original normal can be written only if **every incident source face** belongs to the permitted patch; protected faces and the fixed outer loop cannot change. Componentwise differences ≤2e-7 retain the stored normal to avoid insignificant roundoff edits. A remote authored normal is preserved rather than globally rewritten. Unreferenced original vertices retain their original normal, and the original source binary remains the exact prefix, with all nonnormal active original vertex values unchanged. GLB active normal accessor is appended, not edited in place; all original accessors remain. New positions, UVs and colors follow original-edge weights and clone displacement; only NORMAL is recomputed. Scope, protected vertex halo, shared edge ownership, topology, projected disk, swept-prism clearance and two distinct nonparallel range-family requirements remain mandatory.

## Independent assessment

The independent normal oracle sums face cross-products by per-vertex Python fsum over full incidence of saved candidate GLBs. It checks normal-change inventories, outside face normal arrays, parent correspondence, material/UV/color bytes, and both adjacent-face interpolations on each shared cut edge (three samples, five directional lights). Shared-index shading is C0 continuous under that interpolation model; no C1 or photorealistic claim. The carried baseline uses original normals at retained vertices and normalized linear interpolation at new vertices, with identical candidate geometry and five lights. Mean per-preview diffuse intensity MAE on the 16 honest cases: 0.030244 carried versus 2.16e-09 refreshed. Maximum sampled interface intensity jump 0. 4,208 independent honest target probes and 638 per-parent coverage checks across all previews; max honest local height error 2.74e-08. Two curved dense meshes each pass with 16, 16 refreshed original normals.

Two replicas of 26 families include add/cut, slanted/zero edge, intended/hidden cavity, protected, near-cut, scope, thin, obstacle, occlusion, seam, open, authored touched/far, alias/parallel, folded, separated component, dense curved, normal halo boundary, normal map, absent normal. Sources and target truth separately frozen before acquisition. Each request, response and preview frozen; exact external pins required by verify. Intentionally shared-false lineages still cause four wrong *unapproved* previews; a hidden cavity remains invisible to exterior ranges. No physical depth provenance, target shading oracle, generalized Boolean, through-hole operation or apply command. The tests validate a particular geometric-normal convention, not all possible artist-authored normals or roughness/specular lighting.

## Reproduce

From repository root, using requirements-trials.txt and requirements-render.txt:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns19.py'
OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns19_trial --out /tmp/ns19-fresh --seed 1903026 --count 2
# Rescore only with separately retained original pins:
OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns19_trial --out /tmp/ns19-fresh --rescore --expected-pins /path/to/external-pins.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns19_audit --trial /tmp/ns19-fresh --out /tmp/ns19-parent-audit.json
```

[Numeric measurements](../../results/round2/ns19/measurements.json) · [Independent parent audit](../../results/round2/ns19/parent-audit.json). CLI `negative_space_ns19_cli.py` supports plan, preview, verify and rollback only; external source/request/response/receipt pins are mandatory. Never treat a synthetic response as physical evidence.

## Next research gate (proposed NS.20)

Bounded, evidence-gated paired-interface operations for a true through-opening versus a blind pocket: retain the independent silhouette/background, first-visible surface and target-depth constraints; compare both interpretations and refuse if indistinguishable. New topology intent needs explicit checks; do not turn a single dark oval into an automatic hole. 10A.1 remains separate.
