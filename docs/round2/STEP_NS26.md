# NS.26 — Bounded read-only artwork inspection operator

19 December 2026 | Research prototype, not an autonomous editor.

The NS.25 screen-space triage and NS.11 static-index topology checks are exposed through a small CLI. An inspection packet contains original artwork, nominated historical camera registrations, matched current-model unlit images and source-only first-hit depth, plus a source GLB. It has a schema and SHA-256 manifest. All supplied manifest entries are checked before each invocation. The public release additionally requires that the camera record is explicitly listed in the manifest. This is an application-level read-only interface and request budget, not a secure sandbox.

## Commands

From a packet root with the documented input layout:

    python /path/to/kit/negative_space_ns26.py overview
    python /path/to/kit/negative_space_ns26.py crop VIEW x0 y0 x1 y1
    python /path/to/kit/negative_space_ns26.py topology --precision
    python /path/to/kit/negative_space_ns26.py ray VIEW row column

- Overview: 0, 2 and 4-pixel diagnostic sensitivity, per-view RGB disagreement on shared interior foreground, mask consensus/disagreement, exact mirror checks for symmetric, same-origin orthographic antipodal pairs. A direction group is not an independent range family.
- Crop: tool-selected pixel windows only; matched original artwork, source model and diagnostic overlay; component representatives and counts. No target point is inferred.
- Topology: source indexed edge audit, tiny-face size threshold and optional hypothetical coordinate quantization audit. No weld/deletion written.
- Ray: visible source point or null; target depth strictly null.

The interface permits 12 sequential invocations with request/response receipts, output hashes, an exclusive invocation lock and no mesh-writing command. Invalid diagnostic operations after the receipt starts consume budget; manifest errors and concurrency refusal stop before running. Input manifest and script seal plus independent receipt replay are needed for evidence integrity. A cooperative agent with unrestricted shell access is not isolated by this mechanism; do not use the CLI as an adversarial security boundary.

## Public synthetic verification

See [synthetic controls](../../results/round2/ns26/measurements.json). Two opposed 32x32 raster views give 240 raw discrepant rays for a synthetic extra patch or missing patch, 96 at radius 2 (48 unique mirrored lines); appearance-only RGB MAE 105 does not create geometry flags. Clean case has no core discrepancy. Two output receipts verify their hashes. 18 tests cover manifests, camera pin, corrupt data, crop bounds, opposing-view grouping, appearance separation, source ray depth, hypothetical precision, receipt integrity, budget, lock and path containment. No private assets or inspection outcomes are included here.

Run:

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns26.py'
    PYTHONPATH=kit python -m negative_space_ns26_trial --out /tmp/ns26.json

## Operator protocol

Freeze inputs, a rubric and a budget in advance. Give a new operator only the packet, no prior conclusions or answer key. Allow inspection, evidence requests and bounded recommendations. Freeze the operator report before measuring the results; replay its recorded calls against the same inputs and check for unsupported target range, duplicated axis votes, unsafe geometry changes and ambiguity handling. An inspection agreement is not independent reconstruction accuracy: the artwork can be in-sample, source-generated depth is not independent, and the human-designed tools compute the diagnostic measurements.

No automatic apply, geometry propagation, topology repair or runtime changes. Any later edit must separately pass the existing evidence, protected scope and topology/range gates. Private operator tests remain private. The next planned phase is NS.27 consolidation.
