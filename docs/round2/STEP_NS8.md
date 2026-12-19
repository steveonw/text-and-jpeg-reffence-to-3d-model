# NS.8 — Reusable local proposal operations

18 December 2026 | Experimental, synthetic-only voxel grid bridge after NS.7.

This is a scoped bridge from private manual reconstruction experiments to a general agent-callable API. It is **not** a production mesh editor and does not replace NS.5–7 selective review or source-calibration rules. There is no automatic commit command. Source-trust escalation is still required for real measurements, especially additions. No private character models, images, coordinates or findings are in this repository change.

## Operations and input contract

- Accept a Boolean 3D occupied grid (up to 128³ cells), RGB uint8 grid, editable ROI and protected Boolean grid, and 1–32 registered axis-aligned observations.
- Each view specifies ID, declared upstream family, canonical axis (0/1/2), near side (-1/+1), modality (mask or art), 2D uint8 labels (0 unavailable/unknown, 1 background, 2 foreground), optional uint8 RGB and optional Boolean semantic material mask. Rows and columns are the two remaining voxel axes, ascending, in both opposing views. Art masks are conditional; explicit masks require external justification.
- Collapse opposite views to one axis. Conflicting foreground vs background on the same line quarantines that entire ray for geometric proposals. Do not convert unavailable into empty.
- Add candidate: empty, scoped cells intersect a visibly missing foreground ray, have foreground support from at least two nonparallel axes, no disqualifying background, no conflict. Foreground supplies an existence constraint, **not depth**. A comparison margin 1 or 2 can expand foreground, but new background excess vetoes staging.
- Remove candidate: occupied scoped cells on a background ray (mask or conditional art). RGB darkness never counts. Reconcile considers both directions on the immutable base. Semantic-add intersects at least two separately oriented material masks; this is a design cue, never range.
- Color candidate: use current first occupied cell in each view to propose RGB from eligible reference foreground; group duplicate directions within source families; medians only when color spread is at most 45 RGB units. Refuse incompatible appearance. No color or geometry outside scope, no geometry movement in paint mode.
- Reject an entire geometric delta if it newly loses foreground, introduces background excess, changes connected component count (6-neighbor), or touches protected/out-of-scope cells. Coarse guards, not complete topology or depth proof.
- Emit a hash-bound JSON journal including raw trial and staged candidate deltas, scope/packet hash, guard reasons, candidate hash and authorized:false. Preview creates a separate NPZ labeled unapproved, not a production model. Verify recalculates the proposal. Rollback validates and inverts it exactly. Hashes detect changed content against an externally held digest; they do not authenticate provenance.
- A separate mask reviewer ignores art-only or same-lineage reviews, reports background/conflict veto of added cells, background witnesses and conflicts for removals, and foreground loss. It never grants permission, and asks for independently calibrated range or abstention. Declared family metadata itself is not verified.

## Agent CLI

From the kit root, after generating a packet in a fresh directory:

    python kit/negative_space_ns8_cli.py inspect --packet input.npz --out inspection.json
    python kit/negative_space_ns8_cli.py propose --packet input.npz --mode reconcile --out proposal.json
    python kit/negative_space_ns8_cli.py verify --packet input.npz --journal proposal.json
    python kit/negative_space_ns8_cli.py preview --packet input.npz --journal proposal.json --out preview.npz
    python kit/negative_space_ns8_cli.py rollback --packet input.npz --journal proposal.json --preview preview.npz --out reverted.npz
    python kit/negative_space_ns8_cli.py review --packet input.npz --journal proposal.json --external-packet independent.npz --out review.json

Modes: add, remove, reconcile, semantic_add, paint. Use write_packet/read_packet from CLI module to create/validate NPZ manifest. No output overwrites an existing path. Sample deterministic operator uses visible mismatch counts and supplied semantic hints, not fixture identities or answer key. If shape discrepancies exist, reconcile (or semantic_add for missing-only plus two semantic axes); otherwise paint/abstain. It is a **scripted policy, not an AI agent evaluation**.

## Frozen experiment

Public packet generation, prediction and scoring run separately. Scoring CLI verifies separately retained freeze digest, every packet and every journal before opening private scoring arrays. It also verifies rollback. Cohort is synthetic and exact; grids use canonical axis views, no perspective or real calibration, no measured range, no actual agent run or mesh Boolean adapter. Ideal semantic hints and adversarial material-confusion control are intentional; do not claim autonomous reconstruction accuracy.

The 11 families include a perforated solid, comb, arch with backing panel, similarly colored backing through the arch, printed stripe and printed arch (appearance only), invisible internal cavity, conflicting opposed masks, protected missing cells, unavailable axes, and clean control. Semantic module only uses material masks explicitly supplied in packets. Scoring compares added/removed cells with hidden truth, not silhouette fit alone. Testing uses 6 shifted/varied replicas per family. Strict reconciliation, dilation comparator, paint, semantic (where available) and deterministic selector share input packets.

## Results — 66 fresh packets, 282 frozen journals

| Arm | Correct adds | Wrong adds | Correct removes | Wrong removes | Rejected journals |
|---|---:|---:|---:|---:|---:|
| Strict reconciliation | 4,236 | 3,360 | 288 | 0 | 0 |
| Expanded 1-cell comparison | 3,120 | 3,360 | 120 | 0 | 19 |
| Semantic only (18 eligible cases) | 3,120 | 816 | 0 | 0 | 0 |
| Paint only | 0 | 0 | 0 | 0 | 0 |
| Deterministic selection | 4,236 | 816 | 288 | 0 | 0 |

All arms: zero authorized edits, zero protected cell changes, zero out-of-scope changes. Correct and wrong counts are staged proposal cells, not real model modifications. Expanded raw candidates contained 3,768 wrong additions; 19 proposals were rejected, preventing 408 such wrong additions but discarding valid material too. The silhouette guard cannot see the arch opening when the backing covers it.

- Solid restore: 510/510 missing cells recovered; comb: 396/396 missing and 144/144 extra cells corrected. Conflicting opposed masks: 528 editable cells quarantined; 144 unconflicted extra cells removed, all 396 missing cells left unresolved.
- Protected: 210/390 missing cells restored, 180 explicitly protected left unchanged. Unknown axes: 600/600 missing cells left unresolved. Hidden cavities: all 3,072 extra hidden cells left unresolved (identical observable masks).
- Ordinary handle: strict silhouette-only addition proposed all 1,560 correct cells **plus 1,680 wrong cells** in its opening, whereas semantic selection proposed 1,560 correct and zero wrong.
- Misleading-material handle: 1,560 correct cells and **816 wrong cells** survived semantic selection. All six same-colored-backdrop controls had 136 wrong additions. Mask-only external review found zero addition vetoes. A material hint and agreeing silhouettes do not establish behind-surface depth; no policy authorized these repairs.
- Appearance only: visible surface mean RGB absolute error in 0–255 units went 62.42→0 for colored stripe fixtures, 67.01→0 for flat painted arches. No geometry edits. This ideal exact-view fitting is not a real texture estimate; no unseen surface color repair is claimed.
- Clean controls stayed unchanged. Selected false adds decreased 75.7% vs strict with same number of correct additions/removals; **the remaining 816 wrong cells are the decisive reason not to promote automatically.**

Frozen SHA-256: 11e7bb313ff7026e5621c61b8a4076fa616585ef22ce00b50e8f9349b8af68e7

## Next step

Conflict-aware acquisition for added material: propose specific independent calibrated range requests on ambiguous arch/background rays, confirm visible first-hit surface locations without guessing deeper occupancy, handle conflicting or unavailable replies, and leave unresolved deltas uncommitted. Replay NS.7 source-lineage failure controls. Then add a general mesh adapter with exact ROI protection, guarded tessellation and Boolean/topology verification; only after that run an actual independent agent with anonymized packets and a budget. Do not use these grid previews to modify real models.

