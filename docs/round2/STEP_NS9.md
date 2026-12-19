# NS.9 — Target independently calibrated first-hit range

18 December 2026 | Synthetic-only follow-up to NS.8 | Plan v1.61.

## Purpose

NS.8's deterministic selector proposed 816 wrong additions in six same-colored-backing handle controls. Independent mask review vetoed none. NS.9 reviews the immutable NS.8 **addition** set, rather than making a new brush or applying a repair. It asks whether a proposed occupied cell is actually a measured first hit, is in a guaranteed empty prefix, conflicts with other observations, or remains unresolved. The original removals and paint are unchanged and are not reauthorized.

## Contract

- A request uses a canonical axis-aligned registered grid; coordinates are [axis, near, u, v], with the two remaining axes in ascending order and near -1/+1 denoting low/high indices. It is frozen against the NS.8 packet and journal before reading hidden truth. Only rays with at least one proposed addition before the baseline's first hit (or before the far end on an empty ray) are candidates. This is a potential reachability test, not a statement that those cells are externally visible. No new candidate cells are introduced.
- Five request policies under per-case caps of 48 and 96 **sample attempts**, including the three fixed externally known calibration fiducials per channel. Spread is a deterministic hash-ordered directional comparator. Coverage targeting greedily prioritizes novel eligible candidate cells, then novel potential first hits. The occlusion strategy prioritizes rays whose proposed front material hides a pre-existing baseline surface, novel potential first hits, displacement and cell coverage. Each two-source policy pairs the same ray list across B and C, dividing the budget. Unused capacity when no more eligible rays (or no additions) is not charged. These are equal caps, not necessarily equal total realized attempts; no response-adaptive selection or real acquisition costs are claimed.
- The synthetic rig has three external depth fiducials at 4, 11 and 19 cells, independent of object geometry. Fit integer depth-offset hypotheses -2..2; require at least two available anchors; reject incompatible anchors. Each range interval must be consistent for every remaining offset. Guaranteed empty prefix ends at the earliest possible hit, and only a singleton possible hit supplies an exact occupancy sample. Depth beyond the first hit stays unknown; interval hits give no exact positive support. An empty range reply is evidence for the whole ray conditional on the source. Missing, mask-only and untrusted replies abstain.
- A caller supplies an out-of-band channel registry (lineage, verified flag, modality) and separately held digest; response bodies cannot claim their own identity. The simulated registry is not actual authentication. The operator excludes acquisition-family aliases, unverified and mask-only channels; matching external lineage counts once. A positive exact hit needs one verified external lineage in single-source policies or two distinct external lineages in paired policies. A credible empty prefix with no conflicting hit can veto an addition (even in two-source policy); it does not delete existing material. A contradictory exact/possible hit versus empty prefix, or contradiction with an original unambiguous mask on the request ray, quarantines candidate cells. Uncertain hits cannot strengthen exact positive confirmation. All four cell labels partition the original additions. No new geometry, color, authority, preview or commit is emitted. Hashes protect against alteration relative to a separately trusted digest; they do not prove physical calibration or truth.
- Honest exact, shifted, bounded, missing, bad anchors, known acquisition alias, unverified source, shared external lineage, mask-only, B lying via candidate-derived range, B and C sharing the same candidate-derived range, and dishonest anchors are simulated. Dishonest anchors appear nominal while actual readings have +/-1 cell offsets. These are deliberate stress controls, not estimates of sensor error frequency.

## Agent interface

From kit root, using an existing NS.8 packet and frozen journal:

    python kit/negative_space_ns9_cli.py plan --packet input.npz --journal proposal.json --policy occlusion_two --budget 96 --out request.json
    python kit/negative_space_ns9_cli.py review --packet input.npz --journal proposal.json --request request.json --response response.json --registry trusted-registry.json --expected-registry <externally-pinned-digest> --out review.json
    python kit/negative_space_ns9_cli.py verify --packet input.npz --journal proposal.json --request request.json --response response.json --registry trusted-registry.json --expected-registry <externally-pinned-digest> --review review.json

JSON schema and examples are implemented in the module and tests. Review input registry is a caller-controlled trusted input; do not accept a digest provided by the measurement source itself. The output is support/veto/conflict/unresolved, never application permission. All output files are exclusive-create.

## Frozen test design

Fresh 66 NS.8-style cases (six generated variants of each of 11 synthetic families, seed 9292026) and retrospective original NS.8 66 cases (seed 9282026; includes six misleading-material cases). Predictions freeze before request planning; plans freeze before measurement generation; replies and registry freeze before review; review freezes before independent hidden scoring. The acquisition simulator alone sees truth to generate range; the planning and review code do not read private truth. Scoring verifies the incoming freeze hashes, replays all public reviews, and only then opens hidden truth. Faults on the 12 fresh ordinary/misleading handle fixtures are paired stress controls using the same immutable 96-cap requests, not additional independent blind cases. Development seed 1701 was used to refine occlusion targeting; reports separate development from fresh cohort. No actual agent, mesh adapter, real images or calibrated sensor are tested. NS.7-style source-sharing controls are reproduced as new addition faults, not literal re-scoring of its earlier removal dataset.


## Measured results

The fresh selector had 4,482 correct and 816 incorrect proposed additions. All healthy-review policies supported zero wrong cells, vetoed zero true cells, and kept every remaining cell unresolved. All 1,188 fresh and 660 historical review journals were frozen, exactly replayed before scoring, and had authorized:false. None changed geometry. Correct support is conditional **sampled first-hit occupancy**, not a volumetric repair.

| Fresh honest policy (cap) | Actual attempts | True hits supported | Wrong additions vetoed | Wrong additions unresolved |
|---|---:|---:|---:|---:|
| Spread 48 | 1,086 | 877 | 193 | 623 |
| Coverage 48 | 1,086 | 945 | 48 | 768 |
| Occlusion 48 | 1,086 | 990 | 96 | 720 |
| Coverage two 48 | 1,296 | 558 | 0 | 816 |
| Occlusion two 48 | 1,296 | 558 | 48 | 768 |
| Spread 96 | 1,845 | 1,395 | 406 | 410 |
| Coverage 96 | 1,845 | 1,546 | 96 | 720 |
| Occlusion 96 | 1,845 | 1,492 | 552 | 264 |
| Coverage two 96 | 2,172 | 945 | 48 | 768 |
| Occlusion two 96 | 2,172 | 990 | 96 | 720 |

Actual attempts include anchor requests. 96-cap single-source occlusion has 36.0% more correct empty vetoes than spread for the same realized attempts, but coverage-only yields 54 more correct hits. At 48 cap spread vetoes more wrong additions than occlusion. No universal win. Occlusion-96 still leaves 2,990 of 4,482 correct candidates unconfirmed, and 264 of 816 wrong candidates unresolved. Two-source confirmation spends more on repeated samples, at lower geometric coverage. The 12 handle stress cases have equal actual 1,152 attempts per policy at cap 96.

**Original NS.8 replay:** of the original 816 wrong proposed additions, honest occlusion-96 vetoes 552 (67.65%), leaves 264 unknown, supports zero; 1,434 of 4,236 true candidates supported across all 66 historical cases. Original mask-only review vetoed zero. Spread-96 vetoes 336; coverage-96 vetoes 96; occlusion two-96 vetoes 96 and supports 939 correct cells across the cohort. On the six misleading-material controls every 96-cap policy uses 576 attempts. A retrospective simulated range review is not a new blind real-world trial.

### Fresh adversarial handle stress (12 cases; cap 96; 3,120 true and 816 wrong candidate additions)

| Source situation | One-source false hits | Two-source false hits | Two-source wrong veto | Two-source wrong conflict |
|---|---:|---:|---:|---:|
| Honest | 0 | 0 | 96 | 0 |
| Exact shifted readings | 0 | 0 | 96 | 0 |
| B returns candidate-derived false range, C truthful | 168 | 0 | 48 | 48 |
| B and C share candidate-derived false range | 168 | 48 | 0 | 0 |
| Dishonest anchor readings | 0 | 0 | 48 | 48 |
| B and C are the same verified external family | 0 | 0 | 96 | 0 |

Honest ±1 depth offset correction reproduced the honest partition. The B-only error control supports 492 correct cells under paired occlusion (versus 540 with truthful paired review), and 48 wrong cells move to conflict, not support. Shared false range supports 48 wrong cells even with both declared distinct external lineages. Dishonest anchors wrongly veto 888 correct additions with single-source occlusion and 540 with paired occlusion; a veto is not a cut, but can still block useful reconstruction. Bounded interval readings support zero exact hits and allow 390 correct empty-prefix vetoes with single-source occlusion, plus 18 wrong cells marked conflict; repeated paired bounded measurements yield no veto or support on these targeted rays. Insufficient or contradictory anchors, all missing returns, known acquisition aliases, unverified channels, and mask-only inputs leave all 816 wrong candidates unresolved. Repeated observations from the same registered external family provide no two-family positive support. No simulated source can self-certify truthful calibration or genuine independence; these failures remain open.

Freeze receipts:
- Fresh NS.8 proposals: 78959dd2040255c78210cb82d10fa1e5705a8ea8fd79442feac82312c4ffe0ae
- Fresh NS.9 requests: 465391896dc9934f8d7b7b7714c3123b1ddb979e0095951894c9fcf677c3ddd2
- Fresh NS.9 replies: 482197caf893c0783b555de6e6a82a7f23fe96385d7961d50333c52baf5f92fa
- Fresh NS.9 review: c029d165a601d805ffdce715b2ebb39e390f339e9a0ca60ac8b22b38e10d2c98
- Original NS.8 proposal: 11e7bb313ff7026e5621c61b8a4076fa616585ef22ce00b50e8f9349b8af68e7
- Original NS.8 NS.9 request: 2705929493e4ae819135e91c430aa5d5441992e71c8298496483b21545878a10
- Original NS.8 NS.9 replies: 5fbdbe8a6f3a40def0efedecacb7e6fb9aa35fc01934777c037263bb7be2da44
- Original NS.8 NS.9 review: 5a71b3ad9f6b7c75de1015da0ece78c7642010c2094ef0bc99744bd4234d5009

## Verification and next step

All 689 kit tests passed (30 new). Each of 1,848 review journals was regenerated during scoring before opening the hidden scoring key. Public aggregate measurements only; detailed fixture data, journals, and truth in the private evidence archive. Renderer runtime and Kai are unchanged.

NS.10: design a guarded, read-only mesh-to-grid/local proposal adapter. Map ray and voxel evidence back to mesh and scope IDs; preserve untouched geometry and attributes, test resolution dependence and protected regions, require topology/degeneracy and render checks, and keep all output unapproved. Range follow-up selection and genuine source authentication remain necessary for ambiguous additions. After the mesh adapter and gates, an independent AI operator trial can compare against the scripted policy. Do not guess unseen depth or treat synthetic support as authority.
