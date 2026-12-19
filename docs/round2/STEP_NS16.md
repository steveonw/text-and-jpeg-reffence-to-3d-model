# NS.16 — Evidence-bounded material additions and removals

18 December 2026 | Live plan v1.68 | Exact registered lattice research, unapproved previews only.

NS.15 is a protected, fixed-connectivity single-vertex displacement. NS.16 revisits the NS.10 exact lattice mesh bridge to test operations that can genuinely change a solid's boundary and topology. This is not an arbitrary-triangle Boolean editor or an extension of the NS.15 non-lattice displacement certificate. Those guards remain unchanged.

## Operational contract

- A caller provides a calibrated world-space center, radius (positive, at most two grid pitches), signed mode (add/remove), topology intent, original indexed NPZ mesh, exact NS.8 baseline/ROI/protected packet and NS.10 scalar-pitch grid registration. The brush includes cells whose centers fall inside the world-space sphere. The cell is the indivisible volume here; this is not a continuous geometric sphere Boolean. Radius is measured in model units, not pixels. Raw proposals only include editable cells of the opposite occupancy. Conflicting masks quarantine both signs; known background additionally blocks additions. No shape/texture/biology prior silently supplies occupancy. Scope, brush, scan, source and proposal are pinned.
- All six signed canonical rays through eligible cells are requested from both B and C, counting three NS.9 rig anchors per channel. Maximum 192 attempts per brush; requests refuse if inventory would exceed the cap. Opposite signs share an axis. Use NS.9 declared lineage registry, calibrated integer range offsets, exact-hit and guaranteed-prefix decoding. Request pinned before observing ranges. Source identities must be externally declared and distinct from the initial view lineage.
- **Add** only cells with an exact first hit from a pair of distinct declared lineages on distinct nonparallel axes. **Remove** only cells in guaranteed empty prefixes (including full empty rays) with the same crossed lineage/axis requirement. A possible hit interval does not prove occupancy and protects against removal. Any opposing hit/empty, empty/possible-hit, or initial mask contradiction quarantines the cell. Behind a hit is unknown. Exact ordinal simulation and known lattice occupancy assumption, not metric depth or sensor authentication; a single observed hit is not proof of arbitrary volume.
- NS.10 scan must have all three axis center samples known and in agreement with source packet. Actual mesh preview requires source certified exact unit lattice squares/two triangles, valid oriented manifold. Reuse NS.8 projection, component-count and protected-cell guards; NS.10 changed square halo checks on both adjacent cells, exact patch/retained arrays, topology audit including vertex links, lattice certification, candidate rescan and unchanged ray event sequences outside changed cells. New faces use material -1 and new vertices amber placeholder RGB. No UV, normals, texture, skin, GLB or arbitrary surface surgery.
- Explicit topology intent is separate from sign. Preserve keeps surface component count, solid component count, bounded 6-connected empty components and Euler constant. Handle gain requires Euler -2, handle loss +2; other signatures unchanged. This permits one handle gain/loss on a valid closed oriented lattice boundary (not a complete topological equivalence certificate). A finger bridge removal typically *loses* a handle and opens the gap. True split/merge and cavity creation/sealing are refused. Even confirmed geometry cannot override wrong topology intent or a protected neighbor. The previews are explicitly unapproved; no apply operation. CLI pins original file bytes, request, registry, response and receipt; replays before exact original-byte rollback-to-copy. Hashes are not evidence authenticity.
- Source-only mask comparator is NS.8 staged add/remove restricted to the identical brush footprint plus ROI. Raw brush comparator is hypothetical unreviewed scope-limited operation without mask/range/topology authority. Counts below are not equal sensor budgets: raw/mask use no new range; the new method uses a supplied bounded measurement inventory. Local hints, including location, radius and topology intent, are scripted inputs, not inferred automatically.

## Frozen experiment

Final seed 1603026, two translated/scaled/index/attribute-scrambled variants of 21 families = 42 sources. Signed nub/corner changes, one- and two-cell unwanted bridges, missing bridge, wrong topology intent, single-axis window plug, hidden cavity/fill, thin gap, split/merge, protected neighbor, tight ROI, non-lattice coarse box, genuine ridge, and two-cell additions/removals. Two intended-nub-absence and two intended-bridge pairs have byte-identical meshes, packets, registrations, brushes, proposal digest and requests to their damaged counterparts but different hidden targets. Some deliberately ambiguous initial views contain only opposed x-axis masks; both signed directions count as one. No real sensor or actual AI operator.

Freeze public files and private truth separately, then plan from public input only. Freeze plans before the independent array-slicing simulated first-hit oracle opens truth; freeze responses/registries, then previews. Verify all five file manifests against retained pins, replay all previews, read candidate arrays and exact original-byte rollback-to-copy before scoring any private target. Fault variants include absent replies, uncertain intervals, aliased lineages, conflicting anchors, one false range family and both false families. 42 honest and 18 fault journals = 60. 1,220 honest attempts, max 58 per source (cap 192), failed attempts counted. 39 new tests. 

| Honest arm | Correct added | Correct removed | Wrong added | Wrong removed |
|---|---:|---:|---:|---:|
| Raw bounded brush (hypothetical) | 20 | 20 | 66 | 30 |
| Mask-only NS.8 staged comparator | 10 | 6 | 0 | 0 |
| Range-confirmed hypotheses (before mesh gates) | 18 | 16 | 0 | 0 |
| Final unapproved mesh previews | 10 | 12 | 0 | 0 |

16 honest lattice previews, 26 honest overlays; 22/40 true changed cells previewed, 18 remain. 4,276 retained original source triangles; 124 removed and 116 new diagnostic triangles, original positions/RGB and unchanged face attributes preserved exactly. Six correct topology-changing previews: 2 single-cell bridge cuts, 2 thick two-cell bridge cuts, 2 missing-bridge adds. These Euler changes cannot be realized by NS.15's fixed-connectivity displacements. All remaining ten honest previews preserve topology; no approved edit. Six 2-cell defects (two add, two cut, two bridge cut) recover every target cell.

The four intentional ridge/gap controls and four identical-input intended feature controls remain unchanged under truthful range. Six hidden/insufficient controls (two sealed cavities, two hidden solid fills, two blocked-window plugs observable from only one canonical axis) stay unresolved. Twelve other true cells have conditional range support but are not previewed: two wrong topology-intent, two split, two merge, two protected adjacent, two tight ROI and two non-lattice. The broad raw brush would touch 96 innocent cells. All 60 transactions roll back to exact original NPZ bytes after replay, including overlays. No protected or outside-scope candidate change; no production or character mesh modified.

## Known failure and limits

All single-false, missing, interval, alias and bad-anchor fault variants refuse changes. **Four shared-false previews survive:** two false additions and two false bridge cuts, each one wrong cell. The shared-false channels have distinct declared lineages and compatible calibration but collude on geometry; hashes and topology do not prove truth. All are unapproved. Source-only hints cannot distinguish identical inputs, and exact lattice support cannot justify non-lattice volume occupancy. No mesh editing of Kai, no independent physical sensor, no actual AI operator, no automatic authorization. The data do not establish real-photo performance, arbitrary holes, or robustness to general pose/registration error.

Frozen score SHA-256: d460c4a4d20d26b5da728f219e74d7d16925a1dec73a4d039cf5a82d6439a294.
[Measurements](../../results/round2/ns16/measurements.json).

## Reproduce

From kit root:

    python -m unittest discover -s tests -p test_negative_space_ns16.py
    python kit/negative_space_ns16_trial.py --out ns16-run --seed 1603026 --count 2
    cp ns16-run/pins.json ns16-pins.json
    python kit/negative_space_ns16_trial.py --out ns16-run --rescore --expected-pins ns16-pins.json
    python kit/negative_space_ns16_cli.py --help

For actual independent acquisition the registry and all externally held pins must be established separately; copying the simulation's pins is replay, not source attestation. CLI plan creates brush/request in an exclusive output directory; preview takes pinned reply/registry, verify/rollback require the pinned receipt and same original input. Original NPZ is never overwritten.

## NS.17 gate

Test a *read-only*, bounded non-lattice-to-local-lattice interface at matched sampling scales on curved and slanted indexed meshes, including thin walls/gaps, authored seams and unknown/occluded material. Require stable occupancy across scales, conservative uncertainty bands and exact boundary/source correspondence before attempting any local Boolean patch. If certification is unavailable, emit overlays only. Do not silently voxelize or remesh Kai, relax NS.13–15 clearance/normal safeguards, remove unknown material, or fill an unseen cavity. Evaluate independent sources and orientation limits separately. 10A.1 deformation remains independently queued.
