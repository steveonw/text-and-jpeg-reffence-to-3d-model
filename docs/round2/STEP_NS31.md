# NS.31 — Independently recovered normals and relative curvature

Status: opt-in, read-only synthetic research. No material or geometry authorization. No Kai edit, production default change, or renderer runtime modification.

## Inverse problem

The packet supplies a regular 33×33 registered orthographic grid of eight linear scalar radiance observations, known directional lights, validated visibility masks, grid spacing, and a separately declared sparse simulated range channel. It does NOT supply source normals, target normals, target geometry, intrinsic albedo or case identity. For direct, unoccluded Lambert response,

    I = ambient * rho + diffuse * dot(L, g),  g = rho * n.

Fit an independent intercept and scaled normal g with least squares. Require six distinct directions and minimum singular value 0.12 for [1, diffuse*L], max residual 0.008, intercept consistency with ambient*rho within 0.008, physical albedo, front-facing normal and positive incidence. Missing, uncertified, ill-conditioned and inconsistent samples abstain. A normal estimate is an optical shading-normal hypothesis, not a measured physical normal.

For a *complete* valid field, derive slopes -nx/nz and -ny/nz; integrate trapezoidal edge differences via sparse least squares with a gauge constraint. Require cell curl RMS <= 0.10 and edge gradient residual RMS <= 0.025. No fill of unavailable anchors; a single incomplete field withholds patch depth. Subtract rim mean (relative gauge), fit a rim plane and label relief above/below that plane with a 0.035 threshold. Sparse distributed range samples are checked against relative predicted height after removing additive offset, not used to fit normals/height. Agreement is non-authoritative, and conflict is explicit. No renderer action, mesh changes or automatic promotion.

## Frozen fresh experiment

20 families × 4 repetitions = 80 scenes, 160 equal-cost arms: moving camera/fixed light vs fixed camera/eight varied known lights. Three separately held-out light directions for common visible accepted-anchor optical scoring. Analytic compact smooth heightfield bumps/dents (including thin relief, paint stripes, mixed signs), plane, sphere ray shadow, explicitly modeled glossy half-vector lobe, missing observations, rotational nonintegrable shading gradients, normal-mapped flat twins, depth-offset ambiguity, equal-elevation and bad-calibration conditions. The simulator has exact orthographic correspondence except the explicit registration shift. A normal-map twin uses an artificial shading normal field, not microgeometry or a full texture renderer. Linear grayscale radiometric point samples, no JPEG or real camera validation.

| Outcome (independent light arm) | Cases |
|---|---:|
| Correct relative relief (16 bumps, 8 dents, 4 mixed, 12 flat/tilted) | 40 |
| Missing/ill-conditioned/uncertified/inconsistent normal field; no depth | 24 |
| Complete but nonintegrable; no depth | 8 |
| False bump hypothesis: optical normal-map twins (honest range conflict) | 4 |
| False bump hypothesis: optical normal-map twins (corrupt range agrees) | 4 |

Fixed-light arm recovered zero normals (correct lighting rank abstention). For the 40 correct complete hypotheses, mean per-case physical-normal angular MAE 0.01565 degrees; mean relative height RMSE 0.0001296 calibrated synthetic units (max case RMSE 0.0002439), grid width 1.70 units. Bump and dent mean RMSE 0.000169; raised bump held-out accepted-anchor intensity MAE 0.000211 vs 0.014999 for flat-normal comparator using the same fitted albedo. These favorable idealized numbers reflect exact correspondence, calibrated lights, idealized linear illumination and low noise, not real-world recovery accuracy.

Rotational nonintegrable control has 4,356 photometrically accepted anchors yet curl RMS 0.460; deliberately rotated-light control has 4,356 accepted anchors yet curl RMS 0.441. Both withhold all four complete patch heights. Paint-only and tilted-flat remain flat. Cast shadow, gloss, missing center and registration shift yield partial optical normals only; no complete depth. Novel score is on common visible accepted anchors only and must be read with coverage; no score for rejected anchors.

## Non-identifiability

Raised bump/normal-map/false-range/depth-offset pairs all have byte-identical optical packet arrays and optical predictions in both arms, across four repetitions (24 pair checks). Flat normal-map controls have false bump-shaped optical fields, with average intrinsic relative-height RMSE 0.02631; held-out intensity MAE 0.000211, exactly like the real bump. Honest relative range correctly contradicts all four flat twins; deliberately corrupted range agrees with all four false twins. They remain unapproved. Translation by 0.42 units is not observable from these directional lights; relative shape stays correct after gauge removal, not absolute depth. Coherent gradients and novel lighting alone cannot authorize geometric edits.

## Reproduce

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns31.py'
    PYTHONPATH=kit OPENBLAS_NUM_THREADS=1 python -m negative_space_ns31_trial --protocol results/round2/ns31-protocol.json --root /tmp/ns31-replay --mode all
    cmp results/round2/ns31/measurements.json /tmp/ns31-replay/measurements.json

Prediction phase reads only anonymous inputs; protocol, inputs, separate key, and predictions are sealed before scoring. Byte-exact same-environment replay of 160 packets, 160 predictions, seals, numerical report and 20 sample atlases. All synthetic. Independent calibrated range is simulated, never generated imagery treated as measured depth.

## NS.32 — bounded repair integration next

Connect NS.31 read-only relative relief plus NS.30 optical material assessment with the existing scale brush, using known-coordinate, independently corroborated evidence and explicitly protected masks. No arbitrary depth from shading; charge false range and shared-false sources as failures. Test bounded proposed geometry, topology, independent holdout rays, no out-of-region edits and exact rollback; no direct promotion to Kai or the temporary skill unless gates pass. Then assemble temporary text→reference→initial mesh→inspection→bounded repair→verified export skill, with provenance and a blind end-to-end evaluation.
