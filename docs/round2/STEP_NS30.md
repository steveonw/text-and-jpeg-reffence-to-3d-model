# NS.30 — Independent illumination and direct material evidence

Status: opt-in, read-only synthetic research. No Kai/model modification, default behavior, material or geometry authorization.

## Protocol

Fixed 37×37 source-anchor grid on a shallow analytic curved heightfield. Known registered source normals, linear scalar albedo and declared light vectors. Source/target correspondences are exact except deliberate registration shift; sphere occlusion determines point availability. Direct response is ambient + Lambertian irradiance with forward ray/sphere cast shadows and a separate additive glossy half-vector lobe. Bumps and dents use analytic Gaussian derivatives. This is a controlled radiometric model, not a general physically based renderer or a real photographic inverse-rendering system.

Six equal-cost observations each: moving camera/fixed light versus fixed camera/changing known lights. Three paired novel light/camera observations for scoring common visible anchors. Sixteen families × four fresh repetitions = 64 scenes / 128 arms; one separate development repetition. Sparse independent synthetic material readings at one quarter of anchors, with explicit corrupted-witness adversary. Frozen protocol: results/round2/ns30-protocol.json.

Only use valid samples. Require four distinct light directions, minimum singular value 0.20 and irradiance span 0.12. Fit a single effective albedo via least squares on the supplied source normal; maximum absolute residual ≤0.018, material difference ≥0.12. A reading within 0.045 corroborates the fit, an inconsistent reading blocks the hypothetical preview locally. Uncertified light or insufficient excitation abstains. Residual signs are low/high/mixed responses, not causal class labels. Neither fit nor witness authorizes an edit. The naive matched baseline uses median radiance/irradiance and the same change threshold.

## Fresh results

| Family | True intrinsic changes | Changed-light candidate true/false | Honest corroborated / deliberately false |
|---|---:|---:|---:|
| Dark paint | 445 | 445 / 0 | 111 / 0 |
| Bright paint | 445 | 445 / 0 | 111 / 0 |
| Thin paint | 165 | 165 / 0 | 44 / 0 |
| Paint + sphere shadow | 445 | 285 / 0 | 70 / 0 |
| Occluded paint | 445 | 259 / 0 | 69 / 0 |
| Attenuation twin | 0 | 0 / 445 | 0 / 0 |
| Corrupted material sample | 0 | 0 / 445 | 0 / 111 |

Overall: 1,599 true and 890 false effective-albedo candidates, 405 honest corroborated true anchors, 111 honest contradictions, 111 false corroborations under explicitly corrupted material evidence. The other 334 twin anchors have no independent witness. No material changes performed. Moving camera/fixed light admits zero candidates because light is rank-deficient; the naive arm makes 2,531 false intrinsic-material calls (1,641 outside the two attenuation controls). The changed-light naive comparator has 890 false calls (all attenuation controls). Changed light is the important adequacy check, not a proof of paint.

Cast sphere: 1,562 low responses, 210 unavailable, zero material candidates; glossy: 2,099 high responses, zero material candidates. Raised bump: 1,656 mixed responses; recessed dent: 1,737, zero material candidates in both. Equal-incidence lighting, unreported shift, declared uncertified lighting and unreported 29° light rotation admit zero material candidates on these specific controls. Shifted and unreported-calibration controls are not general guarantees. For dark paint, held-out linear grayscale MAE original 0.01688 → diffuse preview 0.00001; mixed paint+shadow 0.02646 → 0.01539. Naive changed-light comparator actually beats the restrictive gate for mixed/occluded paint, at the cost of unsafe conclusions in other observation regimes. Exact optical twins have identical fitting radiances/availability and diffuse decisions across both arms; neutral outgoing attenuation is observationally identical to dark paint, even under changed illumination. An honest independent material sample provides a contradiction; a corrupted sample creates a false corroboration. Novel optical fit alone does not establish intrinsic material.

## Replay

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns30.py'
    PYTHONPATH=kit OPENBLAS_NUM_THREADS=1 python -m negative_space_ns30_trial --protocol results/round2/ns30-protocol.json --root /tmp/ns30-replay --mode all
    cmp results/round2/ns30/measurements.json /tmp/ns30-replay/measurements.json

Generate anonymous packets separately, seal protocol/input hashes, predict, seal predictions, then score using the separately retained key. Predictor does not read key; scorer checks all seals. Same-environment independent replay exactly matches all 128 inputs/predictions, seals, score and 16 sample-map atlas PNGs. Results are synthetic only. Read the numerical results rather than interpreting the images as photographs.

## NS.31 next

Estimate unknown normals and diffuse albedo independently of source normals from calibrated irradiance variation. Separate paint-only, concavity/convexity and specular/cast-shadow controls, quantify directional conditioning, integrability and held-out residual. Test curvature/sign and depth ambiguity before passing bounded hypotheses to NS.32 brush integration. Uncalibrated references, generated views and false witnesses remain untrusted.
