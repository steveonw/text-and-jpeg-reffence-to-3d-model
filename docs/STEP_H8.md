# H.8 — Protected relighting: material versus bounded geometry

2026-12-19 • Experimental, opt-in; no engine-core or installed skill changes.

H.7 established that a local interior dent could be recovered under known
light but a fully coherent image spoof fooled the geometry search. H.8
asks whether different lighting with the camera fixed can distinguish
reflectance from relief, and whether a visible hole must route elsewhere.

## Protocol

The same 74,138-vertex / 148,276-triangle scaffold, chest scope, and fixed
108 signed compact geometry proposals were used in both arms. Synthetic
diffuse images used three distinct world lights at each of three nominal
camera yaw angles (-34/0/+34). The fit arm received rendered gray/mask
images, nominal cameras, the scaffold, declared material/stack conditions,
and thresholds. The shared experiment protocol contains the synthetic light
settings for reproducibility, but the fit code does not access that field;
no target depth, mesh or material map was read by the fit. Fit affine diffuse parameters (ambient plus a directional
vector) only on protected head/feet; separate protected torso checks and
exact rendered-image agreement gate the fit. Reject insufficient light
rank/diversity and masks that change between relights. Qualified light
estimates on this controlled family were within 0.496 degrees of truth;
this does not validate lighting estimation for arbitrary art or photos.

Single-light comparator: H.7-style first-light fit with fixed scaffold
reflectance and identical proposals (not a rerun of H.7's original known
light protocol). H.8 scores each hypothesis with a local, bounded scalar
reflectance multiplier shared across all lights per pixel. Fit it on two
lights, test on the third, repeat all three splits at fixed visible support.
This nuisance model explains stable marks without authorizing any material
or depth edit. The proposed geometry must win across nonparallel cameras,
with no per-light/shape/gap regression, protected geometry and contact
guards. Enclosed background pixels route to negative-space review.
Output is review-only. No automatic selection for deployment.

The ten cases and parameters were frozen before fitting; fit outputs and
caches sealed before scoring. The same researcher arranged the experiment;
this is not an independently blinded study. Five held-out camera poses
(-58/-17/19/56/140) and a new synthetic light scored neutral clay views and
known local vertex error. H is normalized model height. No measured truth.

## Results

| Controlled packet | Base local RMSE (H) | Single-light RMSE (H) | H.8 RMSE (H) | H.8 route |
|---|---:|---:|---:|---|
| Clean textured | 0 | 0 | 0 | Retain |
| True dent | .00203522 | .00134626 | .00100861 | Review dent |
| Painted imitation | 0 | .00103142 | 0 | Material-compatible; retain |
| Dent + paint + camera shifts | .00203522 | .00119828 | .00100861 | Review dent |
| True bump | .00175475 | .00175475 | .00123263 | Review bump |
| Incorrect protected reflectance | 0 | 0 | 0 | Reject lighting fit |
| First-light exact spoof; other lights correct | 0 | .00103142 | 0 | Withhold inconsistent relief |
| All-light exact spoof | 0 | .00103142 | .00152648 | **False dent** |
| True dent; duplicate lights | .00203522 | .00134626 | .00203522 | Insufficient diversity; retain |
| Through opening (open shell) | n/a | n/a | n/a | Negative-space review |

- Dent and mixed case: 50.44% lower vertex RMSE than scaffold (568 changed
  vertices); max error .014286 to .007797 H; dent heldout clay MAE 4.215 →
  2.510 single-light → 2.484 H.8. The single-light comparator's dent
  improvement is 33.85%, not H.7's original 50.44% known-light experiment.
- Bump: 29.75% lower RMSE (253 changed vertices), clay MAE 3.257 → 2.829.
- Paint-only: fitted ratio MAE .001110 vs unity .022485 across 6,544
  stable frontal pixels, using the hidden synthetic paint map only in
  post-freeze scoring. H.8 retained original GLB bytes; no color edit.
- C09: 519 enclosed foreground-covered background pixels in the frontal
  input, routed for negative-space review. The other five heldout camera
  yaws do not expose this background hole; neutral clay residual persists.
  This artificial open shell loses triangles, not a complete watertight
  drilled tunnel; H.8 did not repair, classify depth, or add geometry.
- Exact all-light spoof and true dent share all 18 reference PNG bytes,
  same cache keys and candidate GLB. H.8's false proposal is larger than
  the single-light false proposal. Identical evidence cannot determine
  which underlying mesh is true. Full-stack agreement does not certify
  depth or authorize edits. Duplicate lights are not independent evidence.
- All review exports retain source triangle indices and protected geometry,
  no color changes, no added local contacts or covered gaps. Unchanged
  outputs retain exact source file bytes. No original Rook edit.

## Checks and limits

27 unique content-addressed stack caches / 3 hits; 27 protected light
fits / 63 hits. Exact frozen two-case frontal light, baseline and selected
candidate score replay; 33 focused unit tests. All 1,554 kit tests passed in 182.606 seconds.
Only controlled images with fixed cameras and a known scaffold reflectance
were used. Real shadows, specular response, interreflections, camera or
exposure mismatch and non-Lambertian surfaces are not validated. Original
Rook generated artwork has no independently controlled relight stacks or
known reflectance, and previous camera gates remain unresolved. All five
original references stay unchanged/unauthorized; zero real-model edits.

## H.9 — Practical targeted evidence acquisition

Switch from synthetic-only acceptance to a real project use case: pick a
weak local region on Rook or Kai; request exactly the missing observation
using fixed design/camera/scale and explicit material/light consistency.
Keep rendered scaffold relights diagnostic, not independent target images.
A generated reference remains design guidance, not physical measurement.
Compare a bounded fitted-part or negative-space candidate to the unchanged
baseline under neutral clay and color, with newly withheld references,
shape/negative-space/contact guards and explicit review status. If no
independent evidence can support a geometry claim, keep alternatives
review-only. Test whether a fresh practical run actually yields a better
usable deliverable; don't extend the synthetic series merely for tests.

Private reproducibility package and exact Library filenames: `docs/H8_HANDOFF.md`.
Public module: `kit/appearance_separation.py`; focused tests:
`tests/test_appearance_separation.py`.
