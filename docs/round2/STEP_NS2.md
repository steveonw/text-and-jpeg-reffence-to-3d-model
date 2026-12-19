# NS.2 — Competing negative-space hypotheses

18 December 2026 | Experimental reconstruction track after NS.1. The independent
10A.1 joint-deformation queue, renderer pin, archived meshes and cutout defaults
remain unchanged.

## Experiment

The problem is not deciding whether a pixel is dark; it is deciding whether
a dark area is paint, a small recess, a deep blind cavity, or an opening that
goes all the way through a local solid. The same appearance can support
several explanations. A side handle may also show background but say nothing
about a vertical path through the body.

NS.2 is a small, registered **discrete voxel** fixture, not a general
photographic reconstruction solver. The exterior slab, scale, local region,
camera matrices and light directions are supplied. The optional fixed exterior
handle is also supplied. Exact orthographic grid traversal produces first-hit
masks and Lambertian shading with directional cast shadows from exposed voxel
face centers. Background is varied independently. Mild RGB noise, two light
azimuth/elevation rigs and a uniform ambient control are included. The scene
inverse model uses the same voxel physics; arbitrary photographic material,
lighting estimates, camera registration, specular surfaces, aliasing and
unseen material are not solved.

### Model family

A registered rim centered at the opening uses the ellipse equation

```
((x cos(a) + z sin(a))/(r+s))^2
+ ((-x sin(a) + z cos(a))/(r-s))^2 <= 1
```

The circle is s=0. Every circle and ellipse uses the same seven fine radii
(4.5–7.5 cells at 0.5-cell steps) and the same depth grid. Ellipses add stretch
1 or 1.5 cells and four rotations. A complex rim needs an absolute and relative
improvement over the **best equally refined circle** before selection. A
painted patch uses depth 0, a groove 1–2 cells, a blind pocket 3–9 cells, and
a through-hole the full ten-cell slab depth. These depth divisions are fixture
definitions, not universal classifications of shoes or other real objects.
The 694 candidates include the unmarked flat control.

Each hypothesis is forward-rendered using a calibrated camera/light rig.
Fit two bounded RGB albedos (outside and inner region) on matched training
foreground. Compare the local mask mismatch fraction and RGB residual:
`error = XOR_fraction + RMS_foreground_color`. The ROI is determined from the
registered local slab, not the answer. Foreground color fitting and the shape
family decision use training data only. Background-like color is not empty
evidence. The candidate must win the fixed absolute/relative class margin;
poor fits or ties stay unknown. A through-hole requires both an actual
6-connected path through the candidate's interior and a 6-connected path in
the union of explicitly available trusted background rays through that local
body. A visible external ring, single empty slice, out-of-frame ray or
unavailable pixel cannot certify this path.

### Controls and freeze

- Three matched 694-candidate arms: masks only, Lambert/RGB without cast shadows,
  and full Lambert/RGB with cast shadows. All share identical observations,
  class and shape margins, training/holdout camera split and path rule.
- Two fresh disjoint seeded batches, 25 cases each. Each includes 15 informative
  cases, a kidney/sloped-floor out-of-bank recess, five indistinguishable
  side-only observations with different hidden top geometries, two identical
  ambient top views of paint versus pocket, an unavailable-input control, and
  an intentionally inconsistent acquisition. The earlier separate development
  batch is not counted in the 50.
- Public packet only: anonymous IDs, train RGB/masks/availability and calibrated
  rig/exterior. Private key and held-out images are separate. Prediction
  process is given the public folder; fit path never opens the private folder.
  Freeze records code/protocol, packet, input and prediction hashes. Score
  requires the independently recorded freeze hash and rejects modified inputs,
  predictions or code before reading the private key. Holdout can only veto;
  no refitting, reselection or promotion of an unknown case.

## Results (50 new cases, no edits)

| Method | Correct accepted class | Unknown | Wrong accepted |
|---|---:|---:|---:|
| Masks only | 6 | 44 | 0 |
| RGB + Lambert, no cast shadows | 8 | 42 | 0 |
| RGB + Lambert + cast shadows | 23 | 27 | 0 |

The full arm classified 22/30 informative cases and one out-of-bank recess
correctly at the class level. Six through-holes were accepted; all six had a
trusted connected-path witness, and there were no false paths or false through
claims among the 50. All four identical-observation groups (14 cases total)
produced identical substantive frozen predictions within their group and stayed
unknown. Both inconsistent acquisitions were accepted as paint on training views
then vetoed by the disjoint held-out views. The two unavailable cases remained
unknown. All eight accepted circular controls remained circular. The six
unmarked flat cases (including side-only controls) were unresolved rather
than falsely declaring a painted patch.

**Class accuracy is not geometry accuracy.** Of 23 accepted full-arm
hypotheses, 18 match exact voxel occupancy; mean IoU is 99.24% and minimum
94.70%. The full proposed removals include 11,757 true extra cells and 553
wrongly removed true cells, and leave 326 intended removals missing. A
correctly classified out-of-bank pocket alone proposes 279 false removals.
Therefore classification success does not authorize the brush. The post-score
ray audit separates 7,020 of 12,310 proposed removal cells directly supported
by trusted training background rays (zero false removals in this discrete
experiment), leaving 5,290 proposed cells without that support. No geometry
edit was applied. Such voxel-ray support assumes exact registered discrete
occupancy, not a proof about a whole continuous cell in an ordinary photograph.

Independent CPU3D rasterization of exact voxel boundary meshes in 25
calibrated views (five objects, five views each) matched the DDA masks exactly
in 15 views, with mean IoU 99.806% and minimum 99.291%. Small differences are
retained, not corrected. This validates projection/coverage only, not
photometric equivalence or cross-renderer recognition.

### Reproduce

```sh
python -m pip install numpy scipy pillow
python -m unittest discover -s tests -p test_negative_space_ns2.py -v
python kit/negative_space_ns2_trial.py generate --out out/ns2-example --seed 12345
python kit/negative_space_ns2_trial.py fit --public out/ns2-example/public --out out/ns2-pred --arm full
# Copy FREEZE_SHA256 from the sealed fit result before accessing private data.
python kit/negative_space_ns2_trial.py score --public out/ns2-example/public --private out/ns2-example/private --pred out/ns2-pred --out out/ns2-score --expected-freeze <recorded_sha256>
# Optional installed CPU3D renderer, exact calibrated projection check:
python kit/negative_space_ns2_renderer_check.py --output out/ns2-projection.json
```

Use fresh directories and independently chosen seeds; do not tune thresholds
on the private evaluation set. The published measurements are aggregate
numbers only. Full final anonymous packets, frozen predictions, score rows,
private answer keys, cell audit and fixed replay receipts are in Library.
The private bundle includes a public-only copy of the fitter and a historical
development score log (an earlier protocol, not a final-protocol replay). Real reference photos and Kai are not used here.

The final source passes all **481 kit tests**, including 23 new focused tests. A repeat of the first final batch's full arm, using the public packet alone, reproduced both the frozen prediction file and its freeze receipt byte-for-byte.

## Next NS.3 gate

Turn the evidence into **per-cell bounded scale-brush proposals**, not a class
label driving an entire geometric cut. Distinguish directly witnessed empty
rays from inferred recess geometry; preserve unresolved cells and compare
against a conservative no-edit arm. Test irreversible errors, shape
uncertainty, holdout vetoes, connected paths, and byte-exact rollback. Add
tapered and free-form floor/rim alternatives and vary illumination before
attempting real-photo or Kai-agent repairs. Do not promote NS.2 model
hypotheses to the production model.
