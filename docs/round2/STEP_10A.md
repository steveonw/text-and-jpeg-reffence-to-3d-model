# Step 10A — controlled skinning tools and synthetic hinge fixture

This is the public, procedural test arm of the mesh-readiness pilot. Private character evaluation, source art, landmarks, mesh weights, animation exports and their measurements are kept separate. No renderer defaults, carver, released asset or public source mesh has been modified.

## Reusable experimental tools

- `kit/controlled_skinning.py`: validated joint tree, axis-angle, bind and inverse bind matrices, hierarchical pose transforms, CPU linear blend skinning and weight audit. Rotation frames align to global rest axes at bind; ancestors rotate descendant pivots and axes. Finite nonnegative normalized weights, explicit indices, and no input mutation.
- `kit/region_skinning.py`: explicit operator-supplied 17-joint biped landmarks and region gates, distance-only baseline, support-constrained adjacency weight relaxation and local strain risk metrics. Coordinates use +Y up, +Z front and +X character-left. Attachment segmentation is supplied intentionally by the operator, not inferred. These tools are not an automatic anatomical rig, collision solver or geometry reconstruction.
- `kit/controlled_skinning_glb.py`: narrow opt-in append of joint hierarchy, inverse bind matrices, normalized four-influence weights and quaternion animations to a single rigid indexed GLB primitive. Rejects unsupported transforms, existing rigs or unsupported influence mass. Writes a new file, preserves original geometry buffer prefix and rereads output; no retopology or weight transfer to new geometry.
- `kit/controlled_skinning_trial.py`: fully procedural closed tube with a two-joint hinge, known rigid proximal/distal sections and prescribed smooth joint blend. No private data read.

## Reproduction

```sh
PYTHONPATH=kit:tests python -m unittest discover -s tests -p 'test_*skinning*.py'
PYTHONPATH=kit python kit/controlled_skinning_trial.py trial-10a-tube
```

Requires Python, NumPy and SciPy. Existing `mesh_appearance.py` is used only for the procedural mesh topology audit. The trial creates `tube-source.glb`, `tube-skinned.glb` with four bend clips, and `measurements.json`. Output directory must not exist.

## Controlled procedural result

The tube uses 338 vertices and 672 closed triangles, with normalized two-joint weights. Neutral and 15°, 30°, 60°, 90° hinge poses; exact proximal rigid section, distal rigid section matches analytical rotation within 1.12e-16, finite posed positions. Zero severe edge-ratio (<0.35 or >2.5) warnings, collapsed triangle (<0.05 area ratio) warnings or normal-flip proxy on these five samples. The flip metric compares posed normals to a weighted rigid-rotation proxy; it is not rigorous inversion detection. No global intersection or motion-continuity guarantee. The tube fixture is not a proxy for clothing, hair, fingers, shoes, anatomy or a real character's rigidity.

GLB output retains original source BIN prefix, finite normalized four-slot weights, verified column-major inverse bind and quaternion clips. The independent reader reports max stored weight sum error below 3e-8 and bind error 0 in the synthetic fixture. Fresh replay reproduces the GLB and JSON report byte for byte. 30 focused public unit tests cover mathematical invariants, invalid inputs, support/anchor constraints, shape/weights, source-byte preservation, hierarchy, animation, and independent readback. 427 loadable kit tests passed; one historical module blocked by missing scikit-image.

[Public synthetic results](../../results/round2/10a/synthetic-tube.json).

## Next development gate

10A.1: targeted joint deformation stabilization before gait or finger articulation. Compare linear blending with a controlled alternative (such as dual quaternion) and/or local corrective weights using frozen pose protocols, explicit attachment constraints, region isolation and numerical strain plus independent overlap checks. Treat zero reported crossings at sampled times as a limited observation, not medical anatomy or proof of collision-free continuous animation. Preserve source and experimental variants; no automatic promotion to production geometry or full walk cycles.
