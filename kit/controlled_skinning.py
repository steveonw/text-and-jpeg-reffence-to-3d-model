"""Controlled, deterministic CPU linear-blend skinning in rest coordinates.

Joint centers and vertices use the same Cartesian rest coordinate system.
All bind axes are aligned to the global rest axes (no inferred bone frames).
Rotations are right-handed, active, local pose rotations; ancestors rotate
the child's axes as well as its pivot. Matrices multiply column vectors.
This module does not infer skeletons/weights, perform collision detection,
or guarantee a physically or anatomically valid deformation.
"""
import numpy as np


# Absolute tolerances: weights often come from float32; rotations from
# double-precision axis-angle construction or float32 matrices.
WEIGHT_ATOL = 1e-6
ROTATION_ATOL = 1e-6


def _real_array(value, name):
    """Require real numeric input, never silently truncate or coerce text."""
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in 'iuf':
            raise ValueError(f'{name} must be real numeric')
        return np.asarray(raw, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must be real numeric') from exc


def _points(value, name):
    a = _real_array(value, name)
    if a.ndim != 2 or a.shape[1:] != (3,) or not len(a):
        raise ValueError(f'{name} must have nonempty shape (N,3)')
    if not np.isfinite(a).all():
        raise ValueError(f'{name} must be finite')
    return a


def skeleton(joints, parents):
    """Validate and copy (J,3) joint centers and (J,) integer parent indices.

    The root is index zero, with parent -1; each non-root has a preceding
    parent. This guarantees one rooted, acyclic, topologically ordered tree.
    Coincident centers are allowed for independently controlled pivots.
    Returns (float64 joint centers, int64 parent indices).
    """
    j = _points(joints, 'joints')
    try:
        p = np.asarray(parents)
    except (TypeError, ValueError) as exc:
        raise ValueError('parents must have integer shape (J,)') from exc
    if p.shape != (len(j),) or p.dtype.kind not in 'iu':
        raise ValueError('parents must have integer shape (J,)')
    if p[0] != -1 or np.any(p[1:] < 0) or np.any(p[1:] >= np.arange(1, len(j))):
        raise ValueError('parents must have root -1 at index 0 and precede each child')
    return j.copy(), p.astype(np.int64, copy=True)


def axis_angle(axis, radians):
    """Return a proper 3x3 active right-handed rotation (angle in radians).

    The axis is a finite nonzero vector in the local rest-axis frame.
    Axis magnitude does not matter; no automatic choice for a zero axis.
    """
    a = _real_array(axis, 'axis')
    r = _real_array(radians, 'radians')
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('axis must be a finite 3-vector')
    if r.shape != () or not np.isfinite(r):
        raise ValueError('radians must be a finite scalar')
    scale = float(np.max(np.abs(a)))
    if scale == 0:
        raise ValueError('axis must be nonzero')
    a = a / scale
    a = a / np.linalg.norm(a)
    x, y, z = a
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    c, s = np.cos(r), np.sin(r)
    return c*np.eye(3) + (1-c)*np.outer(a, a) + s*skew


def _rotations(value, count):
    r = _real_array(value, 'rotations')
    if r.shape != (count, 3, 3) or not np.isfinite(r).all():
        raise ValueError('rotations must be finite with shape (J,3,3)')
    with np.errstate(over='ignore', invalid='ignore'):
        gram = np.swapaxes(r, 1, 2) @ r
        det = np.linalg.det(r)
    if not np.allclose(gram, np.eye(3), rtol=0, atol=ROTATION_ATOL) or not np.allclose(det, 1., rtol=0, atol=ROTATION_ATOL):
        raise ValueError('rotations must be proper orthonormal matrices (det=+1)')
    return r


def _bind(j):
    bind = np.repeat(np.eye(4)[None], len(j), axis=0)
    bind[:, :3, 3] = j
    inverse = bind.copy()
    inverse[:, :3, 3] = -j
    return bind, inverse


def bind_transforms(joints, parents):
    """Return (world bind matrices, inverse world bind matrices), (J,4,4).

    Since all bind axes are aligned, B_i = T(j_i) and
    B_i = B_parent T(j_i-j_parent) at non-root joints.
    """
    j, _ = skeleton(joints, parents)
    return _bind(j)


def transforms(joints, parents, rotations, root_translation=None):
    """Return (skin matrices (J,4,4), posed joint centers (J,3)).

    Given local pose rotations R_i, the posed world transforms P_i obey:
        P_0 = T(j_0 + root_translation) R_0
        P_i = P_parent T(j_i-j_parent) R_i
        M_i = P_i inverse(B_i)
    R_i denotes the homogeneous extension of a local 3x3 rotation here.
    Compute the equivalent recurrence M_i = M_parent B_i R_i inverse(B_i)
    to keep identity rotations exact, even when centers have decimal values.
    Thus P_i = M_i B_i, and a joint center follows ancestor rotations but
    never moves under its own rotation in isolation.
    """
    j, p = skeleton(joints, parents)
    r = _rotations(rotations, len(j))
    delta = np.zeros(3) if root_translation is None else _real_array(root_translation, 'root_translation')
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError('root_translation must be a finite 3-vector')
    m = np.repeat(np.eye(4)[None], len(j), axis=0)
    parent_root = np.eye(4)
    parent_root[:3, 3] = delta
    bind, _ = _bind(j)
    with np.errstate(over='ignore', invalid='ignore'):
        for i, parent in enumerate(p):
            # B_i R_i B_i^-1 = [R_i, j_i - R_i j_i; 0, 1].
            # Apply the rotation displacement directly as a rest pivot.
            local = np.eye(4)
            local[:3, :3] = r[i]
            local[:3, 3] = j[i] - r[i] @ j[i]
            m[i] = (parent_root if parent == -1 else m[parent]) @ local
        world = m @ bind
    if not np.isfinite(m).all() or not np.isfinite(world).all():
        raise ValueError('nonfinite posed transforms')
    return m, world[:, :3, 3].copy()


def _weight_array(weights):
    w = _real_array(weights, 'weights')
    if w.ndim != 2 or not w.shape[0] or not w.shape[1]:
        raise ValueError('weights must have nonempty shape (N,J)')
    return w


def audit_weights(weights):
    """Return JSON-compatible validity/coverage diagnostics for an (N,J) table.

    Invalid numeric rows are reported, not repaired; malformed dimensions
    and non-real input raise ValueError. Counts and row indices are explicit.
    Row-sum normalization checks finite entries and absolute sum error
    <= WEIGHT_ATOL independently of negativity. A valid row also has no
    negative entries; zero rows are always invalid.
    """
    w = _weight_array(weights)
    finite_entries = np.isfinite(w)
    finite_rows = finite_entries.all(axis=1)
    negative_rows = (w < 0).any(axis=1)
    zero_rows = (w == 0).all(axis=1)
    with np.errstate(over='ignore', invalid='ignore'):
        row_sums = w.sum(axis=1)
        errors = np.abs(row_sums-1.)
    normalized_rows = finite_rows & np.isfinite(row_sums) & (errors <= WEIGHT_ATOL)
    valid_rows = finite_rows & ~negative_rows & ~zero_rows & normalized_rows
    positive = finite_entries & (w > 0)
    influence_counts = np.count_nonzero(positive, axis=1)
    joint_counts = np.count_nonzero(positive, axis=0)
    finite_values = w[finite_entries]
    finite_errors = errors[np.isfinite(errors)]
    # None rather than NaN/Inf, so reports can use strict JSON.
    return {
        'vertices': int(w.shape[0]),
        'joints': int(w.shape[1]),
        'valid': bool(valid_rows.all()),
        'finite': bool(finite_rows.all()),
        'nonnegative': bool(not negative_rows.any()),
        'normalized': bool(normalized_rows.all()),
        'invalid_rows': int(np.count_nonzero(~valid_rows)),
        'nonfinite_rows': int(np.count_nonzero(~finite_rows)),
        'negative_rows': int(np.count_nonzero(negative_rows)),
        'zero_rows': int(np.count_nonzero(zero_rows)),
        'unnormalized_rows': int(np.count_nonzero(~normalized_rows)),
        'invalid_row_indices': np.flatnonzero(~valid_rows).tolist(),
        'nonfinite_row_indices': np.flatnonzero(~finite_rows).tolist(),
        'negative_row_indices': np.flatnonzero(negative_rows).tolist(),
        'zero_row_indices': np.flatnonzero(zero_rows).tolist(),
        'unnormalized_row_indices': np.flatnonzero(~normalized_rows).tolist(),
        'max_row_sum_error': float(finite_errors.max()) if len(finite_errors) == len(w) else None,
        'min_weight': float(finite_values.min()) if len(finite_values) else None,
        'max_weight': float(finite_values.max()) if len(finite_values) else None,
        'normalization_atol': WEIGHT_ATOL,
        'min_influences': int(influence_counts.min()),
        'max_influences': int(influence_counts.max()),
        'per_joint_influences': joint_counts.tolist(),
        'unused_joint_indices': np.flatnonzero(joint_counts == 0).tolist(),
    }


def skin(vertices, weights, skin_matrices):
    """Apply linear-blend skinning to (N,3) vertices, one weight per joint.

    Require finite, nonnegative, normalized rows, and finite rigid affine
    (J,4,4) matrices. The sum-of-displacements implementation is equivalent
    to the weighted sum of transformed points for normalized rows, with
    exact zero displacement for identity influences. Normalization allows
    only WEIGHT_ATOL numerical error; weights are never modified or
    automatically repaired. Returns a new float64 (N,3) array.
    """
    v = _points(vertices, 'vertices')
    w = _weight_array(weights)
    if w.shape[0] != len(v):
        raise ValueError('weights must contain one row per vertex')
    audit = audit_weights(w)
    if not audit['valid']:
        raise ValueError('weights must be finite, nonnegative and normalized; invalid rows: '
                         + str(audit['invalid_row_indices']))
    m = _real_array(skin_matrices, 'skin_matrices')
    if m.shape != (w.shape[1], 4, 4) or not np.isfinite(m).all():
        raise ValueError('skin_matrices must be finite with shape (J,4,4)')
    if not np.allclose(m[:, 3, :], [0., 0., 0., 1.], atol=ROTATION_ATOL, rtol=0):
        raise ValueError('skin_matrices must be affine homogeneous transforms')
    _rotations(m[:, :3, :3], len(m))
    result = v.copy()
    # Use per-joint batches, no (N,J,3) temporary. Treat zero influence as
    # no operation so distant vertices cannot accumulate unrelated roundoff.
    with np.errstate(over='ignore', invalid='ignore'):
        for i in range(len(m)):
            active = w[:, i] > 0
            if not active.any():
                continue
            # Evaluate only active vertices; (R-I)v+t is exact zero for
            # untouched positions and avoids cancellation from v+delta-v.
            d = v[active] @ (m[i, :3, :3]-np.eye(3)).T + m[i, :3, 3]
            result[active] += w[active, i, None] * d
    if not np.isfinite(result).all():
        raise ValueError('nonfinite skinned vertices')
    return result
