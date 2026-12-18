"""Associate outline support with the closest projected surface for Round 2."""
import operator

import numpy as np
from scipy import ndimage


def _front(u, v, d, shape, radius):
    """Maximum signed depth over the square footprint, including image edges."""
    z = np.full(shape, -np.inf, np.float32)
    np.maximum.at(z, (v, u), d)
    return ndimage.maximum_filter(z, 2*radius+1, mode='constant', cval=-np.inf)


def front_support(u, v, d, supported, shape, radius):
    """Return nearest depth, reliable support and disputed ties at each pixel.

    u and v are rounded pixel indices. Larger signed depth is nearer. A point
    is supported if it lies on another camera's silhouette. Ignore off-image
    centers. Reject conflicting ties even when they occur at one pixel before
    the footprint spreads. Unseen pixels have -inf depth and no support.
    """
    radius = operator.index(radius)
    u, v = np.asarray(u), np.asarray(v)
    d = np.asarray(d, dtype=np.float32)
    supported = np.asarray(supported, dtype=bool)
    if (u.ndim != 1 or not (u.shape == v.shape == d.shape == supported.shape)
            or u.dtype.kind not in 'iu' or v.dtype.kind not in 'iu'):
        raise ValueError('Expected matching vectors and integer pixel indices')
    h, w = shape
    if radius < 0 or min(h, w) <= 0 or not np.isfinite(d).all():
        raise ValueError('Invalid footprint, image or depth')
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    # The two maxima retain the only information the fit needs. There is no
    # index sorting or point-ID tie breaker, even for repeated coordinates.
    yes = valid & supported
    no = valid & ~supported
    a = _front(u[yes], v[yes], d[yes], shape, radius)
    b = _front(u[no], v[no], d[no], shape, radius)
    disputed = (a == b) & np.isfinite(a)
    return np.maximum(a, b), a > b, disputed


def legacy_support(u, v, d, supported, shape, radius):
    """Replicate Step 08G for frozen comparisons only. Depends on point order."""
    h, w = shape
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    order = np.argsort(d)
    order = order[ok[order]]
    z = np.full(shape, -np.inf, np.float32)
    ids = np.full(shape, -1)
    z[v[order], u[order]] = d[order]
    ids[v[order], u[order]] = order
    z = ndimage.maximum_filter(z, 2*radius+1)
    ids = ndimage.maximum_filter(ids, 2*radius+1)
    seen = ids >= 0
    selected = np.zeros(shape, bool)
    mismatch = np.zeros(shape, bool)
    selected[seen] = supported[ids[seen]]
    mismatch[seen] = d[ids[seen]] != z[seen]
    return z, selected, mismatch


def fit_samples(mask, u, v, d, supported, radius, policy='paired', *, audit=None):
    """Keep the existing three-pixel erosion. Optional diagnostics never change the fit."""
    if policy not in ('paired', 'legacy'):
        raise ValueError('Unknown depth support policy')
    if policy == 'paired' or audit is not None:
        paired, supported_front, disputed = front_support(u, v, d, supported, mask.shape, radius)
    if policy == 'legacy' or audit is not None:
        legacy, old, mismatch = legacy_support(u, v, d, supported, mask.shape, radius)
    z, use = (paired, supported_front) if policy == 'paired' else (legacy, old)
    core = ndimage.binary_erosion(mask, iterations=3) & np.isfinite(z)
    if audit is not None:
        if not np.array_equal(legacy, paired):
            raise ValueError('Nearest depths changed')
        # Compare geometry, support and tie maps even outside the eroded fit mask.
        indices = np.arange(len(d))
        for order in (indices[::-1], np.random.default_rng(900).permutation(indices)):
            check = front_support(u[order], v[order], d[order], supported[order], mask.shape, radius)
            if any(not np.array_equal(a, b) for a, b in
                   zip(check, (paired, supported_front, disputed), strict=True)):
                raise ValueError('Point order changed the support map')

        def count(values):
            return int(np.count_nonzero(core & values))
        audit.update(order_checks=2, core=int(core.sum()), wrong_owner=count(mismatch),
                     legacy=count(old), paired=count(supported_front),
                     disputed=count(disputed), removed=count(old & ~supported_front),
                     added=count(~old & supported_front))
    return z, core, core & use
