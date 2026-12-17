"""Continuous visual hull in scene units. Positive values represent solid material."""
import numpy as np
from scipy import ndimage


def outline(mask):
    """Two-sided pixel-center distances, with a zero halfway across an edge."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty 2D mask")
    # A crop border is not an observed silhouette.
    if mask.all() or not mask.any():
        return np.full(mask.shape, (1 if mask.any() else -1)*np.hypot(*mask.shape), "f4")
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return np.where(mask, inside - .5, .5 - outside).astype("f4")


def sample(image, u, v, scale, slack):
    """Return signed scene distances and a vote mask at zero-based pixel centers."""
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(slack) or slack < 0:
        raise ValueError("Invalid camera scale or slack")
    col, row = np.rint(u), np.rint(v)
    h, w = image.shape
    seen = (col >= 0) & (row >= 0) & (col < w) & (row < h)
    values = ndimage.map_coordinates(image, [v, u], order=1, mode="nearest", prefilter=False)
    return (values + slack)/scale, seen


def fuse(shape, views, project, step, slack, miss=0, chunk=12):
    """Intersect the projected fields. Ignore up to 'miss' most negative votes.

    Carry only the lowest miss+1 distances in each slab. Unknown views contribute
    nothing. Require one remaining observation even after discarding outliers.
    """
    if not 0 <= miss < len(views) or step <= 0 or chunk < 1:
        raise ValueError("Invalid vote budget, grid step or slab size")
    maps = [(k, outline(mask), scale) for k, mask, scale in views]
    field = np.empty(shape, dtype="f4")
    for start in range(0, shape[0], chunk):
        slab = slice(start, start+chunk)
        lowest = np.full((miss+1, *field[slab].shape), np.inf, "f4")
        for k, image, scale in maps:
            u, v, _ = project(k, slab=slab)
            value, seen = sample(image, u, v, scale, slack)
            value[~seen] = np.inf
            for i in range(miss):
                carry = np.maximum(lowest[i], value)
                np.minimum(lowest[i], value, out=lowest[i])
                value = carry
            np.minimum(lowest[-1], value, out=lowest[-1])
        chosen = lowest[-1]
        field[slab] = np.where(np.isfinite(chosen), chosen, -3*step)
    return field


def surface_volume(field, occupied, step):
    """Preserve subvoxel crossings after component selection and optional depth cuts."""
    if field.shape != occupied.shape or step <= 0:
        raise ValueError("Field and occupancy grids must match")
    # The depth stage supplies binary vetoes, not metric surfaces. Their new
    # exterior has half a voxel of negative clearance. Keep other values.
    volume = np.clip(field / step, -3., 3.)
    volume[(~occupied) & (volume >= 0)] = -.5
    return np.pad(volume, 2, constant_values=-3)
