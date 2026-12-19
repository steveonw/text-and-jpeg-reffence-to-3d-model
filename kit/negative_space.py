"""Evidence-safe silhouette proposals and ray states (NS.1).

RGB-based cutouts are hypotheses, even under a declared flat-background
assumption. Only an explicitly supplied, independently justified pixel label
can become observed ray evidence. Neither silhouette foreground nor a predicted
visible model surface establishes the depth of a real surface.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage

PIXEL_UNKNOWN, PIXEL_BACKGROUND, PIXEL_FOREGROUND = 0, 1, 2
UNKNOWN, OBSERVED_EMPTY, INFERRED_EMPTY, CANDIDATE_SURFACE = 0, 1, 2, 3
POLICIES = ("legacy", "flat-render", "explicit-mask")


def _bool(array, shape, name):
    a = np.asarray(array)
    if a.dtype != np.bool_ or a.shape != shape:
        raise ValueError(f"{name} must be boolean with shape {shape}")
    return a


def _pixel_labels(labels):
    a = np.asarray(labels)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "iu" or not np.isin(a, (0, 1, 2)).all():
        raise ValueError("pixel labels must be a nonempty 2D integer array of 0, 1, 2")
    return a


@dataclass(frozen=True)
class Cutout:
    policy: str
    candidate: np.ndarray
    legacy: np.ndarray
    legacy_available: bool
    added: np.ndarray
    removed: np.ndarray
    enclosed: np.ndarray
    labels: np.ndarray
    regions: tuple


def _legacy(rgb, bg):
    # Preserve the original thresholds, connectivity and tie-breaking.
    distance = np.abs(rgb.astype(int) - bg).sum(2)
    fg = ndimage.binary_opening(distance > 9)
    lab, n = ndimage.label(fg)
    if not n:
        raise ValueError("no foreground found by legacy cutout")
    fg = lab == 1 + int(np.argmax(ndimage.sum(fg, lab, range(1, n + 1))))
    holes = ndimage.binary_fill_holes(fg) & ~fg
    hl, hn = ndimage.label(holes)
    sizes = np.asarray(ndimage.sum(holes, hl, range(1, hn + 1)))
    small = np.isin(hl, 1 + np.nonzero(sizes < 40)[0])
    return fg | small, hl, sizes, distance


def legacy_cutout(rgb, background):
    """Fast original mask path for unchanged production replay."""
    return _legacy(rgb, background)[0]


def cutout(rgb, background, policy="legacy", *, trusted_mask=None):
    """Return a candidate mask and provenance, not RGB-derived observations.

    flat-render reproduces the submitted exact-background patch. It is opt-in
    because both exact-gray paint and slightly noisy real gaps are ambiguous.
    explicit-mask accepts a user-supplied authoritative boolean mask unchanged;
    callers must not pass hidden scoring truth to an experimental inspector.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown cutout policy: {policy}")
    rgb, bg = np.asarray(rgb), np.asarray(background)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
        raise ValueError("RGB must be a nonempty HxWx3 uint8 array")
    if bg.shape != (3,) or bg.dtype.kind not in "iu" or np.any((bg < 0) | (bg > 255)):
        raise ValueError("background must be three integer RGB channels")
    shape = rgb.shape[:2]
    if policy == "explicit-mask":
        if trusted_mask is None:
            raise ValueError("explicit-mask requires an independently justified mask")
        mask = _bool(trusted_mask, shape, "trusted_mask")
    elif trusted_mask is not None:
        raise ValueError("trusted masks require explicit-mask policy")
    legacy_available = True
    try:
        legacy, components, sizes, distance = _legacy(rgb, bg.astype(int))
    except ValueError:
        if policy != "explicit-mask":
            raise
        # A valid explicit mask is usable even when RGB segmentation fails.
        legacy_available = False
        legacy = np.zeros(shape, bool)
        components = np.zeros(shape, np.int32)
        sizes = np.empty(0)
        distance = np.abs(rgb.astype(int) - bg.astype(int)).sum(2)
    exact = distance <= 2
    shares = np.asarray(ndimage.mean(exact, components, range(1, len(sizes) + 1)))
    if policy == "flat-render":
        shading = np.isin(components, 1 + np.nonzero(shares < .9)[0])
        candidate = legacy | shading
    elif policy == "explicit-mask":
        candidate = mask.copy()
    else:
        candidate = legacy.copy()
    labels = np.full(shape, PIXEL_UNKNOWN, np.uint8)
    if policy == "explicit-mask":
        labels[~mask] = PIXEL_BACKGROUND
        labels[mask] = PIXEL_FOREGROUND
    # All enclosed regions, including exact-background regions and tiny specks,
    # are hypotheses in RGB-only modes. A proposed fill is NOT observed solid.
    legacy_counts = ndimage.sum(legacy, components, range(1, len(sizes) + 1))
    candidate_counts = ndimage.sum(candidate, components, range(1, len(sizes) + 1))
    regions = tuple({
        "label": k, "pixels": int(size), "exact_background_share": float(share),
        "legacy_filled": bool(legacy_counts[k - 1] == size),
        "candidate_filled": bool(candidate_counts[k - 1] == size),
    } for k, (size, share) in enumerate(zip(sizes, shares), 1))
    return Cutout(policy, candidate, legacy, legacy_available, candidate & ~legacy,
                  legacy & ~candidate, components > 0, labels, regions)


def mask_labels(mask, *, available=None):
    """Encode independently justified foreground/background with availability."""
    a = np.asarray(mask)
    if a.ndim != 2 or not a.size or a.dtype != np.bool_:
        raise ValueError("mask must be a nonempty 2D boolean array")
    valid = np.ones(a.shape, bool) if available is None else _bool(available, a.shape, "available")
    out = np.full(a.shape, PIXEL_UNKNOWN, np.uint8)
    out[valid & ~a] = PIXEL_BACKGROUND
    out[valid & a] = PIXEL_FOREGROUND
    return out


def project_labels(uv, labels, *, valid=None, rounding="floor"):
    """Sample a trusted image's labels at projected (column,row) coordinates.

    Invalid/frustum-clipped, out-of-frame, nonfinite or unavailable projections
    abstain. A caller using perspective matrices must supply their valid clip
    mask; this function has no camera/depth information. No unbounded float is
    converted to an integer index.
    """
    m = _pixel_labels(labels)
    p = np.asarray(uv)
    if p.ndim < 1 or p.shape[-1] != 2 or p.dtype.kind not in "fiu":
        raise ValueError("uv must be a real array ending in (column,row)")
    shape = p.shape[:-1]
    ok = np.ones(shape, bool) if valid is None else _bool(valid, shape, "valid")
    if rounding == "floor":
        q = np.floor(p)
    elif rounding == "nearest":
        q = np.rint(p)
    else:
        raise ValueError("rounding must be floor or nearest")
    u, v = q[..., 0], q[..., 1]
    inside = ok & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (v >= 0) & (u < m.shape[1]) & (v < m.shape[0])
    out = np.full(shape, PIXEL_UNKNOWN, np.uint8)
    out[inside] = m[v[inside].astype(np.intp), u[inside].astype(np.intp)]
    return out


@dataclass(frozen=True)
class Rays:
    background: np.ndarray
    foreground: np.ndarray

    @property
    def available(self):
        return (self.background > 0) | (self.foreground > 0)

    @property
    def observed_empty(self):
        return self.background > 0

    @property
    def hull(self):
        # This is a permissive candidate domain, not proven occupancy.
        return ~self.observed_empty


def fuse_rays(projected, shape):
    """Fuse explicit image labels. One background ray excludes its cells.

    Foreground rays only say some material exists along the ray, so another
    view's background ray is not a per-cell contradiction. Upstream mutually
    contradictory pixel observations must be marked unknown before fusion.
    """
    bg, fg = np.zeros(shape, np.uint32), np.zeros(shape, np.uint32)
    for vote in projected:
        a = np.asarray(vote)
        if a.shape != bg.shape or a.dtype.kind not in "iu" or not np.isin(a, (0, 1, 2)).all():
            raise ValueError("projected labels must match the grid shape and use 0, 1, 2")
        bg += a == PIXEL_BACKGROUND
        fg += a == PIXEL_FOREGROUND
    return Rays(bg, fg)


@dataclass(frozen=True)
class VolumeStates:
    labels: np.ndarray
    candidate_conflict: np.ndarray


def volume_states(rays, candidate, *, inferred_empty=None, candidate_visible=None):
    """Keep evidence distinct from hypotheses; never silently modify geometry.

    Inferred removals require an explicit caller hypothesis. Candidate surfaces
    are model predictions only. Unsupported and unavailable cells stay unknown.
    A candidate occupying observed-empty space is separately reported.
    """
    shape = rays.background.shape
    if rays.foreground.shape != shape:
        raise ValueError("ray arrays must match")
    model = _bool(candidate, shape, "candidate")
    inferred = np.zeros(shape, bool) if inferred_empty is None else _bool(inferred_empty, shape, "inferred_empty")
    visible = np.zeros(shape, bool) if candidate_visible is None else _bool(candidate_visible, shape, "candidate_visible")
    if np.any(inferred & model) or np.any(visible & ~model):
        raise ValueError("inferred empty and candidate surface must agree with candidate")
    labels = np.full(shape, UNKNOWN, np.uint8)
    labels[inferred & rays.available] = INFERRED_EMPTY
    labels[visible & (rays.foreground > 0)] = CANDIDATE_SURFACE
    labels[rays.observed_empty] = OBSERVED_EMPTY
    return VolumeStates(labels, model & rays.observed_empty)
