"""NS.25 read-only transfer triage for registered artwork and model rasters.

All masks are hypotheses, including exact background. Tolerance is a sensitivity
sweep, not calibrated registration uncertainty. A source z-buffer is not target
range. This module never returns edit authorization or a 3D target.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

def _mask(a, shape=None):
    a = np.asarray(a)
    if a.ndim != 2 or not a.size or a.dtype != np.bool_ or (shape is not None and a.shape != shape):
        raise ValueError("nonempty matching 2D boolean masks required")
    return a

def _distance_to(mask):
    # EDT on an all-ones array otherwise invents a zero outside the raster.
    return ndi.distance_transform_edt(~mask) if mask.any() else np.full(mask.shape, np.inf)

@dataclass(frozen=True)
class Triage:
    source: np.ndarray
    consensus_foreground: np.ndarray
    consensus_background: np.ndarray
    uncertain: np.ndarray
    excess: np.ndarray
    missing: np.ndarray
    appearance: np.ndarray
    tolerance: int

def triage(source, hypotheses, tolerance=2, *, available=None):
    """Conservative interior disagreements across all supplied mask variants.

    Withhold border rays and rays within tolerance of unavailable reference
    pixels. No assumption that separately derived masks are independent views.
    """
    p = _mask(source)
    variants = [_mask(m, p.shape) for m in hypotheses]
    if len(variants) < 2:
        raise ValueError("two or more mask hypotheses required")
    if type(tolerance) is not int or not 0 <= tolerance <= 32:
        raise ValueError("integer tolerance 0..32 required")
    a = np.ones_like(p) if available is None else _mask(available, p.shape)
    fg = np.logical_and.reduce(variants) & a
    bg = ~np.logical_or.reduce(variants) & a
    interior = np.ones_like(p)
    if tolerance:
        interior[:tolerance] = interior[-tolerance:] = False
        interior[:, :tolerance] = interior[:, -tolerance:] = False
    interior &= _distance_to(~a) > tolerance
    pf = _distance_to(~p) > tolerance
    pb = _distance_to(p) > tolerance
    rf = _distance_to(~fg) > tolerance
    rb = _distance_to(~bg) > tolerance
    excess = pf & rb & interior
    missing = pb & rf & interior
    appearance = pf & rf & interior
    uncertain = ~(fg | bg) | ~interior
    return Triage(p.copy(), fg, bg, uncertain, excess, missing, appearance, tolerance)

def summarize(result, window, reference_rgb, source_rgb):
    """Counts of image rays only; color MAE only on common interior foreground."""
    w = _mask(window, result.source.shape)
    r, s = np.asarray(reference_rgb), np.asarray(source_rgb)
    if r.shape != (*w.shape, 3) or s.shape != r.shape or r.dtype != np.uint8 or s.dtype != np.uint8:
        raise ValueError("matching RGB uint8 required")
    app = result.appearance & w
    p = result.source & w
    f = result.consensus_foreground & w
    b = result.consensus_background & w
    def n(x): return int(np.count_nonzero(x))
    return {"window_pixels": n(w), "source_foreground": n(p), "consensus_foreground": n(f),
            "mask_disagreement_or_unavailable": n(w & ~(f | b)),
            "withheld_or_border": n(w & result.uncertain),
            "excess": n(w & result.excess), "missing": n(w & result.missing),
            "shared_interior": n(app),
            "rgb_mae": float(np.abs(r[app].astype(float)-s[app]).mean()) if app.any() else None,
            "authorized": False}

def axis_groups(directions, angular_tolerance_deg=0.01):
    """Group opposite and repeated unit view directions; not a vote count."""
    d=np.asarray(directions, dtype=float)
    if d.ndim != 2 or d.shape[1] != 3 or not np.isfinite(d).all() or not np.allclose(np.linalg.norm(d,axis=1),1,atol=1e-7,rtol=0):
        raise ValueError("unit view directions required")
    if not np.isfinite(angular_tolerance_deg) or not 0 <= angular_tolerance_deg < 1:
        raise ValueError("angular tolerance must be in [0,1)")
    groups=[]
    threshold=np.cos(np.deg2rad(angular_tolerance_deg))-1e-14
    for k,v in enumerate(d):
        for g in groups:
            if all(abs(v@d[j])>=threshold for j in g):
                g.append(k);break
        else: groups.append([k])
    return groups

def probe(result, depth, row, col):
    """A pixel witness. The depth is explicitly SOURCE ONLY, never target."""
    if type(row) is not int or type(col) is not int or not (0<=row<result.source.shape[0] and 0<=col<result.source.shape[1]):
        raise ValueError("invalid pixel")
    z=np.asarray(depth)
    if z.shape!=result.source.shape or np.any(np.isinf(z)) or not np.array_equal(np.isfinite(z),result.source):
        raise ValueError("source depth/mask mismatch")
    if result.excess[row,col]: label="provisional_excess"
    elif result.missing[row,col]: label="provisional_missing"
    elif result.appearance[row,col]: label="common_foreground"
    else: label="unresolved"
    return {"row":row,"column":col,"diagnostic":label,
            "source_visible_depth":float(z[row,col]) if result.source[row,col] else None,
            "target_depth":None,"authorized":False}
