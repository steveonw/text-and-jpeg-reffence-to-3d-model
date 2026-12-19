"""H9: two isolated design-guide profiles, fixed registration and review gate.

The guide masks/cameras are user/designer hypotheses, not metric observations.
A front/side intersection constrains a rounded candidate, not hidden truth.
The caller owns segmentation, fixed anchor registration, joining and audits.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import distance_transform_edt,map_coordinates


def signed_mask(mask):
    m=np.asarray(mask)
    if m.ndim!=2 or m.dtype!=bool or not m.any() or m.all():raise ValueError('need nontrivial boolean silhouette')
    return distance_transform_edt(m)-distance_transform_edt(~m)


def sample_profile(sdf,u,v,scale):
    """Sample positive-inside silhouette distance in positive model units."""
    a=np.asarray(sdf,float);u,v=np.broadcast_arrays(np.asarray(u,float),np.asarray(v,float))
    if a.ndim!=2 or not np.isfinite(a).all() or not np.isfinite(u).all() or not np.isfinite(v).all() or not np.isfinite(scale) or scale<=0:raise ValueError('invalid profile calibration')
    return map_coordinates(a,[v.ravel()-.5,u.ravel()-.5],order=1,mode='constant',cval=-max(a.shape)).reshape(u.shape)/scale


def rounded_intersection(front,side,edge):
    """Positive-inside intersection with rounded cross-section edges.

    No extrapolation outside either silhouette. Both profiles in units of
    model height, positive inside. Edge=0 is a hard intersection.
    """
    a,b=np.broadcast_arrays(np.asarray(front,float),np.asarray(side,float))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(edge) or edge<0:raise ValueError('invalid intersection')
    x=edge-a;y=edge-b
    return edge-np.hypot(np.maximum(x,0),np.maximum(y,0))-np.minimum(np.maximum(x,y),0)


def blend_profile(front,guide,weight):
    a,b=np.broadcast_arrays(np.asarray(front,float),np.asarray(guide,float))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(weight) or not 0<=weight<=1:raise ValueError('invalid design blend')
    return (1-weight)*a+weight*b


def width_scale(z,center,scale):
    z=np.asarray(z,float)
    if not np.isfinite(z).all() or not np.isfinite(center) or not np.isfinite(scale) or scale<=0:raise ValueError('invalid thickness hypothesis')
    return center+(z-center)/scale


def fixed_anchor_transform(pixels,anchor_px,anchor_world,scale):
    """Map image coordinate into fixed 2D plane (right & up), no fit to candidate."""
    p=np.asarray(pixels,float);a=np.asarray(anchor_px,float);w=np.asarray(anchor_world,float)
    if p.ndim<1 or p.shape[-1]!=2 or a.shape!=(2,) or w.shape!=(2,) or not np.isfinite(p).all() or not np.isfinite(a).all() or not np.isfinite(w).all() or not np.isfinite(scale) or scale<=0:raise ValueError('invalid anchor')
    return w+(p-a)*np.array([1,-1])/scale


def route_review(*,guide_qc,geometry_qc,fit_gain,held_gain,whole_gain,fit_gap_delta,held_gap_delta,minimum_fit=.005,minimum_held=.005,whole_tolerance=.005):
    """Explicit design review only; no auto delivery or physical authorization."""
    ts=(minimum_fit,minimum_held,whole_tolerance)
    if not np.isfinite(ts).all() or min(ts)<0:raise ValueError('invalid review thresholds')
    finite=lambda v:v is not None and np.isfinite(v)
    gates=dict(guide_qc=guide_qc is True,geometry_qc=geometry_qc is True,fit_benefit=bool(finite(fit_gain) and fit_gain>=minimum_fit),held_benefit=bool(finite(held_gain) and held_gain>=minimum_held),whole_nonregression=bool(finite(whole_gain) and whole_gain>=-whole_tolerance),fit_gap=bool(finite(fit_gap_delta) and fit_gap_delta<=0),held_gap=bool(finite(held_gap_delta) and held_gap_delta<=0))
    return dict(gates=gates,review_pass=all(gates.values()),route='design_candidate_for_review' if all(gates.values()) else 'retain_source_candidate_held',physical_repair_authorized=False,automatic_promotion=False)
