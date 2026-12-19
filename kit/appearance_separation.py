"""H8: protected illumination fit, same-camera shared reflectance alternatives.

Model is intentionally limited to diffuse grayscale controlled relighting.
No target normal/depth map is used. Material-compatible is not a proof of
paint, and a selected shape is an inferred review hypothesis only.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import binary_fill_holes,binary_erosion
from relief_fusion import mae,shape_ok,select
VERSION="H8-protected-relight-v1"

def vertex_intensity(normals,albedo,axes,params):
    n=np.asarray(normals,float);a=np.asarray(albedo,float);ax=np.asarray(axes,float);q=np.asarray(params,float)
    if n.ndim!=2 or n.shape[1]!=3 or a.shape!=(len(n),) or ax.shape!=(3,3) or q.shape!=(4,) or not all(np.isfinite(x).all() for x in (n,a,ax,q)) or np.any((a<0)|(a>1)) or q[0]<0:raise ValueError("bad light/material")
    v=255*a*np.clip(q[0]+np.maximum(0,(n@ax.T)@q[1:]),0,1)
    return np.repeat(v[:,None],3,axis=1).astype('f4')

def pixel_prediction(normal,albedo,p):
    return 255*np.asarray(albedo,float)*np.clip(float(p[0])+np.maximum(0,np.asarray(normal,float)@np.asarray(p[1:],float)),0,1)

def fit_light(normals,albedo,target,train,check,policy):
    """Use only protected samples. Check is evaluated after fitting.
    Input normal/albedo are scaffold-rendered maps, not observed truth.
    A direct candidate-render QC should additionally check approximation.
    """
    n,a,y,train,check=map(np.asarray,(normals,albedo,target,train,check))
    if n.shape!=(*a.shape,3) or a.shape!=y.shape or train.shape!=a.shape or check.shape!=a.shape or train.dtype!=bool or check.dtype!=bool or np.any(train&check) or not (np.isfinite(n).all() and np.isfinite(a).all() and np.isfinite(y).all()) or np.any((a<0)|(a>1)):raise ValueError("invalid protected light samples")
    idx=np.flatnonzero(train)
    if len(idx)<100 or check.sum()<50:return dict(qualified=False,reason="insufficient_protected_support",params=None)
    if len(idx)>policy['samples']:idx=idx[np.linspace(0,len(idx)-1,policy['samples'],dtype=int)]
    nn=n.reshape(-1,3)[idx];aa=a.ravel()[idx];yy=y.ravel()[idx]
    lo,hi=policy['ambient_bounds'];v=policy['vector_bound'];bounds=([lo,-v,-v,-v],[hi,v,v,v])
    def residual(p):return pixel_prediction(nn,aa,p)-yy
    trials=[]
    for x in ([.25,0,0,.65],[.25,-.45,-.25,.4],[.25,.45,.25,.4]):
        z=least_squares(residual,x,bounds=bounds,loss='soft_l1',f_scale=2,max_nfev=70)
        trials.append((float(np.mean(np.abs(residual(z.x)))),z.x))
    _,p=min(trials,key=lambda z:z[0]);size=float(np.linalg.norm(p[1:]));pred=pixel_prediction(n,a,p)
    tr=mae(y,pred,train);ch=mae(y,pred,check)
    ok=policy['min_direction_norm']<=size<=policy['max_direction_norm'] and tr<=policy['max_fit_mae'] and ch<=policy['max_check_mae']
    return dict(qualified=bool(ok),reason="protected_light_fit" if ok else "protected_light_disagreement",params=p.tolist(),train_mae=tr,check_mae=ch,light_norm=size,train_samples=int(train.sum()),check_samples=int(check.sum()))

def light_diversity(parameters,min_singular=.18,min_angle=35.):
    p=np.asarray(parameters,float)
    if p.ndim!=2 or p.shape[1]!=4 or len(p)<3 or not np.isfinite(p).all():return dict(qualified=False,reason="need_three_independent_lights")
    v=p[:,1:];mag=np.linalg.norm(v,axis=1)
    if np.min(mag)<1e-8:return dict(qualified=False,reason="zero_light_direction")
    d=v/mag[:,None];sv=np.linalg.svd(d,compute_uv=False);angle=float(np.degrees(np.arccos(np.clip((d@d.T).min(),-1,1))))
    return dict(qualified=bool(sv[-1]>=min_singular and angle>=min_angle),reason="independent_light_directions" if sv[-1]>=min_singular and angle>=min_angle else "insufficient_light_diversity",min_singular=float(sv[-1]),max_angle_deg=angle)

def fixed_support(target_masks,base_mask,roi,visible,base_stack,minimum=12):
    tm=np.asarray(target_masks);b,r,v=map(np.asarray,(base_mask,roi,visible));p=np.asarray(base_stack)
    if tm.ndim!=3 or len(tm)<3 or p.shape!=tm.shape or any(x.shape!=tm.shape[1:] or x.dtype!=bool for x in (b,r,v)) or tm.dtype!=bool or not np.isfinite(p).all():raise ValueError("bad relit support")
    return binary_erosion(tm.all(0)&b,iterations=3)&r&binary_erosion(v,iterations=1)&(p.min(0)>=minimum)

def enclosed_background_count(target_mask,base_mask,roi):
    target,base,r=map(np.asarray,(target_mask,base_mask,roi))
    if target.ndim!=2 or any(x.shape!=target.shape or x.dtype!=bool for x in (target,base,r)):raise ValueError("bad mask")
    return int((binary_fill_holes(target)&~target&base&r).sum())

def shared_reflectance_loo(observed,predicted,support,alpha_bounds=(.45,1.8)):
    """Fit one albedo multiplier per pixel using other lights only.
    Evaluate on the held-back light; repeat across lights. These lights
    constrain appearance under known controlled acquisition, not metric
    depths. A separate material map for every light is forbidden.
    """
    y,p,s=map(np.asarray,(observed,predicted,support))
    lo,hi=alpha_bounds
    if y.ndim<2 or y.shape!=p.shape or y.shape[1:]!=s.shape or s.dtype!=bool or len(y)<2 or not np.isfinite(y).all() or not np.isfinite(p).all() or not (0<lo<=1<=hi) or np.any(y<0) or np.any(p<0):raise ValueError("invalid relit intensities")
    if not s.any():return None
    y=y[:,s].astype(float);p=p[:,s].astype(float);errors=[]
    for i in range(len(y)):
        keep=np.arange(len(y))!=i
        ratio=np.clip((p[keep]*y[keep]).sum(0)/np.maximum((p[keep]**2).sum(0),1e-8),lo,hi)
        errors.append(float(np.abs(y[i]-np.clip(ratio*p[i],0,255)).mean()))
    ratio=np.clip((p*y).sum(0)/np.maximum((p*p).sum(0),1e-8),lo,hi)
    return dict(mae=float(np.mean(errors)),per_light=errors,median_ratio=float(np.median(ratio)),material_deviation=float(np.mean(np.abs(ratio-1))),pixels=int(s.sum()))

def relative_gain(base,trial,policy):
    if base is None or trial is None:return None
    if any(t>b+policy['per_light_regression'] for b,t in zip(base['per_light'],trial['per_light'])) or trial['mae']>policy['max_candidate_mae']:return None
    return base['mae']-trial['mae']

def route_relief(records,specs,policy):
    # Visible background inside an enclosed target foreground component
    # is negative-space evidence, never explained as material. Fixed-connectivity
    # relief bank cannot repair a through-opening, so route to review.
    if any(v.get('camera_supported') and v.get('enclosed_background_pixels',0)>=policy['min_enclosed_background_pixels'] for v in records.values()):
        return dict(selected=None,reason="negative_space_requires_geometry_review",best={},passing=[],physical_repair_authorized=False)
    if not any(v.get('usable') and v.get('camera_supported') for v in records.values()):
        return dict(selected=None,reason="no_qualified_relight_stack",best={},passing=[],physical_repair_authorized=False)
    z=select(records,specs,policy)
    if not z['selected'] and all((v.get('baseline_mae') or 0)<policy['min_baseline_mae'] for v in records.values() if v.get('usable') and v.get('camera_supported')):
        z['reason']="unchanged_geometry_material_compatible"
    return z
