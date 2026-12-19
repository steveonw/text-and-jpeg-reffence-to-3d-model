"""Bounded multi-image relief proposals; inferred only, never measured depth.

A fixed local bank of compact signed surface moves is evaluated against each
registered fit image independently under an explicitly declared rendering
model. Cache identity includes all that view's inputs and the candidate bank.
The caller supplies a renderer/geometry guards; no auto-promotion.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json,itertools
import numpy as np
from scipy.ndimage import binary_erosion
from hybrid_stage import box_membership, scope_boxes, view_score
from render_brush import eligible_vertices, face_guard

VERSION="H7-relief-bank-v1"
def content_id(*values):
    h=hashlib.sha256()
    for v in values:
        if isinstance(v,np.ndarray):
            x=np.ascontiguousarray(v)
            b=json.dumps([x.dtype.str,x.shape],separators=(',',':')).encode()+b'\0'+x.tobytes()
        elif isinstance(v,bytes):b=v
        else:b=json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
        h.update(len(b).to_bytes(8,'big'));h.update(b)
    return h.hexdigest()

def candidate_specs(xs,ys,radii,amplitudes):
    arr=[xs,ys,radii,amplitudes]
    if any(not len(v) or not np.isfinite(v).all() for v in arr) or any(r<=0 for r in radii) or any(a==0 for a in amplitudes):raise ValueError("invalid candidate bank")
    return [dict(id=f"B{i:03d}",center=[float(x),float(y)],radius=float(r),amplitude=float(a))
            for i,(x,y,r,a) in enumerate(itertools.product(*arr))]

def compact_move(p,f,bounds,spec,*,axis=(0,0,1),fade=.02,cap=.018):
    """Fixed x/y chart, compact C2 radial support, one-ring boundary protection."""
    p=np.asarray(p);f=np.asarray(f);d=np.asarray(axis,float);c=np.asarray(spec['center'],float);r=float(spec['radius']);a=float(spec['amplitude'])
    if p.ndim!=2 or p.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not np.isfinite(p).all() or c.shape!=(2,) or d.shape!=(3,) or not np.isfinite([*d,*c,r,a,fade,cap]).all() or min(r,fade,cap)<=0 or abs(a)>cap or not np.linalg.norm(d)>0:raise ValueError("invalid relief move")
    dist=np.linalg.norm(p[:,:2]-c,axis=1)/r;t=np.maximum(0,1-dist);w=t**4*(1+4*dist)
    edge=np.zeros(len(p))
    for lo,hi in scope_boxes(bounds):
        v=np.clip(np.min(np.minimum(p-lo,hi-p),axis=1)/fade,0,1);edge=np.maximum(edge,v*v*(3-2*v))
    ok=eligible_vertices(p,f,bounds);w*=edge*ok
    q=p.copy();active=w>0;q[active]=(p[active]+(a*w[active])[:,None]*(d/np.linalg.norm(d))).astype(p.dtype)
    if not active.any() or np.any(np.linalg.norm(q-p,axis=1)>cap+1e-8) or not box_membership(q,bounds)[active].all() or not face_guard(p,q,f):return None
    return q

def normals(points,faces):
    p=np.asarray(points,float);f=np.asarray(faces)
    a,b,c=p[f.T];cross=np.cross(b-a,c-a);n=np.zeros_like(p)
    for i in range(3):np.add.at(n,f[:,i],cross)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)

def clay_colors(n,axes,light,*,ambient=.32,diffuse=.65,white=235):
    x=np.asarray(light,float);ax=np.asarray(axes,float)
    if x.shape!=(3,) or ax.shape!=(3,3) or not np.isfinite([*x,*ax.ravel(),ambient,diffuse,white]).all() or np.linalg.norm(x)==0 or min(ambient,diffuse,white)<0 or white>255:raise ValueError("invalid light")
    value=np.clip(ambient+diffuse*np.maximum(0,(n@ax.T)@(x/np.linalg.norm(x))),0,1)*white
    return np.repeat(value[:,None],3,axis=1).astype('f4')

def stable_support(target,base,roi,visible):
    t,b,r,v=map(np.asarray,(target,base,roi,visible))
    if t.ndim!=2 or any(a.shape!=t.shape or a.dtype!=bool for a in (t,b,r,v)):raise ValueError("invalid masks")
    return binary_erosion(t&b,iterations=3)&r&binary_erosion(v,iterations=1)

def mae(target,render,support):
    a,b,m=map(np.asarray,(target,render,support))
    if a.ndim!=2 or a.shape!=b.shape or a.shape!=m.shape or m.dtype!=bool or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("invalid photometric score")
    return float(np.abs(a[m].astype(float)-b[m]).mean()) if m.any() else None

def view_record(*,target,baseline,mask,base_mask,roi,visible,anchors,proposals,policy,light_known):
    """Score one view; proposal iterator yields (id, gray, mask).
    All support is fixed from the starting scene and reference. No target
    depth, no mutable support, no other view or validation image.
    """
    s=stable_support(mask,base_mask,roi,visible)
    anchor=binary_erosion(mask&base_mask,iterations=3)&anchors&~roi
    am=mae(target,baseline,anchor);bm=mae(target,baseline,s)
    baseline_shape=view_score(mask,base_mask,roi)
    baseline_valid=bool(s.sum()>=policy['min_visible_pixels'] and am is not None and am<=policy['anchor_mae_max'] and light_known)
    reason="usable" if baseline_valid else "unknown_light_or_material" if not light_known else "insufficient_visible_support" if s.sum()<policy['min_visible_pixels'] else "protected_photometric_disagreement"
    rows={}
    for name,gray,actual in proposals:
        sh=view_score(mask,actual,roi)
        loss=mae(target,gray,s) if (s&~actual).sum()==0 else None
        gain=None if bm is None or loss is None else bm-loss
        rows[name]=dict(mae=loss,gain=gain,shape=sh)
    return dict(usable=baseline_valid,reason=reason,anchor_mae=am,baseline_mae=bm,support_pixels=int(s.sum()),anchor_pixels=int(anchor.sum()),baseline_shape=baseline_shape,rows=rows),s

def shape_ok(base,trial,p):
    return (base['roi_iou'] is not None and trial['roi_iou'] is not None and trial['roi_iou']>=base['roi_iou']-p['roi_iou_tolerance'] and
            trial['iou']>=base['iou']-p['whole_iou_tolerance'] and trial['covered_gap_pixels']<=base['covered_gap_pixels'])

def select(records,specs,policy):
    """Fuse only same-bank signed proposals supported by independent angles.
    Contradictory useful signs veto; neutral usable views guard nonregression.
    A positive result is an inferred review candidate, not physical truth.
    """
    bank={s['id']:s for s in specs}
    if not records or not bank or len(bank)!=len(specs):raise ValueError("empty or duplicate proposals")
    rows={k:v for k,v in records.items() if v.get('camera_supported')}
    usable={k:v for k,v in rows.items() if v['usable']}
    best={}
    for k,v in usable.items():
        vals=[(r['gain'],b) for b,r in v['rows'].items() if b in bank and r['gain'] is not None and shape_ok(v['baseline_shape'],r['shape'],policy)]
        if vals and v['baseline_mae']>=policy['min_baseline_mae']:
            score,b=max(vals,key=lambda z:(z[0],z[1]))
            if score>=policy['min_absolute_gain'] and score>=policy['min_relative_gain']*v['baseline_mae']:
                best[k]=dict(id=b,gain=score,sign=int(np.sign(bank[b]['amplitude'])))
    if policy['opposed_sign_veto'] and len({v['sign'] for v in best.values()})>1:
        return dict(selected=None,reason="opposite_sign_evidence",best=best,passing=[],physical_repair_authorized=False)
    def independent(a,b):
        d=abs((rows[a]['azimuth']-rows[b]['azimuth'])%180);return min(d,180-d)>=policy['min_direction_sep_deg']
    passes=[]
    for name in bank:
        if any(name not in v['rows'] or not shape_ok(v['baseline_shape'],v['rows'][name]['shape'],policy) for v in rows.values()):continue
        if any(v['rows'][name]['gain'] is None or v['rows'][name]['gain'] < -policy['no_supported_view_regression_mae'] for v in usable.values()):continue
        yes=[k for k,b in best.items() if usable[k]['rows'][name]['gain']>=max(policy['min_absolute_gain'],policy['min_fraction_per_view_best']*b['gain'])]
        if not any(independent(a,b) for i,a in enumerate(yes) for b in yes[i+1:]):continue
        passes.append(dict(id=name,support=sorted(yes),mean_gain=float(np.mean([v['rows'][name]['gain'] for v in usable.values()]))))
    passes.sort(key=lambda r:(-len(r['support']),-r['mean_gain'],r['id']))
    return dict(selected=passes[0]['id'] if passes else None,reason="review_candidate" if passes else "insufficient_consistent_multiview_relief",best=best,passing=passes,physical_repair_authorized=False)

def choose_silhouette(records,specs,policy,minimum_gain=.00007):
    views=[v for v in records.values() if v.get('camera_supported')]
    if not views:return None
    base=np.mean([v['baseline_shape']['roi_iou'] for v in views])
    out=[]
    for s in specs:
        k=s['id']
        if all(k in v['rows'] and shape_ok(v['baseline_shape'],v['rows'][k]['shape'],policy) for v in views):
            gain=float(np.mean([v['rows'][k]['shape']['roi_iou'] for v in views])-base)
            if gain>=minimum_gain:out.append((gain,k))
    return max(out)[1] if out else None
