"""09A.10 bounded comparative-scale occupancy brush, experimental only.

A user-supplied stroke describes a cross-section axis, interval, transverse
window, expected component count and operation. Candidate donor sections are
hypotheses, not source geometry. No truth access or default editor changes.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from fixture_views import N,AXES,read_packet,packet_digest
from fixture_hypotheses import require
from fixture_edits import (LIMIT,hash_grid,json_hash,constraints,make_proposal,
                           verify_proposal,commit,rollback,hits)
from spot_range import KIND,rank_pixels,rays

METHODS=('fixed','caliper','fitted')
DONOR_DISTANCE=6
DONORS_PER_SIDE=3
# Only these lack-of-authority conditions can be tolerated by a separate
# reversible preview. Not a commit. Every other historical veto stays active.
PREVIEW_ONLY={'subtraction_without_observed_empty_evidence','addition_without_measured_hit','no_observed_improvement'}

def read(p):return json.loads(Path(p).read_bytes())

def validate_stroke(s):
    require(type(s) is dict and set(s)=={'version','axis','across','start','stop','cross_lo','cross_hi','parts','operation'} and type(s['version']) is int and s['version']==1,'Invalid brush stroke')
    a,b=s['axis'],s['across'];lo,hi=s['cross_lo'],s['cross_hi']
    require(type(a) is int and type(b) is int and a in range(3) and b in range(3) and a!=b,'Bad stroke axes')
    start,stop=s['start'],s['stop']
    require(type(start) is int and type(stop) is int and 0<=start<stop<=N and stop-start<=12,'Bad longitudinal bounds')
    require(type(lo) is list and type(hi) is list and len(lo)==len(hi)==2 and all(type(i) is int for i in lo+hi) and all(0<=l<h<=N and h-l<=56 for l,h in zip(lo,hi)),'Bad transverse bounds')
    require(type(s['parts']) is int and s['parts'] in (1,2) and s['operation'] in ('subtract','add','both'),'Invalid brush operation or part count')
    return a,b,next(i for i in range(3) if i not in (a,b))

def stroke_mask(s):
    axes=validate_stroke(s);m=np.zeros((N,)*3,bool)
    v=m.transpose(axes);lo,hi=s['cross_lo'],s['cross_hi']
    v[s['start']:s['stop'],lo[0]:hi[0],lo[1]:hi[1]]=True
    return m

def section_parts(section,s):
    lo,hi=s['cross_lo'],s['cross_hi'];window=section[lo[0]:hi[0],lo[1]:hi[1]]
    labels,n=ndi.label(window)
    if n!=s['parts']:return None
    parts=[]
    for k in range(1,n+1):
        pts=np.argwhere(labels==k)
        if len(pts)<4 or (pts.min(0)==0).any() or (pts.max(0)==np.array(window.shape)-1).any():return None
        l=pts.min(0);h=pts.max(0)+1
        if min(h-l)<2:return None
        template=(labels==k)[l[0]:h[0],l[1]:h[1]].copy()
        bounds=np.stack([l+lo,h+lo])
        parts.append(dict(bounds=bounds,center=(bounds[0]+bounds[1])/2,
            extent=bounds[1]-bounds[0],centroid=pts.mean(0)+lo+.5,template=template))
    parts.sort(key=lambda p:float(p['center'][0]))
    if n==2 and parts[0]['bounds'][1,0]>=parts[1]['bounds'][0,0]:return None
    return parts

def donors(base,s):
    v=base.transpose(validate_stroke(s));start,stop=s['start'],s['stop']
    left=[];right=[]
    # Require contiguous, comparable neighboring sections: do not skip a
    # fused palm, cut edge, clipped component, or absent region to find donors.
    for indices,side in [(range(start-1,max(-1,start-DONOR_DISTANCE-1),-1),left),
                         (range(stop,min(N,stop+DONOR_DISTANCE)),right)]:
        for i in indices:
            p=section_parts(v[i],s)
            if p is None:break
            side.append((i,p))
            if len(side)==DONORS_PER_SIDE:break
    if not left or not right:return None,'missing_bracketing_donors'
    rows=sorted(left+right,key=lambda p:p[0])
    for (i,a),(j,b) in zip(rows,rows[1:]):
        span=j-i
        for p,q in zip(a,b):
            if np.max(np.abs(q['center']-p['center']))>2*span or np.max(np.abs(q['extent']-p['extent']))>3*span or np.any(np.maximum(p['extent'],q['extent'])>2.5*np.minimum(p['extent'],q['extent'])):
                return None,'incompatible_donor_profiles'
    return rows,None

def metrics(parts):
    return np.array([np.r_[p['center'],p['extent']] for p in parts],float)

def estimate_section(rows,k,s,method):
    left=[r for r in rows if r[0]<s['start']];right=[r for r in rows if r[0]>=s['stop']]
    l,lp=left[-1];r,rp=right[0];t=(k-l)/(r-l)
    nearest=lp if k-l<=r-k else rp
    if method=='fixed':return metrics(lp),lp,'fixed_left_stamp'
    linear=(1-t)*metrics(lp)+t*metrics(rp)
    if method=='caliper':return linear,nearest,'bracketed_linear_caliper'
    samples=np.stack([metrics(p) for _,p in rows]);xx=np.array([i for i,_ in rows],float)
    if len(rows)<4:return linear,nearest,'linear_fallback'
    # Least-squares quadratic in normalized longitudinal coordinates. Bound
    # the fit to observed donor envelope +/- one cell; no tip extrapolation.
    origin=(l+r)/2;scale=max(1.,(xx.max()-xx.min())/2)
    u=(xx-origin)/scale;uq=(k-origin)/scale
    design=np.stack([np.ones_like(u),u,u*u],axis=1)
    coef=np.linalg.lstsq(design,samples.reshape(len(rows),-1),rcond=None)[0]
    pred=(np.array([1,uq,uq*uq])@coef).reshape(linear.shape)
    pred=np.clip(pred,samples.min(0)-1,samples.max(0)+1)
    pred[:,2:]=np.maximum(pred[:,2:],2)
    return pred,nearest,'bounded_quadratic_profile'

def stamp(target,est,templates,s):
    parts=[];lo=np.array(s['cross_lo']);hi=np.array(s['cross_hi'])
    for vals,p in zip(est,templates):
        extent=np.maximum(2,np.rint(vals[2:]).astype(int))
        lower=np.rint(vals[:2]-extent/2).astype(int);upper=lower+extent
        # A clipped section is not an intact donor/fit; keep original instead.
        if np.any(lower<lo) or np.any(upper>hi):return None
        src=p['template'];ux=np.minimum(src.shape[0]-1,np.floor((np.arange(extent[0])+.5)*src.shape[0]/extent[0]).astype(int))
        uz=np.minimum(src.shape[1]-1,np.floor((np.arange(extent[1])+.5)*src.shape[1]/extent[1]).astype(int))
        a=np.zeros_like(target);a[lower[0]:upper[0],lower[1]:upper[1]]=src[np.ix_(ux,uz)]
        parts.append(a)
    if len(parts)==2 and np.any(ndi.binary_dilation(parts[0])&parts[1]):return None
    return np.logical_or.reduce(parts)

def suggest(base,s,method):
    require(base.shape==(N,)*3 and base.dtype==bool and base.any() and method in METHODS,'Bad brush input')
    axes=validate_stroke(s);info=dict(method=method,provenance='candidate_only',state='unresolved',reason=None,sections=[])
    rows,reason=donors(base,s)
    if rows is None:info['reason']=reason;return base.copy(),info
    info['donors']=[dict(section=i,parts=[dict(center=p['center'].tolist(),width=float(p['extent'][0]),thickness=float(p['extent'][1]),centroid=p['centroid'].tolist()) for p in ps]) for i,ps in rows]
    result=base.copy();a=result.transpose(axes);window=stroke_mask(s).transpose(axes)
    for i in range(s['start'],s['stop']):
        est,templates,kind=estimate_section(rows,i,s,method)
        target=stamp(a[i],est,templates,s)
        if target is None:
            info['reason']='clipped_or_overlapping_fit';return base.copy(),info
        info['sections'].append(dict(section=i,fit=kind,parts=[dict(center=v[:2].tolist(),width=float(v[2]),thickness=float(v[3])) for v in est]))
        old=a[i].copy();op=s['operation']
        proposal=(old&target) if op=='subtract' else (old|target) if op=='add' else target
        a[i][window[i]]=proposal[window[i]]
    n=int((base!=result).sum())
    if n>LIMIT:info['reason']='cell_budget_exceeded';return base.copy(),info
    info.update(state='hypothesis_only' if n else 'no_change',changed_cells=n,reason=None)
    return result,info

def load_case(p):
    p=Path(p);require(not p.is_symlink() and {x.name for x in p.iterdir()}=={'packet','stroke.json'} and not (p/'stroke.json').is_symlink(),'Unexpected brush case contents')
    axis,b,obs=read_packet(p/'packet',allow_unknown=True);s=read(p/'stroke.json');validate_stroke(s)
    return axis,b,obs,s

def context(p,range_doc):
    axis,b,obs,s=load_case(p)
    ev=constraints(axis,b,obs,range_doc,json_hash([packet_digest(Path(p)/'packet'),s,range_doc]))
    return b,ev,s

def range_plan(p,raws,quota=16):
    require(quota==16,'Pilot quota is 16')
    b,e,s=context(p,dict(version=1,kind=KIND,samples=[]))
    depth=validate_stroke(s)[2];v='xyz'[depth]+'+'
    roi=stroke_mask(s)
    diff=np.logical_or.reduce([r!=b for r in raws.values()])
    # Candidate hypothesis disagreements + exact initial mask contradiction.
    # Same requests and replies across all methods. No source depth.
    dim='xyz'.index(e.axis);missing=e.foreground&~b.any(dim)
    mismatch=(b&e.free)|np.broadcast_to(np.expand_dims(missing,dim),b.shape)
    score=10*rays(diff,v).sum(2)+4*rays(mismatch&roi,v).sum(2)+.01*rays(roi,v).sum(2)
    allowed=rays(roi,v).any(2)
    if allowed.sum()<quota:allowed=np.ones((N,N),bool)
    xy,_=rank_pixels(score,allowed,quota)
    return dict(camera=v,pixels=xy,quota=quota)

def validate_target(base,result,s):
    require(result.shape==base.shape and result.dtype==bool,'Invalid target grid')
    require(not np.any((base!=result)&~stroke_mask(s)),'Changed cell outside stroke')
    require(int((base!=result).sum())<=LIMIT,'Brush exceeded cell budget')
    require(not (s['operation']=='add' and np.any(base&~result)) and not (s['operation']=='subtract' and np.any(result&~base)),'Brush changed wrong sign')

def candidates(base,ev,s,raw=None):
    # Evidence-only arm uses entire stroke, no inferred shape restriction.
    roi=stroke_mask(s);rm=base&ev.free&~ev.protected&roi;add=~base&ev.occupied&~ev.free&roi
    if raw is not None:
        validate_target(base,raw,s);rm&=~raw;add&=raw
    if s['operation']=='add':rm[:]=False
    if s['operation']=='subtract':add[:]=False
    return dict(all=(base&~rm)|add,subtract=base&~rm,add=base|add)

def verified(base,ev,s,raw=None):
    options=[];eligible=[]
    for name,result in candidates(base,ev,s,raw).items():
        if int((base!=result).sum())>LIMIT:
            options.append(dict(id=name,skipped='cell_budget'));continue
        validate_target(base,result,s)
        p=make_proposal(base,result,ev,name);_,v=verify_proposal(base,p,ev)
        options.append(dict(id=name,proposal=p,verdict=v))
        if v['eligible']:
            gain=sum(v['before'].values())-sum(v['after'].values())
            eligible.append((-gain,int((base!=result).sum()),name,p))
    if not eligible:return base.copy(),dict(choice='none',options=options,journal=None)
    _,_,name,p=min(eligible)
    a,j=commit(base,p,ev);require(np.array_equal(rollback(a,j),base),'Verified rollback failed')
    return a,dict(choice=name,options=options,journal=j)

def preview(base,raw,ev,s):
    validate_target(base,raw,s)
    _,v=verify_proposal(base,make_proposal(base,raw,ev,'preview_preflight_only'),ev)
    fatal=sorted(set(v['reasons'])-PREVIEW_ONLY)
    if fatal:return base.copy(),dict(status='blocked_or_no_change',reasons=fatal,preflight=v,journal=None)
    payload=dict(kind='inferred_preview_v1',base_sha256=hash_grid(base),result_sha256=hash_grid(raw),
         evidence_sha256=ev.identity,stroke_sha256=json_hash(s),removed=hits(base&~raw),added=hits(~base&raw),
         unsupported_removals=int((base&~raw&~ev.free).sum()),unsupported_additions=int((~base&raw&~ev.occupied).sum()))
    journal=dict(payload=payload,sha256=json_hash(payload))
    require(np.array_equal(undo_preview(raw,journal),base),'Preview rollback failed')
    return raw.copy(),dict(status='inferred_preview_not_commit',reasons=v['reasons'],preflight=v,journal=journal)

def undo_preview(current,journal):
    require(type(journal) is dict and set(journal)=={'payload','sha256'},'Invalid preview journal')
    p=journal['payload'];require(p['kind']=='inferred_preview_v1' and journal['sha256']==json_hash(p) and hash_grid(current)==p['result_sha256'],'Stale/tampered preview')
    require(type(p['removed']) is list and type(p['added']) is list and all(type(i) is int and 0<=i<N**3 for i in p['removed']+p['added']) and len(set(p['removed']+p['added']))==len(p['removed'])+len(p['added'])<=LIMIT,'Invalid preview cells')
    a=current.copy()
    require(not a.ravel()[p['removed']].any() and a.ravel()[p['added']].all(),'Preview undo precondition failed')
    a.ravel()[p['removed']]=True;a.ravel()[p['added']]=False
    require(hash_grid(a)==p['base_sha256'],'Preview rollback hash mismatch')
    return a
