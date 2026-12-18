"""09A.11 public-only brush hypothesis measurement policy (experimental).

Predicted first hits are candidate diagnostics, never source observations.
The only edits are produced by the unchanged evidence-only verifier.
"""
import itertools
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from fixture_views import AXES,N,project,packet_digest
from fixture_edits import hash_grid,json_hash,range_ray
from fixture_hypotheses import require
from comparative_brush import (METHODS,KIND,load_case,context,validate_stroke,stroke_mask,
                                donors,metrics,stamp,suggest,verified)
from spot_range import rays,priorities,rank_pixels,actionable
POLICIES=('legacy','candidate','disagreement','weighted','staged')
VIEWS=tuple(AXES)
BUDGET=16
PREFIX=4

def heldout(base,s):
    """Local interpolation validation on actual candidate donor sections.
    Never use missing/altered stroke sections or source truth as targets.
    Hold out interior donor sections only (two remaining bracketing sections).
    A good fit means donor consistency, not physical correctness.
    """
    rows,why=donors(base,s);report={m:dict(cells=0,wrong=0,sections=0) for m in METHODS}
    if rows is None or len(rows)<3:return report
    a=base.transpose(validate_stroke(s))
    for j in range(1,len(rows)-1):
        k,_=rows[j];train=rows[:j]+rows[j+1:];l,lp=rows[j-1];r,rp=rows[j+1]
        t=(k-l)/(r-l);linear=(1-t)*metrics(lp)+t*metrics(rp);near=lp if k-l<=r-k else rp
        xx=np.array([i for i,_ in train],float);vv=np.stack([metrics(p) for _,p in train])
        fitted=linear
        if len(train)>=4:
            o=(xx.max()+xx.min())/2;scale=max(1.,(xx.max()-xx.min())/2);u=(xx-o)/scale;q=(k-o)/scale
            design=np.stack([np.ones_like(u),u,u*u],1)
            coef=np.linalg.lstsq(design,vv.reshape(len(train),-1),rcond=None)[0]
            fitted=(np.array([1,q,q*q])@coef).reshape(linear.shape);fitted=np.clip(fitted,vv.min(0)-1,vv.max(0)+1);fitted[:,2:]=np.maximum(2,fitted[:,2:])
        lo,hi=s['cross_lo'],s['cross_hi'];window=np.s_[lo[0]:hi[0],lo[1]:hi[1]]
        for m,est,template in [('fixed',metrics(lp),lp),('caliper',linear,near),('fitted',fitted,near)]:
            p=stamp(a[k],est,template,s);truth=a[k][window];pred=np.zeros_like(truth) if p is None else p[window]
            # Normalize by occupied union, not a large empty crop.
            report[m]['cells']+=int((truth|pred).sum());report[m]['wrong']+=int((truth!=pred).sum());report[m]['sections']+=1
    return report

def hypotheses(base,s):
    raw={};reports={}
    for m in METHODS:raw[m],reports[m]=suggest(base,s,m)
    # Conservative variant changes only cells where all three raw brushes agree.
    agree=np.logical_and.reduce([a!=base for a in raw.values()])
    options={'no_change':base.copy(),**raw,'consensus':base^agree}
    fit=heldout(base,s);variants={};aliases={}
    for m,a in options.items():
        h=hash_grid(a);aliases.setdefault(h,[]).append(m);variants.setdefault(h,a)
    # One vote per distinct geometry; fit weighting may only prioritize a ray.
    weights={}
    for h,names in aliases.items():
        errors=[fit[m]['wrong']/max(1,fit[m]['cells']) for m in names if m in fit and fit[m]['sections']]
        weights[h]=1. if 'no_change' in names or not errors else max(.25,1/(1+4*min(errors)))
    return variants,dict(aliases=aliases,fit=fit,weights=weights,profiles=reports)

def allowed_views(views):
    require(type(views) in (list,tuple) and len(set(views))==len(views) and all(v in AXES for v in views),'Bad available cameras')
    return [v for v in VIEWS if v in views]

def sample_key(r):
    require(type(r) is dict and set(r)=={'camera','pixel_xy'} and r['camera'] in AXES and type(r['pixel_xy']) is list and len(r['pixel_xy'])==2 and all(type(i) is int and 0<=i<N for i in r['pixel_xy']),'Bad signed ray')
    return (r['camera'],*r['pixel_xy'])

def verify_prefix(prefix,replies,views):
    require(len(prefix)==len(replies) and len(prefix)<=PREFIX,'Wrong staged prefix')
    keys=[sample_key(r) for r in prefix];require(len(set(keys))==len(keys) and all(k[0] in views for k in keys),'Repeated/unavailable signed ray')
    for r,z in zip(prefix,replies):
        require(type(z) is dict and set(z)=={'camera','pixel_xy','code'} and {k:z[k] for k in r}==r,'Changed reply coordinates')
        range_ray(z)

def rank(scores,masks,n,previous=()):
    # Same deterministic signed-ray search and spatial redundancy penalty
    # for all multi-view arms. No claims about independent opposite views.
    ss={v:np.where(masks[v],np.maximum(0,scores[v]),-np.inf).astype(float) for v in scores}
    yy,xx=np.indices((N,N));out=[]
    def penalize(v,x,y):
        a=ss[v];finite=np.isfinite(a);a[finite]*=(1-.65*np.exp(-((xx-x)**2+(yy-y)**2)/8))[finite];a[y,x]=-np.inf
    for r in previous:
        v,x,y=sample_key(r)
        if v in ss:penalize(v,x,y)
    for _ in range(n):
        if not ss:break
        v=max(ss,key=lambda v:float(ss[v].max()));a=ss[v]
        if not np.isfinite(a.max()):break
        y,x=np.unravel_index(a.argmax(),a.shape);out.append(dict(camera=v,pixel_xy=[int(x),int(y)]));penalize(v,x,y)
    return out

def prediction_maps(variants,views):
    return {v:np.stack([project(a,v) for a in variants.values()]) for v in views}

def visible_disagreement(depth,weights):
    # Pairwise probability of different first-hit codes; no dependence on
    # magnitude alone and no counting buried voxel changes as visible.
    p=np.asarray(weights,float);p=p/p.sum();out=np.zeros(depth.shape[1:],float)
    for i,j in itertools.combinations(range(len(p)),2):out+=2*p[i]*p[j]*(depth[i]!=depth[j])
    return out

def consistency(variants,obs,replies):
    result={}
    for h,a in variants.items():
        depths={v:project(a,v) for v in set(obs)|{z['camera'] for z in replies}}
        mask_error=sum(int(((obs[v]['mask']==255)&(depths[v]==0)|(obs[v]['mask']==0)&(depths[v]>0)).sum()) for v in obs)
        mismatch=sum(int(depths[z['camera']][z['pixel_xy'][1],z['pixel_xy'][0]])!=z['code'] for z in replies)
        result[h]=dict(mask_errors=mask_error,range_errors=mismatch)
    return result

def plan(case,views,policy,variants=None,info=None,prefix=(),replies=()):
    require(policy in POLICIES,'Unknown measurement policy');views=allowed_views(views)
    axis,b,obs,s=load_case(case);roi=stroke_mask(s)
    if variants is None:variants,info=hypotheses(b,s)
    require(info is not None and variants and all(hash_grid(a)==h for h,a in variants.items()),'Altered variants')
    verify_prefix(prefix,replies,views)
    require(not prefix or policy=='staged','Only staged arm consumes replies')
    require(not prefix or len(prefix)==PREFIX,'Bad prefix')
    doc=dict(version=1,kind=KIND,samples=list(replies));_,ev,_=context(case,doc)
    dim='xyz'.index(ev.axis);missing=ev.foreground&~b.any(dim);maskdiff=(b&ev.free)|np.broadcast_to(np.expand_dims(missing,dim),b.shape)
    # Direct initial mask residual already available to every policy.
    maps=prediction_maps(variants,views);masks={v:rays(roi,v).any(2) for v in views}
    scores={};cue={};dis={};agree={};cons=consistency(variants,obs,replies)
    h=list(variants);weight=np.array([info['weights'][k] if policy in ('weighted','staged') else 1. for k in h])
    if prefix:
        # Eliminate models contradicted by actual first-hit readings. If all
        # are contradicted, fall back to the candidate-only cue, not invented depth.
        active=np.array([cons[k]['range_errors']==0 for k in h],bool);weight*=active
    else:active=np.ones(len(h),bool)
    for v in views:
        depth=project(b,v)
        m=rays(maskdiff&roi,v).sum(2)
        cue[v]=priorities(b,ev,[],v)+4*m+.01*rays(roi,v).sum(2)
        dis[v]=visible_disagreement(maps[v],weight) if weight.sum()>0 else np.zeros((N,N))
        # Max possible support under surviving variants, not a measurement.
        ids=np.flatnonzero(weight>0);gain=np.max([actionable(b,maps[v][i],v) for i in ids],axis=0) if len(ids) else np.zeros((N,N))
        scores[v]=cue[v] if policy=='candidate' else 120*dis[v]+2*gain*(dis[v]>0)+.15*cue[v]
        if policy!='candidate' and not np.any(dis[v]):scores[v]=.15*cue[v]
    any_disagreement=any(np.any(dis[v][masks[v]]>0) for v in views)
    n=BUDGET-len(prefix)
    if policy=='legacy' and views:
        v='xyz'[validate_stroke(s)[2]]+'+';v=v if v in views else views[0]
        diff=np.logical_or.reduce([a!=b for a in variants.values()])
        score=10*rays(diff,v).sum(2)+4*rays(maskdiff&roi,v).sum(2)+.01*rays(roi,v).sum(2)
        allowed=masks[v]
        if allowed.sum()<BUDGET:allowed=np.ones((N,N),bool)
        xy,_=rank_pixels(score,allowed,BUDGET)
        out=[dict(camera=v,pixel_xy=x) for x in xy]
    else:
        # No camera means no requests. Main matched arm spends 16 if available;
        # defer advice is separately recorded, not used to pretend equal spend.
        out=list(prefix)+rank(scores,masks,n,prefix)
    require(len({sample_key(r) for r in out})==len(out),'Duplicate output')
    status='no_camera' if not views else ('indistinguishable_tested_first_hits' if not any_disagreement else 'disagreement_available')
    if prefix and not active.any():status='all_variants_contradicted'
    return dict(version=1,policy=policy,available=views,input_sha256=json_hash([packet_digest(Path(case)/'packet'),s,views]),
                rays=out,status=status,distinct_variants=len(variants),range_survivors=int(active.sum()),
                predicted_disagreement_rays=sum(int((dis[v][masks[v]]>0).sum()) for v in views))

def review(case,doc,variants):
    b,e,s=context(case,doc);_,_,obs,_=load_case(case)
    a,decision=verified(b,e,s)
    consistency_rows=consistency(variants,obs,doc['samples']);ok=[h for h,r in consistency_rows.items() if not r['mask_errors'] and not r['range_errors']]
    # A unique surviving hypothesis is not a proof of geometry. Never
    # commit a raw hypothesis; review only labels compatible alternatives.
    status='conflicting_evidence' if e.conflicts else ('no_compatible_variant' if not ok else 'one_compatible_variant_not_certified' if len(ok)==1 else 'multiple_compatible_variants')
    return a,dict(verified=decision,compatibility=consistency_rows,compatible=ok,status=status,conflicts=e.conflicts)
