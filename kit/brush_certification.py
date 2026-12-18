"""09A.12 distinguish, then certify. Public-only acquisition and ghost ledger.

The planner estimates where trusted source observations might certify cells.
Its hypothetical first hits and scheduled coverage are never source evidence.
All committed occupancy is produced by the unchanged evidence-only verifier.
"""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from fixture_views import AXES,N,project,packet_digest
from fixture_edits import hash_grid,json_hash,range_ray
from fixture_hypotheses import require
from comparative_brush import KIND,context,load_case,stroke_mask
from brush_disagreement import (hypotheses,plan as old_plan,review as old_review,
    allowed_views,verify_prefix,sample_key,consistency,PREFIX,BUDGET)
from spot_range import rays,priorities
POLICIES=('legacy','weighted','staged','certify','certify_no_ghost')
NEW=('certify','certify_no_ghost')

def eligible_cells(b,e,s):
    roi=stroke_mask(s)
    removed=b&roi&~e.protected&~e.occupied
    added=~b&roi&~e.free
    if s['operation']=='add':removed[:]=False
    if s['operation']=='subtract':added[:]=False
    return removed,added

def ghost_arrays(b,e,s,variants):
    """Partition the union of inferred changes, not a merged model proposal.

    Protected witnesses/contradictions take priority. Positive support is only
    *cell eligible*, not a commit: the unchanged verifier can reject the edit.
    """
    require(bool(variants) and all(a.shape==b.shape and a.dtype==bool and hash_grid(a)==h for h,a in variants.items()),'Altered ghost variants')
    roi=stroke_mask(s);gm=np.logical_or.reduce([b&~a for a in variants.values()]);gp=np.logical_or.reduce([~b&a for a in variants.values()])
    require(not np.any((gm|gp)&~roi) and not (s['operation']=='add' and gm.any()) and not(s['operation']=='subtract' and gp.any()),'Ghost outside allowed stroke')
    rm_block=gm&(e.protected|e.occupied);ad_block=gp&e.free
    rm_support=gm&e.free&~rm_block;ad_support=gp&e.occupied&~ad_block
    return dict(remove_supported=rm_support,remove_blocked=rm_block,remove_unknown=gm&~(rm_support|rm_block),
                add_supported=ad_support,add_blocked=ad_block,add_unknown=gp&~(ad_support|ad_block))

def ledger(b,e,s,variants):
    gs=ghost_arrays(b,e,s,variants);rm,ad=eligible_cells(b,e,s)
    d={k:int(a.sum()) for k,a in gs.items()}
    d.update(available_remove=int((rm&e.free).sum()),available_add=int((ad&e.occupied).sum()),
             ghost_total=sum(d.values()),global_conflict=bool(e.conflicts),unknown_alternative=True)
    return d

def feasible_codes(e,v,code):
    """Reject a hypothetical first hit if it conflicts with already known
    free/hit cells or the supplied same-axis mask. A feasible code is NOT measured.
    """
    code=np.asarray(code,dtype=np.int16);free=rays(e.free,v);occ=rays(e.occupied,v)
    require(code.shape==(N,N) and np.all((code>=0)&(code<=N)),'Bad hypothetical codes')
    known_front=np.max(occ*np.arange(1,N+1,dtype=np.int16),axis=2)
    hitfree=np.take_along_axis(free,np.maximum(code-1,0)[:,:,None],axis=2)[:,:,0]
    ok=(code>=known_front)&((code==0)|~hitfree)
    if v[0]==e.axis:
        dim='xyz'.index(e.axis)
        fg=rays(np.broadcast_to(np.expand_dims(e.foreground,dim),(N,)*3),v).any(2)
        bg=rays(np.broadcast_to(np.expand_dims(e.background,dim),(N,)*3),v).any(2)
        ok&=~(fg&(code==0))&~(bg&(code>0))
    return ok

def scenario_maps(b,e,views,variants,info,obs,replies):
    """Softly deweight contradicted alternatives; keep an explicit unknown
    bucket made of local +/- probes. They are not completed geometry models.
    The weights are design heuristics, not calibrated probabilities.
    """
    cons=consistency(variants,obs,replies);out={}
    w=np.array([float(info['weights'][h])/(1+cons[h]['range_errors']) for h in variants],float)
    w=.75*w/w.sum()
    for v in views:
        base=project(b,v).astype(np.int16)
        near=ndi.maximum_filter(base,size=3)
        center=np.where(base>0,base,near)
        # Nearby surface probes allow an unmodeled first hit when every
        # supplied whole-shape alternative has been contradicted.
        local=[np.where(center>0,np.clip(center+d,0,N),0).astype(np.int16) for d in (-3,-1,1,3)]
        codes=np.stack([project(a,v).astype(np.int16) for a in variants.values()]+local)
        weights=np.r_[w,np.full(4,.25/4)]
        valid=np.stack([feasible_codes(e,v,c) for c in codes])
        ww=valid*weights[:,None,None];den=ww.sum(0);ww=np.divide(ww,den[None],out=np.zeros_like(ww),where=den[None]>0)
        out[v]=(codes,ww.astype(np.float32))
    return out,cons

def support_gain(remove,add,v,codes,weights):
    """Expected *new cell* support (predicted, not actual) for one signed ray.
    A code certifies free cells above the hit and at most one occupied hit.
    """
    r=rays(remove,v);a=rays(add,v)
    # Code k has k cells below/including its hit, then free above.
    suffix=np.concatenate((np.cumsum(r[:,:,::-1],axis=2,dtype=np.float32)[:,:,::-1],np.zeros((N,N,1),np.float32)),axis=2)
    rem=np.take_along_axis(suffix,codes.transpose(1,2,0),axis=2).transpose(2,0,1)
    hit=np.take_along_axis(a,np.maximum(codes-1,0).transpose(1,2,0),axis=2).transpose(2,0,1)*(codes>0)
    return np.sum(weights*(rem+hit),axis=0)

def schedule_discount(r,a,codes,weights,v,x,y):
    """Discount possible overlaps only in prospective scheduling arrays.
    Never mutate the evidence masks; no hypothetical sample is returned.
    """
    rm=np.zeros(r.shape,bool);ad=np.zeros(a.shape,bool)
    for code,w in zip(codes[:,y,x],weights[:,y,x]):
        if w<=0:continue
        free,hit=range_ray(dict(camera=v,pixel_xy=[x,y],code=int(code)));rm[free]=True
        if hit is not None:ad[hit]=True
    r[rm]*=.35;a[ad]*=.35

def follow_plan(case,views,policy,variants,info,prefix,replies):
    require(policy in NEW,'Unknown certification policy');views=allowed_views(views)
    verify_prefix(prefix,replies,views);require(len(prefix)==PREFIX,'Expected four prefix observations')
    axis,b,obs,s=load_case(case);roi=stroke_mask(s)
    doc=dict(version=1,kind=KIND,samples=list(replies));_,e,_=context(case,doc)
    gs=ghost_arrays(b,e,s,variants);led=ledger(b,e,s,variants)
    rm,ad=eligible_cells(b,e,s)
    # Only cells not already certified can yield new direct cell authority.
    rm&=~e.free;ad&=~e.occupied
    r=rm.astype(np.float32);a=ad.astype(np.float32)
    # Weight the unresolved ghost rather than target only the ghost. Evidence
    # beyond the raw alternatives remains useful. Ablation uses same scenarios
    # and same optimizer without this extra priority.
    if policy=='certify':
        r[gs['remove_unknown']]*=3.;a[gs['add_unknown']]*=3.
    scen,cons=scenario_maps(b,e,views,variants,info,obs,replies)
    # Scale weak geometric cue so it cannot swamp a nontrivial cell gain.
    masks={v:rays(roi,v).any(2) for v in views};cue={}
    for v in views:
        q=priorities(b,e,[],v);cue[v]=.04*q/max(1.,float(q.max()))
    yy,xx=np.indices((N,N));penalty={v:np.ones((N,N),np.float32) for v in views};out=list(prefix);records=[]
    def penalize(v,x,y):
        penalty[v]*=(1-.65*np.exp(-((xx-x)**2+(yy-y)**2)/8)).astype(np.float32)
        masks[v][y,x]=False
    for p in prefix:
        v,x,y=sample_key(p);penalize(v,x,y)
    for i in range(BUDGET-PREFIX):
        scores={};gain={}
        for v,(codes,w) in scen.items():
            g=support_gain(r,a,v,codes,w);gain[v]=g*penalty[v]
            scores[v]=np.where(masks[v],gain[v]+cue[v]*penalty[v],-np.inf)
        if not scores or not any(np.isfinite(q).any() for q in scores.values()):break
        v=max(scores,key=lambda v:float(scores[v].max()));y,x=np.unravel_index(scores[v].argmax(),(N,N));x=int(x);y=int(y)
        g=float(gain[v][y,x]);tag='predicted_new_support' if g>1e-6 else 'matched_budget_cue_fallback'
        out.append(dict(camera=v,pixel_xy=[x,y]));records.append(dict(camera=v,pixel_xy=[x,y],estimated_priority=round(g,7),reason=tag))
        schedule_discount(r,a,*scen[v],v,x,y);penalize(v,x,y)
    require(len(set(map(sample_key,out)))==len(out),'Duplicate certification request')
    survivors=sum(x['range_errors']==0 for x in cons.values())
    status='possible_new_support' if any(x['reason']=='predicted_new_support' for x in records) else 'no_predicted_new_support_defer'
    if e.conflicts:status='conflicting_source_evidence_defer'
    return dict(version=1,policy=policy,available=views,input_sha256=json_hash([packet_digest(Path(case)/'packet'),s,views]),rays=out,status=status,
                range_survivors=survivors,unknown_alternative=True,ghost_after_prefix=led,certification_schedule=records)

def plan(case,views,policy,variants=None,info=None,prefix=(),replies=()):
    require(policy in POLICIES,'Unknown certification policy')
    if policy not in NEW:return old_plan(case,views,policy,variants,info,prefix,replies)
    if variants is None:
        _,b,_,s=load_case(case);variants,info=hypotheses(b,s)
    if prefix:return follow_plan(case,views,policy,variants,info,prefix,replies)
    require(not replies,'Source replies without prefix')
    # All four new/old weighted policies share an identical four-ray prefix.
    p=old_plan(case,views,'weighted',variants,info);p['policy']=policy;p['unknown_alternative']=True
    return p

def review(case,doc,variants):
    b,e,s=context(case,doc);a,receipt=old_review(case,doc,variants)
    receipt['ghost_ledger']=ledger(b,e,s,variants)
    receipt['ghost_is_not_committed']=True
    return a,receipt
