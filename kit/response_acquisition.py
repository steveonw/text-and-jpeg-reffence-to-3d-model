"""09A.15: response-adaptive, evidence-only acquisition.

The 09A.12 no-ghost certification planner is the frozen comparison. A
sequential plan uses the *same* ranker and re-evaluates the original source
candidate, variants, and real observations at each four-reading boundary.
The planning arrays are estimates, not source measurements. The final
selective brush is independent of planning policy and consumes only real
calibrated replies. Stage-chain validation belongs to the caller/CLI.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from fixture_views import N,packet_digest
from fixture_edits import hash_grid,json_hash,range_ray
from fixture_hypotheses import require
from comparative_brush import KIND,context,load_case,stroke_mask
from brush_disagreement import allowed_views,hypotheses,sample_key,PREFIX,BUDGET
from brush_certification import (plan as prior_plan,eligible_cells,ghost_arrays,ledger,
                                 scenario_maps,support_gain,schedule_discount)
from spot_range import rays,priorities

POLICIES=('frozen','sequential')
WAVE=4

def _variants(case,variants,info):
    _,b,_,s=load_case(case)
    if variants is None:
        require(info is None,'Unexpected variant metadata without arrays')
        variants,info=hypotheses(b,s)
    require(info is not None and variants and all(a.dtype==bool and a.shape==b.shape and hash_grid(a)==h for h,a in variants.items()),'Altered variants')
    return variants,info

def initial(case,views,variants=None,info=None):
    """Return only the shared, actual four-ray request (no provisional tail)."""
    views=allowed_views(views);variants,info=_variants(case,variants,info)
    r=prior_plan(case,views,'certify_no_ghost',variants,info)
    r.update(policy='shared_initial',rays=r['rays'][:PREFIX],observed_count=0,
             requested_count=min(PREFIX,len(r['rays'])),source_prefix_sha256=json_hash([]),
             estimated_only=True,stage='initial')
    return r

def validate_history(prefix,replies,views):
    require(type(prefix) in (tuple,list) and type(replies) in (tuple,list) and len(prefix)==len(replies) and len(prefix) in (4,8,12),'Invalid measured history size')
    keys=[sample_key(r) for r in prefix]
    require(len(set(keys))==len(keys) and all(k[0] in views for k in keys),'Repeated/unavailable signed ray')
    for r,z in zip(prefix,replies):
        range_ray(z)
        require({k:z[k] for k in r}==r,'Changed reply coordinates')

def _later(case,views,variants,info,prefix,replies):
    """Recompute 09A.12 certification score after a real 8/12-ray history.

    Previously measured lines are excluded; known free/occupied cells
    are excluded from estimated new support. Discount applies only to
    requests in this wave (not to predictions from the expired plan).
    Camera/raster order and score constants are unchanged from 09A.12.
    """
    axis,b,obs,s=load_case(case);roi=stroke_mask(s)
    _,e,_=context(case,dict(version=1,kind=KIND,samples=list(replies)))
    ghost_arrays(b,e,s,variants);led=ledger(b,e,s,variants)
    rm,ad=eligible_cells(b,e,s);rm&=~e.free;ad&=~e.occupied
    r=rm.astype(np.float32);a=ad.astype(np.float32)
    scen,cons=scenario_maps(b,e,views,variants,info,obs,replies)
    masks={v:rays(roi,v).any(2) for v in views};cue={}
    for v in views:
        q=priorities(b,e,[],v);cue[v]=.04*q/max(1.,float(q.max()))
    yy,xx=np.indices((N,N));penalty={v:np.ones((N,N),np.float32) for v in views};out=deepcopy(list(prefix));records=[]
    def penalize(v,x,y):
        penalty[v]*=(1-.65*np.exp(-((xx-x)**2+(yy-y)**2)/8)).astype(np.float32)
        masks[v][y,x]=False
    for p in prefix:penalize(*sample_key(p))
    for _ in range(min(WAVE,BUDGET-len(prefix))):
        scores={};gain={}
        for v,(codes,w) in scen.items():
            g=support_gain(r,a,v,codes,w);gain[v]=g*penalty[v]
            scores[v]=np.where(masks[v],gain[v]+cue[v]*penalty[v],-np.inf)
        if not scores or not any(np.isfinite(q).any() for q in scores.values()):break
        v=max(scores,key=lambda v:float(scores[v].max()));y,x=np.unravel_index(scores[v].argmax(),(N,N));x,y=int(x),int(y)
        g=float(gain[v][y,x]);tag='predicted_new_support' if g>1e-6 else 'matched_budget_cue_fallback'
        out.append(dict(camera=v,pixel_xy=[x,y]));records.append(dict(camera=v,pixel_xy=[x,y],estimated_priority=round(g,7),reason=tag))
        schedule_discount(r,a,*scen[v],v,x,y);penalize(v,x,y)
    status='possible_new_support' if any(z['reason']=='predicted_new_support' for z in records) else 'no_predicted_new_support_defer'
    if e.conflicts:status='conflicting_source_evidence_defer'
    return dict(version=1,policy='sequential',available=views,input_sha256=json_hash([packet_digest(Path(case)/'packet'),s,views]),
                rays=out,status=status,range_survivors=sum(z['range_errors']==0 for z in cons.values()),unknown_alternative=True,
                ghost_after_prefix=led,certification_schedule=records)

def extend(case,views,policy,variants=None,info=None,prefix=(),replies=()):
    """Plan only the next wave, or freeze the 12-ray tail after four replies.

    Each plan binds exactly the actual cumulative replies used in ranking;
    never creates a reply, never edits geometry, never carries provisional
    evidence or a speculative brush result into a subsequent wave.
    """
    require(policy in POLICIES,'Unknown response acquisition policy')
    views=allowed_views(views);validate_history(prefix,replies,views)
    require(policy!='frozen' or len(prefix)==PREFIX,'Frozen policy may plan once after four replies')
    variants,info=_variants(case,variants,info)
    if len(prefix)==PREFIX:
        q=prior_plan(case,views,'certify_no_ghost',variants,info,prefix,replies)
        if policy=='sequential':
            q['rays']=q['rays'][:PREFIX+WAVE]
            q['certification_schedule']=q['certification_schedule'][:WAVE]
            # Stage status describes this wave, not discarded recommendations.
            if q['status']!='conflicting_source_evidence_defer':
                q['status']='possible_new_support' if any(z['reason']=='predicted_new_support' for z in q['certification_schedule']) else 'no_predicted_new_support_defer'
    else:q=_later(case,views,variants,info,prefix,replies)
    q['rays']=deepcopy(q['rays'])
    require(q['rays'][:len(prefix)]==list(prefix),'Changed measured prefix')
    require(len(set(map(sample_key,q['rays'])))==len(q['rays'])<=BUDGET,'Invalid scheduled rays')
    q.update(policy=policy,observed_count=len(prefix),requested_count=len(q['rays'])-len(prefix),
             source_prefix_sha256=json_hash(list(replies)),estimated_only=True,stage='followup')
    return q
