"""09A.14 action-aware source acquisition, experimental only.
Counterfactual sparse first hits are *not* source measurements. The planner
only emits requests. The final selective brush uses actual calibrated replies
and the unchanged verifier. All arms share the same four-ray prefix.
"""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from fixture_views import N,AXES,packet_digest
from fixture_edits import constraints,json_hash,hash_grid
from fixture_hypotheses import require
from comparative_brush import KIND,load_case,context,stroke_mask,candidates
from brush_disagreement import allowed_views,hypotheses,verify_prefix,sample_key,PREFIX,BUDGET
from brush_certification import (plan as prior_plan,eligible_cells,scenario_maps,
                                  support_gain,schedule_discount,ghost_arrays)
from spot_range import priorities,rays
from selective_brush import search,CAP

POLICIES=('certify_no_ghost','contact','action')
SHORTLIST=3
CODE_CAP=2
SIM_CAP=4
ACTION_WEIGHT=1.0

def contact_maps(b,e,s,current):
    """Heuristic priorities around real prefix support and candidate contacts.
    No predicted cell may be treated as known occupancy. Contact refers to
    face-neighbor of the *currently verified* occupancy, not a proven bridge.
    """
    roi=stroke_mask(s);authority=(b!=candidates(b,e,s)['all'])
    if e.conflicts:authority[:]=False
    blocked=authority&(current==b)
    near=ndi.binary_dilation(authority,iterations=1)&roi
    around=ndi.binary_dilation(blocked,iterations=2)&roi
    contact=ndi.binary_dilation(current)&~current&roi
    rw=1+.6*near.astype(np.float32)+1.5*around.astype(np.float32)
    aw=rw+1.25*contact.astype(np.float32)
    return rw.astype(np.float32),aw.astype(np.float32),dict(authority=int(authority.sum()),blocked=int(blocked.sum()),contact=int(contact.sum()),near_supported=int(near.sum()),near_blocked=int(around.sum()))

def top_rays(scores,n):
    # Stable ordering like previous planner: canonical camera order then
    # raster pixel order. No nondeterministic argpartition.
    xs=[]
    for i,(v,s) in enumerate(scores.items()):
        flat=s.ravel();ids=np.argsort(-flat,kind='stable')[:n]
        xs.extend((float(flat[j]),i,int(j),v) for j in ids if np.isfinite(flat[j]))
    xs.sort(key=lambda x:(-x[0],x[1],x[2]))
    return [(v,int(j%N),int(j//N),g) for g,_,j,v in xs[:n]]

def possible_codes(codes,w,v,x,y):
    """Collapse duplicate first-hit codes, keep at most CODE_CAP.
    Unexamined scenario mass contributes zero action bonus, not certainty."""
    mass={}
    for c,p in zip(codes[:,y,x],w[:,y,x]):
        if p>0:mass[int(c)]=mass.get(int(c),0.)+float(p)
    return sorted(mass.items(),key=lambda t:(-t[1],t[0]))[:CODE_CAP]

def simulate(b,axis,obs,s,prefix_doc,current,sample):
    """Run a bounded *counterfactual* dry run using one hypothesized code.
    Never returns a source reply or mutates the real Evidence instance."""
    z=dict(version=1,kind=KIND,samples=prefix_doc['samples']+[sample])
    e=constraints(axis,b,obs,z,json_hash(['hypothetical_only',z,s]))
    # Global conflict remains a veto. No hypothetical patch is a final output.
    a,r=search(b,e,s,'split',SIM_CAP)
    new=(a!=b)&(current==b);lost=(a==b)&(current!=b)
    return (np.flatnonzero((b&new).ravel()),np.flatnonzero((~b&new).ravel()),int(lost.sum()),r['gate_checks'],int(e.conflicts>0))

def action_value(ids,dr,da):
    ri,ai,lost,_,_=ids
    return float(dr.ravel()[ri].sum()+da.ravel()[ai].sum()-lost)

def plan(case,views,policy,variants=None,info=None,prefix=(),replies=()):
    require(policy in POLICIES,'Unknown action acquisition policy')
    views=allowed_views(views)
    if policy==POLICIES[0]:return prior_plan(case,views,policy,variants,info,prefix,replies)
    axis,b,obs,s=load_case(case)
    if variants is None:variants,info=hypotheses(b,s)
    require(info is not None and variants and all(a.dtype==bool and a.shape==b.shape and hash_grid(a)==h for h,a in variants.items()),'Altered variants')
    # Also validates raw changes against stroke/sign before follow-up.
    verify_prefix(prefix,replies,views)
    if not prefix:
        q=prior_plan(case,views,POLICIES[0],variants,info);q['policy']=policy;q['action_model']='prefix_then_contact_or_counterfactual';return q
    require(len(prefix)==PREFIX,'Expected four prefix readings')
    doc=dict(version=1,kind=KIND,samples=list(replies));_,e,_=context(case,doc)
    ghost_arrays(b,e,s,variants)
    # When source contradictory, identical baseline quota, no counterfactual
    # search or repair authority; conflict is not a cue to invent a reading.
    if e.conflicts:
        q=prior_plan(case,views,POLICIES[0],variants,info,prefix,replies);q.update(policy=policy,action_model='conflict_fallback_no_simulation',hypothetical_only=True,prefix_context=dict(authority=0,blocked=0,contact=0,near_supported=0,near_blocked=0),simulation_calls=0,simulation_gate_checks=0,action_schedule=[]);return q
    roi=stroke_mask(s);rm,ad=eligible_cells(b,e,s);rm&=~e.free;ad&=~e.occupied
    current,receipt=search(b,e,s,'split',CAP)
    rw,aw,diag=contact_maps(b,e,s,current);r=rm.astype(np.float32)*rw;a=ad.astype(np.float32)*aw
    dr=np.ones(b.shape,np.float32);da=dr.copy()
    scen,cons=scenario_maps(b,e,views,variants,info,obs,replies)
    masks={v:rays(roi,v).any(2) for v in views};cue={}
    for v in views:
        q=priorities(b,e,[],v);cue[v]=.04*q/max(1.,float(q.max()))
    yy,xx=np.indices((N,N));penalty={v:np.ones((N,N),np.float32) for v in views};out=list(prefix);records=[];cache={};sim_checks=0
    def penalize(v,x,y):
        penalty[v]*=(1-.65*np.exp(-((xx-x)**2+(yy-y)**2)/8)).astype(np.float32);masks[v][y,x]=False
    for p in prefix:penalize(*sample_key(p))
    for _ in range(BUDGET-PREFIX):
        score={};gain={}
        for v,(codes,w) in scen.items():
            g=support_gain(r,a,v,codes,w)*penalty[v];gain[v]=g
            score[v]=np.where(masks[v],g+cue[v]*penalty[v],-np.inf)
        shortlisted=top_rays(score,SHORTLIST if policy=='action' else 1)
        if not shortlisted:break
        choices=[]
        for v,x,y,context_score in shortlisted:
            tests=[];expected=0.
            if policy=='action':
                codes,w=scen[v]
                for code,mass in possible_codes(codes,w,v,x,y):
                    key=(v,x,y,code)
                    if key not in cache:
                        cache[key]=simulate(b,axis,obs,s,doc,current,dict(camera=v,pixel_xy=[x,y],code=code));sim_checks+=cache[key][3]
                    val=action_value(cache[key],dr,da)
                    expected+=mass*val
                    tests.append(dict(code=code,mass=round(mass,7),net_priority=round(val,7),conflicting=bool(cache[key][4])))
            combined=context_score+ACTION_WEIGHT*expected*float(penalty[v][y,x])
            choices.append(dict(camera=v,pixel_xy=[x,y],context_priority=round(context_score,7),expected_action_bonus=round(expected,7),rank_score=round(combined,7),simulations=tests))
        # Deterministic ties follow context rank; no truth or calibration of
        # probabilities asserted. All simulation codes are marked hypothetical.
        best=max(range(len(choices)),key=lambda i:choices[i]['rank_score'])
        w=choices[best];v=w['camera'];x,y=w['pixel_xy'];out.append(dict(camera=v,pixel_xy=[x,y]))
        records.append(dict(selected=best,shortlist=choices,reason='hypothetical_action_priority' if policy=='action' else 'contact_context_priority'))
        schedule_discount(r,a,*scen[v],v,x,y);schedule_discount(dr,da,*scen[v],v,x,y);penalize(v,x,y)
    require(len(set(map(sample_key,out)))==len(out),'Duplicate rays')
    require(len(cache)<=SHORTLIST*CODE_CAP*(BUDGET-PREFIX),'Counterfactual cap exceeded')
    return dict(version=1,policy=policy,available=views,input_sha256=json_hash([packet_digest(Path(case)/'packet'),s,views]),rays=out,status='possible_new_support' if records else 'no_followup_available',
        range_survivors=sum(x['range_errors']==0 for x in cons.values()),unknown_alternative=True,hypothetical_only=True,action_model='prefix_contact_plus_one_ray_counterfactual' if policy=='action' else 'prefix_contact_only',
        prefix_context=diag,prefix_committed=receipt['committed_cells'],prefix_gate_checks=receipt['gate_checks'],simulation_calls=len(cache),simulation_gate_checks=sim_checks,action_schedule=records)
