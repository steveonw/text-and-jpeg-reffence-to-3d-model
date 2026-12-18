"""09A.13 experimental selective brush: retain the old batch result, then
try connected, source-authorized subsets using the original verifier.

Only supplied exact evidence is used. No guessing, no relaxed topology rule,
no hidden truth, no production default change. Search is greedy and bounded,
not a proof of optimality. Each accepted increment is monotone under the
original gate and the aggregate is rechecked against the original model.
"""
import numpy as np
from scipy import ndimage as ndi
from fixture_views import N
from fixture_hypotheses import require
from fixture_edits import LIMIT,hash_grid,hits,make_proposal,verify_proposal,commit,rollback,json_hash
from comparative_brush import candidates,verified,validate_target,context,stroke_mask

CAP=48
POLICIES=('batch','connected','split')
SPLITTABLE={'new_observation_regression','new_disconnected_component_or_empty_model'}

def connected(ids):
    """6-connected components of a set of cell IDs, ordered deterministically.
    Both signs may share a component; no unstated solid is inserted.
    """
    if not len(ids):return []
    xyz=np.array(np.unravel_index(np.asarray(ids,dtype=np.intp),(N,)*3)).T
    lo=xyz.min(0);shape=xyz.max(0)-lo+1
    m=np.zeros(tuple(shape),bool);m[tuple((xyz-lo).T)]=True
    lab,n=ndi.label(m)
    groups=[]
    for k in range(1,n+1):
        points=np.argwhere(lab==k)+lo;groups.append(tuple(sorted(np.ravel_multi_index(points.T,(N,)*3).tolist())))
    return sorted(groups,key=priority)

def priority(ids):return (-len(ids),ids[0])

def bisect(ids):
    """Partition along a longest world-axis extent, then re-label connected
    children. No cells dropped or invented. Non-singleton groups shrink."""
    if len(ids)<=1:return []
    xyz=np.array(np.unravel_index(ids,(N,)*3)).T
    axis=int(np.argmax(np.ptp(xyz,axis=0)));u=np.unique(xyz[:,axis])
    cut=u[len(u)//2];left=xyz[:,axis]<cut
    require(left.any() and not left.all(),'Nonshrinking split')
    return sorted(connected(np.asarray(ids)[left])+connected(np.asarray(ids)[~left]),key=priority)

def search(base,e,s,policy='split',cap=CAP):
    require(policy in POLICIES,'Unknown selective policy')
    require(type(cap) is int and 0<=cap<=CAP,'Search cap exceeds limit')
    # Always derive the seed using the original gate.
    seed,br=verified(base,e,s);initial=seed.copy();current=seed.copy()
    target=candidates(base,e,s)['all']
    authorized=base!=target
    require(not np.any((seed!=base)&~authorized),'Baseline outside authority')
    pending=connected(hits(authorized&(current==base)))
    deferred=[];trace=[];revision=0
    initial_groups=len(pending);termination='batch_only' if policy=='batch' else 'exhausted'
    if e.conflicts:termination='conflicting_source_evidence';pending=[]
    elif policy!='batch':
        while pending and len(trace)<cap:
            pending.sort(key=priority);ids=pending.pop(0)
            require(all(current.ravel()[i]==base.ravel()[i] for i in ids),'Retried already committed cell')
            before=hash_grid(current);children=[];prop=None;verdict=None
            remaining=LIMIT-int((current!=base).sum())
            if len(ids)>remaining:
                decision='over_cumulative_budget'
                if policy=='split' and remaining>0:children=bisect(ids)
            else:
                candidate=current.copy();candidate.ravel()[list(ids)]=target.ravel()[list(ids)]
                validate_target(base,candidate,s)
                prop=make_proposal(current,candidate,e,f'group_{len(trace):02d}')
                _,verdict=verify_proposal(current,prop,e)
                if verdict['eligible']:
                    current=candidate;decision='accepted';revision+=1
                    # Retry blocked groups only after a real accepted change.
                    # Entries are disjoint; already accepted cells never recur.
                    pending.extend(deferred);deferred=[]
                else:
                    decision='rejected'
                    if policy=='split' and set(verdict['reasons'])<=SPLITTABLE:children=bisect(ids)
                    if not children:deferred.append(ids)
            pending.extend(children)
            trace.append(dict(index=len(trace),ids=list(ids),base_sha256=before,decision=decision,
                              proposal=prop,verdict=verdict,children=[list(c) for c in children],
                              result_sha256=hash_grid(current),revision=revision))
        if pending and len(trace)==cap:termination='search_cap'
        elif deferred:termination='deferred_no_safe_group'
        elif np.any(authorized&(current==base)):termination='cumulative_budget_or_unprocessed'
        else:termination='all_authorized_cells_committed'
    validate_target(base,current,s)
    require(not np.any((initial!=base)&(current!=initial)),'Baseline change lost')
    require(not np.any((current!=base)&~authorized),'Unauthorized edit')
    final=None
    if np.any(current!=base):
        p=make_proposal(base,current,e,'selective_'+policy)
        actual,final=commit(base,p,e)
        require(np.array_equal(actual,current) and np.array_equal(rollback(actual,final),base),'Aggregate rollback mismatch')
    return current,dict(version=1,policy=policy,cap=cap,baseline=br,baseline_sha256=hash_grid(initial),
        base_sha256=hash_grid(base),evidence_sha256=e.identity,result_sha256=hash_grid(current),
        available_cells=int(authorized.sum()) if not e.conflicts else 0,baseline_cells=int((base!=initial).sum()),
        committed_cells=int((base!=current).sum()),unresolved_supported=int((authorized&(base==current)).sum()) if not e.conflicts else 0,
        initial_groups=initial_groups,attempts=len(trace),gate_checks=sum(t['proposal'] is not None for t in trace),
        accepted_groups=sum(t['decision']=='accepted' for t in trace),split_groups=sum(bool(t['children']) for t in trace),
        termination=termination,trace=trace,journal=final,unknown_geometry_not_authorized=True)

def review(case,doc,policy='split',cap=CAP):
    b,e,s=context(case,doc);return search(b,e,s,policy,cap)
