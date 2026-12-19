"""NS.4 observation selection and fresh evidence-bounded brush.

Only registered discrete rays and explicitly available masks/range intervals
authorize removal. Predicted shape outcomes are planning priorities, never
measurements. No mesh modification, no real-camera claim.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np
import negative_space_ns2 as m
import negative_space_ns3 as b

ACQUIRE={
 "ns4_top_a":(.12,1.,-.17), "ns4_bottom_a":(-.16,-1.,.11),
 "ns4_top_b":(-.26,1.,.13), "ns4_top_c":(.32,1.,.28),
 "ns4_oblique_a":(.75,.9,.2), "ns4_oblique_b":(-.7,.95,-.5),
 "ns4_side":(-.65,0.,1.),
}
HOLDOUT={"ns4_check_top":(.08,1.,.08),"ns4_check_bottom":(-.09,-1.,-.14),"ns4_check_side":(.7,.65,-1.)}
POLICIES=("no-edit","initial-two","fixed-mask","adaptive-mask","fixed-range","adaptive-range")
REQUEST_ARMS=POLICIES[2:]
FIXED={"fixed-mask":("ns4_top_a","ns4_bottom_a"),"fixed-range":("ns4_top_a","ns4_top_b")}
BUDGET=2
STROKE=96;CAP=32;LIMIT=2048
UNKNOWN=-2;BACKGROUND=-1
PROTOCOL=dict(schema="ns4-v1",acquisition=ACQUIRE,holdout=HOLDOUT,policies=POLICIES,
    fixed=FIXED,budget=BUDGET,range="ideal inclusive first-hit DDA step interval; unknown -2; background -1",
    authority="two distinct directions total, at least one new independent request; exclude every measured possible hit; no use of predicted depth",
    priority="fixed finite candidate bank, soft uncalibrated weights from training/received data, expected marginal empty support with disagreement and one-witness bonus",
    brush=dict(scales=b.SCALES,stroke=STROKE,attempts=CAP,limit=LIMIT),
    holdout_rule="veto only on lost foreground, removed measured possible surface or no relevant available holdout ray; no new edits",
    prior=b.PROTOCOL)
_MISSING=np.int16(UNKNOWN)

@contextmanager
def registered_views():
    old=m.VIEWS;m.VIEWS=dict(old,**ACQUIRE,**HOLDOUT)
    try:yield
    finally:m.VIEWS=old;m.camera.cache_clear();candidate_features.cache_clear();scenario_reading.cache_clear()

def direction(view):
    d=m._unit(m.VIEWS[view]);k=int(np.flatnonzero(abs(d)>1e-10)[0])
    if d[k]<0:d=-d
    return tuple(np.round(d,10))

@dataclass
class Reading:
    view:str
    modality:str
    mask:np.ndarray
    available:np.ndarray
    lo:np.ndarray
    hi:np.ndarray
    def __post_init__(self):
        if self.view not in m.VIEWS or self.modality not in ("mask","range"):raise ValueError("bad reading calibration/modality")
        for a in (self.mask,self.available):
            if a.shape!=(m.H,m.W) or a.dtype!=bool:raise ValueError("bad mask")
        for a in (self.lo,self.hi):
            if a.shape!=(m.H,m.W) or a.dtype!=np.int16:raise ValueError("bad range array")
        x=self.lo.ravel();y=self.hi.ravel();mask=self.mask.ravel();avail=self.available.ravel()
        lens=(m.camera(self.view).idx!=m.N).sum(1)
        missing=(x==UNKNOWN)&(y==UNKNOWN)
        bg=(x==BACKGROUND)&(y==BACKGROUND)&~mask&avail
        hit=(x>=0)&(y>=x)&(y<lens)&mask&avail
        if not (missing|bg|hit).all():raise ValueError("range/mask interval inconsistency")
        if self.modality=="mask" and not missing.all():raise ValueError("range in mask-only packet")
    def identity(self):
        h=hashlib.sha256(m.canonical(dict(view=self.view,modality=self.modality)))
        for a in (self.available,self.mask&self.available,np.where(self.available,self.lo,UNKNOWN),np.where(self.available,self.hi,UNKNOWN)):
            h.update(a.tobytes())
        return h.hexdigest()

def from_obs(o):
    empty=np.full((m.H,m.W),UNKNOWN,np.int16)
    return [Reading(v,"mask",o.mask[i],o.available[i],empty.copy(),empty.copy()) for i,v in enumerate(o.views)]

def predicted_reading(occ,view,modality,*,uncertainty=0,available=None):
    b.valid_grid(occ)
    idx=m.camera(view).idx
    hit=np.r_[occ.ravel(),False][idx];fg=hit.any(1);d=hit.argmax(1)
    lens=(idx!=m.N).sum(1)
    if available is None:available=np.ones((m.H,m.W),bool)
    lo=np.full(len(idx),UNKNOWN,np.int16);hi=lo.copy()
    if modality=="range":
        av=available.ravel();q=fg&av
        lo[q]=np.maximum(0,d[q]-uncertainty)
        hi[q]=np.minimum(lens[q]-1,d[q]+uncertainty)
        lo[~fg&av]=BACKGROUND;hi[~fg&av]=BACKGROUND
    return Reading(view,modality,fg.reshape(m.H,m.W),available,lo.reshape(m.H,m.W),hi.reshape(m.H,m.W))

def cell_evidence(r):
    """Empty prefix and possibly occupied interval, with no behind-surface inference."""
    idx=m.camera(r.view).idx;step=np.arange(idx.shape[1])[None,:]
    av=r.available.ravel();fg=r.mask.ravel();lo=r.lo.ravel();hi=r.hi.ravel()
    empty_ray=(av&~fg)[:,None] | ((av&fg&(lo>=0))[:,None] & (step<lo[:,None]))
    occupied_ray=((av&fg&(lo>=0))[:,None] & (step>=lo[:,None]) & (step<=hi[:,None]))
    empty=np.zeros(m.N+1,bool);protected=np.zeros(m.N+1,bool)
    empty[idx[empty_ray]]=True
    protected[idx[occupied_ray]]=True
    return empty[:m.N].reshape(m.GRID),protected[:m.N].reshape(m.GRID)

def evidence(initial,extra):
    axes={};fresh=np.zeros(m.GRID,bool);protected=np.zeros(m.GRID,bool)
    all_readings=list(initial)+list(extra)
    if len({r.view for r in all_readings})!=len(all_readings):raise ValueError("duplicate acquisition view")
    for i,r in enumerate(all_readings):
        empty,seen=cell_evidence(r);axis=direction(r.view)
        axes.setdefault(axis,np.zeros(m.GRID,bool));axes[axis]|=empty
        protected|=seen
        if i>=len(initial):fresh|=empty
    counts=np.zeros(m.GRID,np.uint8)
    for x in axes.values():counts+=x
    return counts,fresh,protected

def mask_obs(readings,rig,handle):
    return m.Observation(np.zeros((len(readings),m.H,m.W,3),np.uint8),
                np.stack([r.mask for r in readings]),np.stack([r.available for r in readings]),
                tuple(r.view for r in readings),rig,handle)

def bank():
    # Generic, fixed geometry alternatives used only to prioritize acquisitions.
    yield m.Hypothesis("flat"),"straight"
    yield m.Hypothesis("paint",6.,1.,45,0),"straight"
    for radius in (4.5,6.5):
        for stretch,angle in ((0.,0),(1.5,45)):
            for kind,depth in (("groove",2),("pocket",6),("through",10)):
                yield m.Hypothesis(kind,radius,stretch,angle,depth),"straight"
    for kind,depth in (("pocket",6),("through",10)):
        for v in ("taper","asymmetric"):
            yield m.Hypothesis(kind,6.5,1.5,45,depth),v
    yield m.Hypothesis("pocket",6.5,1.5,45,6),"slope"
    yield m.Hypothesis("pocket",6.5,0.,0,8),"straight"
HYPOTHESES=tuple(bank())

@lru_cache(maxsize=None)
def candidate_features(handle,rig,views):
    return tuple(m.render_geometry(*b.variant_geometry(h,handle,v),rig,views) for h,v in HYPOTHESES)

@lru_cache(maxsize=None)
def scenario_reading(k,handle,view,modality):
    h,v=HYPOTHESES[k];occ,_=b.variant_geometry(h,handle,v)
    r=predicted_reading(occ,view,modality)
    return r,cell_evidence(r)[0]

def weights(o,received):
    fits=candidate_features(o.handle,o.rig,o.views)
    scores=[]
    for k,f in enumerate(fits):
        x,_=m.score_features(f,o);s=0. if x is None else x
        for r in received:
            pr,_=scenario_reading(k,o.handle,r.view,r.modality)
            av=r.available;roi=m.camera(r.view).roi.reshape(m.H,m.W);q=av&roi
            denom=max(1,int(q.sum()))
            s+=float(((r.mask^pr.mask)&q).sum())/denom
            d=q&r.mask&pr.mask&(r.lo>=0)
            mismatch=d&((pr.lo<r.lo)|(pr.lo>r.hi))
            s+=.5*float(mismatch.sum())/denom
        scores.append(s)
    a=np.array(scores);rel=a-a.min()
    # Small floor retains opposing possibilities; weights are not probabilities.
    w=np.exp(-rel/.04)+.03;return w/w.sum()

def choose(o,received,arm):
    if arm not in REQUEST_ARMS or len(received)>=BUDGET:raise ValueError("bad policy/budget")
    modality="range" if arm.endswith("range") else "mask"
    if any(r.modality!=modality or r.view not in ACQUIRE for r in received):raise ValueError("unexpected response history")
    used={r.view for r in received}
    if arm in FIXED:return FIXED[arm][len(received)],{}
    initial=from_obs(o);count,fresh,protected=evidence(initial,received)
    scope=b.base_grid(o.handle)&m.LOCAL&~protected&((count<2)|~fresh)
    w=weights(o,received);p=np.zeros(m.GRID,float)
    for k,(h,v) in enumerate(HYPOTHESES):
        occ,_=b.variant_geometry(h,o.handle,v);p+=w[k]*(~occ)
    value=scope*(.18+p+2*p*(1-p))*(1+.55*(count==1))
    opts={}
    prior_axes={direction(r.view) for r in initial+list(received)}
    for view in ACQUIRE:
        if view in used:continue
        e=np.zeros(m.GRID,float)
        for k in range(len(w)):
            _,empty=scenario_reading(k,o.handle,view,modality);e+=w[k]*empty
        score=float((e*value).sum())
        if direction(view) in prior_axes:score*=.02
        opts[view]=round(score,8)
    return min(opts,key=lambda v:(-opts[v],list(ACQUIRE).index(v))),opts

def source_identity(o,received,policy):
    return b.obj_digest(dict(policy=policy,initial=m.signature(o),readings=[r.identity() for r in received]))

def propose(o,received,policy):
    if policy not in POLICIES:raise ValueError("bad policy")
    if policy in REQUEST_ARMS and len(received)!=BUDGET:raise ValueError("budget not completed")
    if policy not in REQUEST_ARMS and received:raise ValueError("control has acquisition")
    if policy in REQUEST_ARMS and any(r.view not in ACQUIRE or r.modality!=("range" if policy.endswith("range") else "mask") for r in received):
        raise ValueError("invalid received observation")
    initial=from_obs(o);count,fresh,protected=evidence(initial,received)
    base=b.base_grid(o.handle);current=base.copy();allobs=mask_obs(initial+list(received),o.rig,o.handle)
    allowed=base&m.LOCAL&(count>=2)&~protected
    if policy in REQUEST_ARMS:allowed&=fresh
    if policy=="no-edit":allowed[:]=False
    prior=base.copy();attempts=[];seen=np.zeros(m.GRID,bool)
    for scale in b.SCALES:
        q=allowed & (b.RAD<=scale)&~seen;seen|=q
        ids=b._ordered_ids(q)
        for start in range(0,len(ids),STROKE):
            if len(attempts)>=CAP or int((prior!=current).sum())>=LIMIT:break
            block=ids[start:start+min(STROKE,LIMIT-int((prior!=current).sum()))]
            d=current.copy();d.ravel()[block]=False
            reasons=b.gate(current,d,allobs,allowed)
            if (protected&current&~d).any():reasons.append("protected_surface")
            attempts.append(dict(scale=scale,ids=block.tolist(),before=b.grid_digest(current),
                    after=b.grid_digest(d) if not reasons else b.grid_digest(current),accepted=not reasons,reasons=reasons))
            if not reasons:current=d
    removed=base&~current
    if (removed&~allowed).any():raise ValueError("outside authority")
    tx=dict(schema="ns4-new-transaction-v1",policy=policy,source=source_identity(o,received,policy),
            base=b.grid_digest(base),result=b.grid_digest(current),ids=np.flatnonzero(removed).tolist(),strokes=attempts,
            allowed=int(allowed.sum()),unresolved=int((allowed&current).sum()),conflicting=int((base&m.LOCAL&(count>0)&protected).sum()),
            new_evidence=int((base&m.LOCAL&fresh).sum()),protected=int((base&m.LOCAL&protected).sum()))
    tx["sha256"]=b.obj_digest(tx)
    return current,tx

def rollback(current,tx):
    b.valid_grid(current);q=dict(tx);sha=q.pop("sha256",None)
    if sha!=b.obj_digest(q) or q["schema"]!="ns4-new-transaction-v1":raise ValueError("altered transaction")
    ids=q["ids"]
    if (type(ids)!=list or any(type(i)!=int or not 0<=i<m.N for i in ids) or ids!=sorted(set(ids))
        or len(ids)>LIMIT or not m.LOCAL.ravel()[ids].all()):raise ValueError("invalid edit IDs")
    if b.grid_digest(current)!=q["result"]:raise ValueError("stale result")
    if current.ravel()[ids].any():raise ValueError("removed cell present")
    recovered=current.copy();recovered.ravel()[ids]=True
    if b.grid_digest(recovered)!=q["base"]:raise ValueError("rollback mismatch")
    return recovered

def holdout(base,after,readings,rig,handle):
    if np.array_equal(base,after):return "no-edit"
    delta=base&~after
    if not any((r.available.ravel()&np.r_[delta.ravel(),False][m.camera(r.view).idx].any(1)).any() for r in readings):
        return "holdout_unavailable"
    if b.new_loss(base,after,mask_obs(readings,rig,handle)):return "holdout_foreground_loss"
    for r in readings:
        if (delta&cell_evidence(r)[1]).any():return "holdout_surface_conflict"
    return "accepted"
