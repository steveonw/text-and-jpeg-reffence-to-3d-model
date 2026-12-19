"""NS.3 bounded, reversible negative-space brush, registered discrete fixtures.

This is a remove-only experimental transaction layer. Pixel evidence is conditional
on exact calibration and mask trust; no continuous-geometry or photography claim.
All arm edits are to temporary copies. Shadow geometry is never a certificate.
"""
import hashlib
from dataclasses import asdict
import numpy as np
from scipy import ndimage
import negative_space_ns2 as m

ARMS=("no-edit","hypothesis","direct-one","direct-two","guided-one")
SCALES=(3.,6.,9.,10.5)  # world-cell units, same centered cylindrical footprint/depth
STROKE_LIMIT=192
EDIT_LIMIT=2048
ATTEMPT_LIMIT=24
MIN_SHAPE_GAIN=.004
VARIANTS=("straight","taper","slope","asymmetric","taper_asymmetric")
STRUCT=ndimage.generate_binary_structure(3,1)
RAD=np.hypot(m.X+.5-18,m.Z+.5-18)
LAYER=m.TOP-m.Y+1
PROTOCOL=dict(schema="ns3-brush-v1",arms=ARMS,scales=SCALES,stroke_limit=STROKE_LIMIT,
              edit_limit=EDIT_LIMIT,attempt_limit=ATTEMPT_LIMIT,variants=VARIANTS,
              shape_gain=MIN_SHAPE_GAIN,relative_shape_gain=.10,
              scope="registered slab LOCAL only, remove only, shallow first within scale",
              background="available binary background, independent antipodal axes counted once",
              safeguards="new foreground losses, increasing solid components, every new through component must contain a witnessed path; no edits based on holdout",
              holdout="veto whole transaction on new lost foreground or no available heldout ray through any changed cell; no refit",
              ns2=m.PROTOCOL)

def require(ok,msg):
    if not ok:raise ValueError(msg)

def valid_grid(g):
    require(isinstance(g,np.ndarray) and g.shape==m.GRID and g.dtype==bool,"invalid grid")

def grid_digest(g):
    valid_grid(g)
    return hashlib.sha256(b"ns3-grid-v1:"+str(m.GRID).encode()+g.tobytes(order="C")).hexdigest()

def obj_digest(o):
    return hashlib.sha256(m.canonical(o)).hexdigest()

def base_grid(handle=False):
    require(type(handle)==bool,"invalid handle")
    return m.BODY | (m.HANDLE if handle else False)

def variant_geometry(h, handle, variant="straight"):
    """A small train-only alternative bank, not a free-form curve fitter.
    A tapered/tilted/free-form pocket can project like a circle."""
    require(variant in VARIANTS,"unknown variant")
    if variant=="straight" or h.depth==0:return m.geometry(h,handle)
    a=np.deg2rad(h.angle);x=m.X+.5-18;z=m.Z+.5-18
    u=x*np.cos(a)+z*np.sin(a);v=-x*np.sin(a)+z*np.cos(a)
    q=np.hypot(u/(h.radius+h.stretch),v/(h.radius-h.stretch))
    ang=np.arctan2(v/(h.radius-h.stretch),u/(h.radius+h.stretch))
    boundary=np.ones_like(q)
    if "asymmetric" in variant:
        boundary=1+.20*np.cos(ang)-.13*np.cos(2*ang)+.09*np.sin(3*ang)
    if "taper" in variant:
        boundary=boundary*np.clip(1-.34*(LAYER-1)/max(1,h.depth-1),.66,1.)
    depth=np.full(m.GRID,h.depth,dtype=float)
    if variant=="slope" and h.kind!="through":
        low=1 if h.kind=="groove" else 3
        depth=np.clip(np.rint(h.depth-1.6*u/max(h.radius,1)),low,m.THICKNESS-1)
    removal=m.BODY & (q<=boundary) & (LAYER<=depth) & (LAYER>=1)
    occ=base_grid(handle)&~removal
    inside=np.zeros((m.N,6),bool)
    for f,n in enumerate(m.NORMALS.astype(int)):
        ax=int(np.flatnonzero(n)[0])
        inside[:,f]=(occ & np.roll(removal,-int(n[ax]),axis=ax)).ravel()
    return occ,inside

def choose_shape(pred,obs):
    """Class selection comes from NS.2. Extra variants can improve a fixed
    nonzero-depth winner but cannot promote unknown or change class."""
    if pred["decision"]=="unknown":return None
    h=m.Hypothesis(**pred["winner"]["hypothesis"])
    require(h.kind==pred["decision"],"class mismatch")
    chosen=None;records=[]
    for v in VARIANTS if h.depth else ("straight",):
        occ,inner=variant_geometry(h,obs.handle,v)
        if h.kind=="through" and not m.connected_path(~occ):continue
        if h.kind!="through" and m.connected_path(~occ):continue
        f=m.render_geometry(occ,inner,obs.rig,obs.views)
        s,a=m.score_features(f,obs)
        if s is None:continue
        rec=dict(variant=v,score=s,albedo=a.tolist())
        records.append(rec)
    if not records:return None
    first=records[0];best=min(records,key=lambda v:(v["score"],v["variant"]))
    chosen=best if first["score"]-best["score"]>=max(MIN_SHAPE_GAIN,.10*first["score"]) else first
    return dict(hypothesis=asdict(h),**chosen,alternatives=records)

def support_counts(obs):
    """Count unique line directions, not cameras. Opposite views share an axis.
    Different available background rays in one direction constitute one witness."""
    axes={}
    for i,v in enumerate(obs.views):
        d=m._unit(m.VIEWS[v]);j=int(np.flatnonzero(abs(d)>1e-10)[0])
        if d[j]<0:d=-d
        axis=tuple(np.round(d,10))
        visited=axes.setdefault(axis,np.zeros(m.N+1,bool))
        available=obs.available[i].ravel()
        bg=available & ~obs.mask[i].ravel()
        visited[m.camera(v).idx[bg].ravel()]=True
    counts=np.zeros(m.N,np.uint8)
    for g in axes.values():counts+=g[:m.N]
    return counts.reshape(m.GRID)

def projected(occ,view):
    valid_grid(occ)
    return np.r_[occ.ravel(),False][m.camera(view).idx].any(1).reshape(m.H,m.W)

def loss_map(occ,obs):
    return np.stack([obs.available[i]&obs.mask[i]&~projected(occ,v) for i,v in enumerate(obs.views)])

def new_loss(before,after,obs):
    return int((loss_map(after,obs)&~loss_map(before,obs)).sum())

def components(g):
    return int(ndimage.label(g,STRUCT)[1])

def gate(before,after,obs,evidence):
    valid_grid(before);valid_grid(after)
    reasons=[]
    if (after&~before).any() or ((before^after)&~m.LOCAL).any():reasons.append("out_of_scope")
    if new_loss(before,after,obs):reasons.append("new_train_foreground_loss")
    if not after.any() or components(after)>components(before):reasons.append("new_solid_disconnection")
    if m.connected_path(~after):
        labs,n=ndimage.label(~after & m.BODY,STRUCT)
        top=np.unique(labs[:,m.TOP,:]);bottom=np.unique(labs[:,m.BOTTOM,:])
        spanning=np.intersect1d(top[top!=0],bottom[bottom!=0])
        for label in spanning:
            component=labs==label
            if not m.connected_path(component&evidence):
                reasons.append("unsupported_through_path");break
    return reasons

def candidate_mask(base,obs,arm,shape):
    require(arm in ARMS,"unknown arm")
    count=support_counts(obs)
    require(np.array_equal(count>0,m.observed_empty(obs)),"ray evidence disagreement")
    hypothesis=np.zeros(m.GRID,bool)
    if shape is not None:
        h=m.Hypothesis(**shape["hypothesis"])
        target,_=variant_geometry(h,obs.handle,shape["variant"])
        hypothesis=base&~target
    if arm=="no-edit":allowed=np.zeros(m.GRID,bool)
    elif arm=="hypothesis":allowed=hypothesis
    elif arm=="direct-one":allowed=count>=1
    elif arm=="direct-two":allowed=count>=2
    else:allowed=hypothesis&(count>=1)
    return base&m.LOCAL&allowed,count,hypothesis

def _ordered_ids(mask):
    ids=np.flatnonzero(mask)
    # Distance first within this annular scale, then shallow layers, then index.
    q=np.lexsort((ids,LAYER.ravel()[ids],RAD.ravel()[ids]))
    return ids[q]

def propose(base,obs,arm,shape=None):
    """Return candidate transaction and unchanged prior. No private observations.
    Each bounded stroke either commits on a scratch copy or abstains in full."""
    valid_grid(base)
    require(np.array_equal(base,base_grid(obs.handle)),"wrong registered prior")
    allowed,count,hyp=candidate_mask(base,obs,arm,shape)
    current=base.copy();strokes=[]
    # For direct-two the required path itself must be independently corroborated.
    evidence=count>=(2 if arm=="direct-two" else 1)
    authority_path=m.connected_path(evidence)
    seen=np.zeros(m.GRID,bool);attempted=0
    limit=False
    for scale in SCALES:
        pool=allowed & (RAD<=scale) & ~seen
        seen|=pool
        ids=_ordered_ids(pool)
        for i in range(0,len(ids),STROKE_LIMIT):
            if attempted>=ATTEMPT_LIMIT or int((base!=current).sum())>=EDIT_LIMIT:
                limit=True;break
            batch=ids[i:i+min(STROKE_LIMIT,EDIT_LIMIT-int((base!=current).sum()))]
            if not len(batch):limit=True;break
            after=current.copy();after.ravel()[batch]=False
            reasons=gate(current,after,obs,evidence)
            record=dict(scale=scale,ids=batch.tolist(),before=grid_digest(current),
                        after=grid_digest(after) if not reasons else grid_digest(current),
                        accepted=not reasons,reasons=reasons)
            strokes.append(record);attempted+=1
            if not reasons:current=after
        if limit:break
    removed=base&~current; ids=np.flatnonzero(removed).tolist()
    tx=dict(schema="ns3-transaction-v1",arm=arm,source=m.signature(obs),
            base=grid_digest(base),result=grid_digest(current),
            ids=ids,strokes=strokes,authority_path=authority_path,
            allowed=int(allowed.sum()),unresolved=int((allowed&current).sum()),limit_hit=limit,
            shadow_only_hypothesis=int((hyp&(count==0)).sum()),
            hypothesis_only_preview=np.flatnonzero(hyp&(count==0)&base&m.LOCAL).tolist())
    tx["sha256"]=obj_digest(tx)
    require(not (removed&~allowed).any(),"unauthorized edit")
    return current,tx

def _check_tx(tx):
    q=dict(tx);sha=q.pop("sha256",None)
    require(sha==obj_digest(q),"transaction changed")
    require(q.get("schema")=="ns3-transaction-v1","transaction version")
    ids=q["ids"]
    require(type(ids)==list and all(type(i)==int and 0<=i<m.N for i in ids) and ids==sorted(set(ids)),"bad edit IDs")
    require(len(ids)<=EDIT_LIMIT,"edit limit exceeded")
    require(all(m.LOCAL.ravel()[ids]),"outside brush scope")

def replay(base,obs,tx,shape=None):
    """Regenerate authorization, strokes, order and hashes before applying."""
    _check_tx(tx)
    require(grid_digest(base)==tx["base"] and m.signature(obs)==tx["source"],"stale model/evidence")
    after,expected=propose(base,obs,tx["arm"],shape)
    require(tx==expected,"transaction differs from verified replay")
    return after

def rollback(current,tx):
    """Reject stale or altered result; exact inverse on a copy."""
    valid_grid(current);_check_tx(tx)
    require(grid_digest(current)==tx["result"],"stale edited model")
    restored=current.copy()
    require(not restored.ravel()[tx["ids"]].any(),"edited cell present")
    restored.ravel()[tx["ids"]]=True
    require(grid_digest(restored)==tx["base"],"rollback hash differs")
    return restored

def holdout_gate(base,edited,held):
    """Heldout is veto-only, never grants authority. Preserve baseline if
    all held-out observations unavailable or any new foreground ray vanishes."""
    valid_grid(base);valid_grid(edited)
    if np.array_equal(base,edited):return "no_edit"
    delta=np.r_[(base&~edited).ravel(),False]
    relevant=any((held.available[i].ravel() & delta[m.camera(v).idx].any(1)).any() for i,v in enumerate(held.views))
    if not relevant:return "holdout_unavailable"
    if new_loss(base,edited,held):return "holdout_foreground_loss"
    return "accepted"

def metrics(base,after,true,obs):
    delta=base&~after;target=base&~true
    n=int(target.sum());false=int((delta&~target).sum());correct=int((delta&target).sum())
    return dict(removed=int(delta.sum()),correct=correct,false=false,missed=n-correct,
                target=n,iou=float((after&true).sum()/max(1,(after|true).sum())),
                new_train_loss=new_loss(base,after,obs),components=components(after),
                path=m.connected_path(~after),true_path=m.connected_path(~true),
                exact=bool(np.array_equal(after,true)))
