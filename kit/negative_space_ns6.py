"""NS.6: independent sparse review coverage of a frozen NS.5 brush.

A possible hit is protected, not a declaration of occupied geometry. A ray
with uncertain raster correspondence certifies only the intersection of
prefixes of all feasible rays. Nothing outside the frozen delta is edited.
"""
from functools import lru_cache
import numpy as np
from scipy import ndimage
import negative_space_ns2 as m
import negative_space_ns3 as b
import negative_space_ns5 as a

POLICIES=("whole","select_nominal","select_robust","cover_robust")
PLANS=("legacy","coverage")
PROTOCOL=dict(schema="ns6-v1",policies=POLICIES,plans=PLANS,
    budget="same frozen NS5 acquisition, 2Q rays; 2 independent review views of Q/2, total 3Q",
    partition="possible hit union overrides guaranteed empty intersection; unobserved otherwise",
    uncertainty="known bounded horizontal raster offset +/-1; ordinal interval; missing no evidence",
    planning="legacy or greedy weighted coverage of candidate-visible delta, components balanced; predictions not evidence",
    scope="synthetic registered voxel prior; accuracy conditional on independent truthful calibrated review")

def check_tx(size,tx):
    base=a.prior(size)
    q=dict(tx);sha=q.pop("sha256",None)
    if sha!=b.obj_digest(q) or q.get("schema")!="ns5-transaction-v1" or q.get("prior_size")!=size or q.get("base")!=b.grid_digest(base):raise ValueError("frozen transaction provenance")
    ids=q["ids"]
    if type(ids)!=list or any(type(i)!=int or not 0<=i<m.N for i in ids) or ids!=sorted(set(ids)) or len(ids)>a.LIMIT or not base.ravel()[ids].all():raise ValueError("invalid frozen IDs")
    after=base.copy();after.ravel()[ids]=False
    if b.grid_digest(after)!=tx["result"] or not np.array_equal(a.rollback(after,tx),base):raise ValueError("invalid frozen result")
    return base,after

@lru_cache(maxsize=4096)
def rays(v,p,offset):
    lo=max(p-p%m.W,p-offset);hi=min(p-p%m.W+m.W-1,p+offset)
    return tuple(m.camera(v).idx[i][m.camera(v).idx[i]!=m.N] for i in range(lo,hi+1))

def decode(size,rec,robust=True):
    if set(rec)!={"view","pixel","lo","hi","available","offset"} or type(rec["offset"])!=int or rec["offset"] not in (0,1):raise ValueError("review schema/offset")
    nominal={k:v for k,v in rec.items() if k!="offset"}
    v,p,lo,hi,av=a.validate_read(size,nominal)
    if v not in a.REVIEW:raise ValueError("non-review source")
    if not av:return set(),set()
    possible=[];hits=set()
    for ray in rays(v,p,rec["offset"] if robust else 0):
        # Infeasible first-hit ordinal excludes that coordinate hypothesis.
        if lo>=0 and lo>=len(ray):continue
        possible.append(set(map(int,ray if lo<0 else ray[:lo])))
        if lo>=0:hits.update(map(int,ray[lo:min(hi+1,len(ray))]))
    if not possible:raise ValueError("no feasible review ray")
    return set.intersection(*possible),hits

def partition(size,tx,reads,q,robust=True):
    base,after=check_tx(size,tx);delta=set(tx["ids"]);seen=set();empty=set();hit=set();n=0
    if q not in a.QUOTAS or len(reads)!=q:raise ValueError("review budget")
    views={r["view"] for r in reads}
    if len(views)!=2 or len({a.axis(v) for v in views})!=2 or any(sum(x["view"]==v for x in reads)!=q//2 for v in views):raise ValueError("review view budget")
    for r in reads:
        k=(r["view"],r["pixel"])
        if k in seen:raise ValueError("repeat review measurement")
        seen.add(k);e,h=decode(size,r,robust);empty.update(e);hit.update(h);n+=int(r["available"])
    protected=delta&hit;confirmed=(delta&empty)-protected;unknown=delta-confirmed-protected
    return dict(confirmed=sorted(confirmed),protected=sorted(protected),unknown=sorted(unknown),available=n)

def coverage_plan(size,tx,q,legal,offset):
    base,after=check_tx(size,tx)
    if q not in a.QUOTAS or offset not in (0,1) or not set(legal)<=set(a.REVIEW) or len(set(legal))!=len(legal) or len(legal)<2:raise ValueError("review inventory")
    delta=base&~after;deltaids=set(tx["ids"]);labs,n=ndimage.label(delta,a.STRUCT);weights=np.zeros(m.N+1)
    # Small disconnected components get a bounded priority increase.
    for i in range(1,n+1):
        mask=labs.ravel()==i;weights[:m.N][mask]=1+min(3.,4./np.sqrt(mask.sum()))
    options={}
    for v in legal:
        px=a.legal_pixels(size,v);cb=a.code_grid(base,v);ca=a.code_grid(after,v)
        cert=[];probe=[]
        for p in px:
            p=int(p);nom=m.camera(v).idx[p];nom=nom[nom!=m.N]
            lo=int(ca[p]);possible=[]
            for ray in rays(v,p,offset):
                if lo>=0 and lo>=len(ray):continue
                possible.append(set(map(int,ray if lo<0 else ray[:lo])))
            e=(set.intersection(*possible) if possible else set()) & deltaids
            # Probe the first proposed cut visible in the unchanged prior;
            # a true occupied surface here could contradict the proposal.
            h=int(cb[p]);z={int(nom[h])} if 0<=h<len(nom) and delta.ravel()[nom[h]] else set()
            cert.append(np.array(sorted(e),int));probe.append(np.array(sorted(z),int))
        options[v]=(px,cert,probe)
    chosen=[];used=set();remain=weights.copy();tested=np.zeros(m.N+1);tested[:m.N]=delta.ravel()
    for _ in range(2):
        ranked=[]
        for v,(px,cert,probe) in options.items():
            if a.axis(v) in used:continue
            w=remain.copy();u=tested.copy();gain=0.;pick=[];picked=set()
            # Vectorized sparse candidate incidence for greedily reweighting.
            maxc=max((len(z) for z in cert),default=0);mat=np.full((len(px),max(1,maxc)),m.N,int)
            hp=np.full(len(px),m.N,int)
            for j,z in enumerate(cert):mat[j,:len(z)]=z
            for j,z in enumerate(probe):
                if len(z):hp[j]=z[0]
            for j in range(q//2):
                score=w[mat].sum(1)+.65*u[hp];score[list(picked)]=-np.inf
                k=int(np.argmax(score));gain+=float(score[k]);picked.add(k);pick.append(int(px[k]));w[cert[k]]*=.12;u[probe[k]]*=.12
            if gain==0.:pick=a.spread(size,v,q//2)
            ranked.append((v,pick,round(gain,8),w,u))
        v,p,g,remain,tested=min(ranked,key=lambda x:(-x[2],list(a.REVIEW).index(x[0])))
        chosen.append(dict(view=v,pixels=p,priority=g));used.add(a.axis(v))
    return chosen

def apply(size,o,acquired,tx,review,q,policy):
    if policy not in POLICIES:raise ValueError("review policy")
    base,proposed=check_tx(size,tx)
    part=partition(size,tx,review,q,robust=policy in ("select_robust","cover_robust"))
    current=base.copy();log=[]
    if policy=="whole":
        verdict=a.review_veto(size,tx,[{k:v for k,v in r.items() if k!="offset"} for r in review],q)
        if verdict in ("accepted","no-edit"):current=proposed.copy()
    else:
        allow=set(part["confirmed"]);verdict="selective"
        # Re-run each accepted original stroke on the reduced candidate;
        # removals not independently witnessed are not silently retained.
        for stroke in tx["strokes"]:
            if stroke["reasons"]:continue
            ids=sorted(allow.intersection(stroke["ids"]));after=current.copy();after.ravel()[ids]=False;reason=[]
            if not ids:continue
            if a.new_lost(current,after,o,acquired):reason.append("foreground_loss")
            if b.components(after)>b.components(current):reason.append("solid_disconnection")
            for dim,region in a.component_spans(base,~after):
                allowed=np.zeros(m.N,bool);allowed[list(allow)]=True
                if not a.spans(base,region&allowed.reshape(m.GRID),dim):reason.append("unsupported_opposite_face_path");break
            log.append(dict(ids=ids,before=b.grid_digest(current),after=b.grid_digest(after) if not reason else b.grid_digest(current),reasons=reason))
            if not reason:current=after
    ids=np.flatnonzero(base&~current).tolist()
    if not set(ids)<=set(tx["ids"]) or policy!="whole" and not set(ids)<=set(part["confirmed"]):raise ValueError("review outside authority")
    journal=dict(schema="ns6-reviewed-v1",policy=policy,prior_size=size,base=b.grid_digest(base),result=b.grid_digest(current),parent=tx["sha256"],
        review=b.obj_digest(review),partition=part,ids=ids,strokes=log,verdict=verdict)
    journal["sha256"]=b.obj_digest(journal)
    return current,journal

def rollback(current,j):
    z=dict(j);sha=z.pop("sha256",None)
    if z.get("schema")!="ns6-reviewed-v1" or sha!=b.obj_digest(z) or b.grid_digest(current)!=z["result"]:raise ValueError("changed reviewed journal")
    ids=z["ids"];base=a.prior(z["prior_size"])
    if ids!=sorted(set(ids)) or any(type(i)!=int or not 0<=i<m.N for i in ids) or not base.ravel()[ids].all() or current.ravel()[ids].any():raise ValueError("invalid reviewed IDs")
    out=current.copy();out.ravel()[ids]=True
    if b.grid_digest(out)!=z["base"] or not np.array_equal(out,base):raise ValueError("review rollback mismatch")
    return out
