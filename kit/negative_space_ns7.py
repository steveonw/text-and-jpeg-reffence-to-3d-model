"""NS.7 — source-lineage aware independent review, synthetic calibration anchors.

A source family is upstream provenance, not a camera direction. Review
itself never expands an NS.5 frozen delta. Nominal arms are controls.
"""
import itertools
import numpy as np
import negative_space_ns2 as m
import negative_space_ns3 as b
import negative_space_ns5 as a
import negative_space_ns6 as ns6

CHANNELS=("A","B","C")
SCHEDULES={"AA":("A","A"),"AB":("A","B"),"BB":("B","B"),"BC":("B","C")}
POLICIES={
    "same_nominal":("AA",0,False),
    "same_calibrated":("AA",0,True),
    "split_union":("AB",0,True),
    "split_external":("AB",1,True),
    "external_nominal":("BB",1,False),
    "external_range":("BB",1,True),
    "diverse_external":("BC",1,True),
    "diverse_two":("BC",2,True),
}
ANCHORS=((12,1),(20,-1))
BOUNDS=tuple(itertools.product((-1,0,1),repeat=2))
PROTOCOL=dict(schema="ns7-v1",channels=CHANNELS,schedules=SCHEDULES,policies=POLICIES,
    budget="same NS5 two Q-ray acquisitions; two review views each Q/2 attempts including 2 calibration anchor samples and Q/2-2 geometry pixels; total 3Q",
    calibration="ideal external two-step fiducial readings z=base+slope*pixel_offset+ordinal_bias; integer offsets, biases +/-1; interval fit, require at least one valid anchor",
    authority="intersection of feasible empty prefixes, union of possible hits; external source lineages must differ from A; two-family policy requires two external lineages per cell",
    mask_rgb="background alone witnesses an empty ray; foreground and RGB never supply depth; preserve possible foreground rays",
    provenance="declared upstream lineage; shared unrecognized faults may defeat agreement; not proof of actual independence")
def channel_map(x):
    if set(x)!=set(CHANNELS):raise ValueError("channel inventory")
    for c,z in x.items():
        if set(z)!={"lineage","modality"} or not isinstance(z["lineage"],str) or not z["lineage"] or z["modality"] not in ("range","mask_rgb") or c in ("A","B") and z["modality"]!="range":raise ValueError("channel metadata")
    return x

def calibration(anchors,anchored=True):
    if len(anchors)!=2:raise ValueError("two anchors required")
    feasible=list(BOUNDS);available=0
    for i,r in enumerate(anchors):
        if set(r)!={"anchor","available","lo","hi"} or type(r["anchor"])!=int or r["anchor"]!=i or type(r["available"])!=bool or type(r["lo"])!=int or type(r["hi"])!=int:raise ValueError("anchor schema")
        if not r["available"]:
            if r["lo"]!=0 or r["hi"]!=0:raise ValueError("unavailable anchor value")
            continue
        if not 0<=r["lo"]<=r["hi"]<=40:raise ValueError("anchor interval")
        available+=1;base,slope=ANCHORS[i]
        feasible=[(u,d) for u,d in feasible if r["lo"]<=base+slope*u+d<=r["hi"]]
    if not anchored:return [(0,0)],"nominal",available
    if not available:return [],"missing",0
    if not feasible:return [],"conflict",available
    return feasible,"exact" if len(feasible)==1 else "bounded",available

def ray(v,p,u):
    x=p%m.W+u
    if not 0<=x<m.W:return None
    ids=m.camera(v).idx[p+u]
    return ids[ids!=m.N]

def validate_geometry(size,v,rec,modality):
    if set(rec)!={"pixel","available","state","lo","hi","rgb"} or type(rec["pixel"])!=int or type(rec["available"])!=bool or type(rec["lo"])!=int or type(rec["hi"])!=int:raise ValueError("geometry schema")
    p=rec["pixel"]
    if v not in a.REVIEW or p not in a.legal_pixels(size,v):raise ValueError("review pixel")
    state=rec["state"];rgb=rec["rgb"]
    if not rec["available"]:
        if state!="unavailable" or rec["lo"]!=0 or rec["hi"]!=0 or rgb is not None:raise ValueError("unavailable geometry")
    elif modality=="range":
        if state not in ("empty","hit") or rgb is not None or (state=="empty" and (rec["lo"]!=0 or rec["hi"]!=0)) or (state=="hit" and not -2<=rec["lo"]<=rec["hi"]<=m.camera(v).idx.shape[1]+2):raise ValueError("range reading")
    elif modality=="mask_rgb":
        if state not in ("empty","foreground") or rec["lo"]!=0 or rec["hi"]!=0 or type(rgb)!=list or len(rgb)!=3 or any(type(x)!=int or not 0<=x<=255 for x in rgb):raise ValueError("mask/RGB reading")
    else:raise ValueError("modality")
    return p,state

def decode(size,v,rec,modality,feasible):
    """Return guaranteed empty, possible hit, possible foreground rays, feasible flag."""
    p,state=validate_geometry(size,v,rec,modality)
    if not rec["available"] or not feasible:return set(),set(),[],False
    prefixes=[];hits=set();fg=[]
    for u,d in feasible:
        r=ray(v,p,u)
        if r is None:continue
        if state=="empty":prefixes.append(set(map(int,r)))
        elif state=="foreground":
            # Foreground/RGB cannot locate depth. Preserve sampled foreground.
            if len(r):prefixes.append(set());fg.append(tuple(map(int,r)))
        else:
            lo,hi=rec["lo"]-d,rec["hi"]-d
            if hi<0 or lo>=len(r):continue
            lo=max(0,lo);hi=min(len(r)-1,hi)
            prefixes.append(set(map(int,r[:lo])));hits.update(map(int,r[lo:hi+1]))
            fg.append(tuple(map(int,r)))
    if not prefixes:return set(),set(),[],False
    return set.intersection(*prefixes),hits,fg,True

def plans(size,tx,q,legal):
    # Reserve two measured calibration anchors in each view. Every schedule
    # consumes exactly the same geometry pixels and camera directions.
    return [dict(view=z["view"],pixels=z["pixels"][:q//2-2],anchors=[0,1]) for z in a.review_plan(size,tx,q,legal)]

def partition(size,tx,q,blocks,channels,policy):
    if policy not in POLICIES:raise ValueError("policy")
    base,proposal=ns6.check_tx(size,tx);meta=channel_map(channels);schedule,n_external,anchored=POLICIES[policy];expected=SCHEDULES[schedule]
    if q not in a.QUOTAS or len(blocks)!=2 or tuple(r["channel"] for r in blocks)!=expected or len({a.axis(r["view"]) for r in blocks})!=2:raise ValueError("review schedule")
    delta=set(tx["ids"]);positive=set();witness={};foreground=[];cal=[];available=0;valid=0;rgb_dark=0;mask_fg=0;mask_disagree=0
    for block in blocks:
        if set(block)!={"channel","view","anchors","geometry"} or len(block["geometry"])!=q//2-2 or len({r["pixel"] for r in block["geometry"]})!=q//2-2:raise ValueError("review budget")
        c=block["channel"];v=block["view"];lineage=meta[c]["lineage"];modality=meta[c]["modality"]
        states,verdict,count=calibration(block["anchors"],anchored);cal.append(dict(channel=c,view=v,lineage=lineage,status=verdict,feasible=[list(z) for z in states],anchors_available=count))
        available+=count;support=witness.setdefault(lineage,set())
        for r in block["geometry"]:
            available+=int(r["available"])
            e,h,f,ok=decode(size,v,r,modality,states);valid+=int(ok)
            positive.update(h);support.update(e);foreground.extend(f)
            if modality=="mask_rgb" and r["available"]:
                mask_fg+=int(r["state"]=="foreground")
                rgb_dark+=int(r["state"]=="foreground" and sum(r["rgb"])/3<110)
                predicted=bool(proposal.ravel()[ray(v,r["pixel"],0)].any())
                mask_disagree+=int(predicted!=(r["state"]=="foreground"))
    origin=meta["A"]["lineage"];eligible={i:set() for i in delta}
    for lineage,e in witness.items():
        if n_external and lineage==origin:continue
        for i in delta&e:eligible[i].add(lineage)
    enough={i for i,z in eligible.items() if len(z)>=max(1,n_external)}
    protected=delta&positive;confirmed=enough-protected
    unknown=delta-confirmed-protected
    return dict(confirmed=sorted(confirmed),protected=sorted(protected),unknown=sorted(unknown),
        lineage_support={key:len(delta&val) for key,val in sorted(witness.items())},
        calibration=cal,available=available,valid_geometry=valid,
        rgb_dark_foreground=rgb_dark,mask_foreground=mask_fg,nominal_mask_disagrees=mask_disagree),foreground

def apply(size,o,acquired,tx,q,blocks,channels,policy):
    base,proposed=ns6.check_tx(size,tx);part,fg=partition(size,tx,q,blocks,channels,policy)
    allow=set(part["confirmed"]);current=base.copy();log=[]
    allowed=np.zeros(m.N,bool);allowed[list(allow)]=True;allowed=allowed.reshape(m.GRID)
    for stroke in tx["strokes"]:
        if stroke["reasons"]:continue
        ids=sorted(allow.intersection(stroke["ids"]));after=current.copy();after.ravel()[ids]=False;reasons=[]
        if not ids:continue
        if a.new_lost(current,after,o,acquired):reasons.append("foreground_loss")
        if any(current.ravel()[list(r)].any() and not after.ravel()[list(r)].any() for r in fg):reasons.append("review_foreground_loss")
        if b.components(after)>b.components(current):reasons.append("solid_disconnection")
        for dim,region in a.component_spans(base,~after):
            if not a.spans(base,region&allowed,dim):reasons.append("unsupported_opposite_face_path");break
        log.append(dict(ids=ids,before=b.grid_digest(current),after=b.grid_digest(after) if not reasons else b.grid_digest(current),reasons=reasons))
        if not reasons:current=after
    ids=np.flatnonzero(base&~current).tolist()
    if not set(ids)<=allow or not allow<=set(tx["ids"]):raise ValueError("outside review authority")
    j=dict(schema="ns7-reviewed-v1",policy=policy,prior_size=size,base=b.grid_digest(base),result=b.grid_digest(current),
        parent=tx["sha256"],review=b.obj_digest(blocks),channels=b.obj_digest(channels),partition=part,ids=ids,strokes=log)
    j["sha256"]=b.obj_digest(j);return current,j

def rollback(current,j):
    x=dict(j);sha=x.pop("sha256",None)
    if x.get("schema")!="ns7-reviewed-v1" or sha!=b.obj_digest(x) or b.grid_digest(current)!=x["result"]:raise ValueError("changed reviewed journal")
    ids=j["ids"];base=a.prior(j["prior_size"])
    if ids!=sorted(set(ids)) or any(type(i)!=int or not 0<=i<m.N for i in ids) or not base.ravel()[ids].all() or current.ravel()[ids].any():raise ValueError("invalid reviewed IDs")
    out=current.copy();out.ravel()[ids]=True
    if b.grid_digest(out)!=j["base"] or not np.array_equal(out,base):raise ValueError("rollback mismatch")
    return out
