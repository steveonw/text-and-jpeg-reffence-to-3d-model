"""NS.9: sparse first-hit range review of frozen NS.8 ADDITIONS.
Conditional evidence, not edit authority. No hidden data is needed for planning
or review. Only exact calibrated hits support occupancy; prefixes prove emptiness
conditional on the source; behind hits and uncertain intervals stay unresolved.
"""
import numpy as np
from negative_space_ns8 import digest,canonical,verify,packet_digest,axes,expand,FG,BG
ANCHORS=(4,11,19) # separate, externally known rig fiducial depths (synthetic)
OFFSETS=tuple(range(-2,3))
POLICIES=("spread_one","target_one","target_two","occlusion_one","occlusion_two")
BUDGETS=(48,96)
SCHEMA="ns9-request-v1"

def sealed(z):return dict(z,sha256=digest(z))
def check(z,schema):
    if not isinstance(z,dict) or z.get("schema")!=schema:raise ValueError("schema")
    keys=dict(z);sha=keys.pop("sha256",None)
    if sha!=digest(keys):raise ValueError("changed digest")
    return z

def ray(shape,r):
    if type(r)!=list or len(r)!=4 or any(type(x)!=int for x in r):raise ValueError("ray")
    a,n,u,v=r
    if a not in (0,1,2) or n not in (-1,1):raise ValueError("direction")
    axes=[i for i in range(3) if i!=a]
    if not 0<=u<shape[axes[0]] or not 0<=v<shape[axes[1]]:raise ValueError("pixel")
    t=np.arange(shape[a]);t=t if n==-1 else t[::-1]
    coords=[None]*3;coords[a]=t;coords[axes[0]]=np.full(len(t),u);coords[axes[1]]=np.full(len(t),v)
    return np.ravel_multi_index(tuple(coords),shape)

def potential_rays(p,j):
    g,_=verify(p,j);base=p.grid.ravel();add=set(j["add"]);s=p.grid.shape;rows={}
    if not add:return rows
    pixels=set()
    for k in add:
        pos=np.unravel_index(k,s)
        for a in range(3):
            u,v=(int(pos[i]) for i in range(3) if i!=a)
            for n in (-1,1):pixels.add((a,n,u,v))
    for r in sorted(pixels):
        ids=ray(s,list(r));prior=np.flatnonzero(base[ids]);stop=int(prior[0]) if len(prior) else len(ids)
        covered=tuple(int(k) for k in ids[:stop] if int(k) in add)
        if covered:rows[r]=(covered, bool(len(prior)), stop-int(np.flatnonzero(np.isin(ids,covered))[0]))
    return rows

def plan(p,j,budget,policy):
    if type(budget)!=int or budget not in BUDGETS or policy not in POLICIES:raise ValueError("policy/budget")
    rows=potential_rays(p,j);channels=["B","C"] if policy.endswith("_two") else ["B"]
    if not rows:channels=[]
    cap=(budget-len(channels)*len(ANCHORS))//max(1,len(channels))
    remaining=set(rows);picked=[];covered=set();hits=set()
    if policy=="spread_one":
        picked=sorted(rows,key=lambda r:(digest([j["sha256"],list(r)]),r))[:cap]
    else:
        while remaining and len(picked)<cap:
            # Cover novel candidate empty-prefix cells; diversify potential
            # first-hit locations as a tiebreaker. Never use target truth.
            def rank(r):
                cells,occludes,depth=rows[r]
                novel=len(set(cells)-covered)
                # An inserted foreground layer can hide existing material.
                # Probe old-surface occlusions first, then maximize novel reach.
                if policy.startswith("occlusion"):
                    return (-int(occludes and novel>0),-int(cells[0] not in hits),-depth*int(occludes),-novel,-len(cells),r)
                return (-novel,-int(cells[0] not in hits),-len(cells),r)
            r=min(remaining,key=rank)
            picked.append(r);remaining.remove(r);covered.update(rows[r][0]);hits.add(rows[r][0][0])
    req=dict(schema=SCHEMA,parent=j["sha256"],packet=packet_digest(p),budget=budget,policy=policy,
             blocks=[dict(channel=c,anchors=list(range(len(ANCHORS))),rays=[list(r) for r in picked]) for c in channels],
             attempts=len(channels)*(len(ANCHORS)+len(picked)),candidate_adds=len(j["add"]),
             reachable_added_cells=len(set(k for z in rows.values() for k in z[0])),authorized=False)
    return sealed(req)

def verify_plan(p,j,q):
    check(q,SCHEMA)
    if canonical(plan(p,j,q["budget"],q["policy"]))!=canonical(q):raise ValueError("changed request")
    return q

def registry(p,records):
    # This must come from a separately held trusted registry, NOT response
    # metadata. Synthetic harness models identity binding, not authentication.
    if set(records)!={"B","C"}:raise ValueError("registry channels")
    for z in records.values():
        if set(z)!={"lineage","verified","modality"} or type(z["verified"])!=bool or not isinstance(z["lineage"],str) or not z["lineage"] or z["modality"] not in ("range","mask"):raise ValueError("registry record")
    return records

def calibration(records):
    if not isinstance(records,list) or len(records)!=len(ANCHORS):raise ValueError("anchor inventory")
    feasible=set(OFFSETS);available=0
    for i,z in enumerate(records):
        if set(z)!={"anchor","lo","hi","available"} or type(z["anchor"])!=int or z["anchor"]!=i or type(z["available"])!=bool or type(z["lo"])!=int or type(z["hi"])!=int:raise ValueError("anchor schema")
        if not z["available"]:
            if (z["lo"],z["hi"])!=(0,0):raise ValueError("unavailable anchor")
            continue
        if not 0<=z["lo"]<=z["hi"]<=32:raise ValueError("anchor bounds")
        available+=1;feasible={d for d in feasible if z["lo"]<=ANCHORS[i]+d<=z["hi"]}
    # Require two distinct externally known anchors. A shared/dishonest
    # systematic fault can still fit them; this is not sensor authentication.
    if available<2:return [],"insufficient",available
    if not feasible:return [],"conflict",available
    return sorted(feasible),"exact" if len(feasible)==1 else "bounded",available

def decode(shape,r,record,offsets,modality):
    if set(record)!={"ray","state","lo","hi"} or record["ray"]!=r or type(record["lo"])!=int or type(record["hi"])!=int:raise ValueError("reply ray/schema")
    ids=ray(shape,r);state=record["state"];lo,hi=record["lo"],record["hi"]
    if state not in ("missing","empty","hit","foreground") or state!="hit" and (lo!=0 or hi!=0):raise ValueError("reply state")
    if modality=="range" and state=="foreground" or modality=="mask" and state=="hit":raise ValueError("reply modality")
    if state=="hit" and not -2<=lo<=hi<=len(ids)+1:raise ValueError("reply depth")
    if state in ("missing","foreground") or not offsets:return set(),set(),set(),False
    if state=="empty":return set(map(int,ids)),set(),set(),True
    # If any fitted offset makes the whole interval impossible, do not silently
    # discard that offset and overstate certainty.
    intervals=[(lo-d,hi-d) for d in offsets]
    if any(l<0 or h>=len(ids) for l,h in intervals):return set(),set(),set(),False
    near=min(l for l,h in intervals);possible=set()
    for l,h in intervals:possible.update(map(int,ids[l:h+1]))
    exact=possible.copy() if len(possible)==1 else set()
    return set(map(int,ids[:near])),exact,possible-exact,True

def review(p,j,q,response,trust):
    verify_plan(p,j,q);registry(p,trust);check(response,"ns9-response-v1")
    if set(response)!={"schema","request","blocks","sha256"} or response["request"]!=q["sha256"] or len(response["blocks"])!=len(q["blocks"]):raise ValueError("reply binding")
    add=set(j["add"]);ineligible={v.family for v in p.views};empty={};hits={};possible=set();contradictory=set();details=[];usable=0;known_anchors=0
    # A conflict in the initial masks may not have contributed any add cells,
    # but every request stays within the frozen scope.
    z=axes(p);background=[v["bg"] for v in z];foreground=[v["fg"] for v in z]
    for rq,rs in zip(q["blocks"],response["blocks"]):
        ch=rq["channel"];t=trust[ch];line=t["lineage"]
        if set(rs)!={"channel","anchors","geometry"} or rs["channel"]!=ch or len(rs["geometry"])!=len(rq["rays"]):raise ValueError("reply inventory")
        offsets,status,n=calibration(rs["anchors"]);known_anchors+=n
        eligible=t["verified"] and line not in ineligible and t["modality"]=="range"
        why="eligible" if eligible else ("unverified" if not t["verified"] else "same_lineage" if line in ineligible else "mask_only")
        if not eligible:offsets=[]
        eh=empty.setdefault(line,set());hh=hits.setdefault(line,set());local_valid=0
        for r,rec in zip(rq["rays"],rs["geometry"]):
            e,h,maybe,ok=decode(p.grid.shape,r,rec,offsets,t["modality"])
            a,n,u,v=r
            # Contradiction against previously unambiguous foreground/background
            # is recorded and quarantines actual candidate cells on that ray.
            if ok and ((rec["state"]=="empty" and foreground[a][u,v]) or (rec["state"]=="hit" and background[a][u,v])):
                contradictory.update(add.intersection(map(int,ray(p.grid.shape,r))))
                continue
            if ok:local_valid+=1;eh.update(e&add);hh.update(h&add);possible.update(maybe&add)
        usable+=local_valid
        details.append(dict(channel=ch,lineage=line,eligibility=why,calibration=status,offsets=offsets,anchors_available=n,valid_range=local_valid))
    all_empty=set().union(*empty.values()) if empty else set();all_hit=set().union(*hits.values()) if hits else set()
    conflicts=(all_empty&all_hit)|contradictory
    # A geometrically incompatible possible hit is also quarantine-worthy; an
    # ambiguous range normally gives no exact support, not an empty witness.
    conflicts|=possible&all_empty
    need=2 if q["policy"].endswith("_two") else 1
    supported={k for k in all_hit if sum(k in s for s in hits.values())>=need}-all_empty-possible-contradictory
    veto=all_empty-all_hit-possible-contradictory
    unknown=add-supported-veto-conflicts
    # These four sets partition adds. No material is staged or committed; even
    # a conditionally supported occupied sample need not justify a whole solid.
    if sum(map(len,(supported,veto,conflicts,unknown)))!=len(add):raise AssertionError("partition")
    return sealed(dict(schema="ns9-review-v1",request=q["sha256"],parent=j["sha256"],response=response["sha256"],registry=digest(trust),
        supported=sorted(supported),veto=sorted(veto),conflict=sorted(conflicts),unresolved=sorted(unknown),required_lineages=need,
        details=details,attempts=q["attempts"],available_anchors=known_anchors,usable_range=usable,authorized=False,
        next_action="independent_range_or_abstain; no edit authority"))
