"""Separate NS.9 planning, simulated acquisition, review freezing and scoring.
Only acquire and score open hidden truth. The registry is provisioned outside
responses; it models identity verification, not a real authenticated service.
"""
import argparse,json
from pathlib import Path
import numpy as np
from negative_space_ns8 import digest,canonical,packet_digest,model_digest,verify
from negative_space_ns8_cli import read_packet,write_json
from negative_space_ns9 import plan,review,sealed,check,ray,ANCHORS,POLICIES,BUDGETS
FAULTS=("shifted","interval","unavailable","inconsistent_anchors","same_acquisition","unverified","same_external","mask_only","B_wrong","both_wrong","dishonest_anchors")
def read(p):return json.loads(p.read_text())
def frozen_inputs(public,pred,expected):
    m=read(public/"manifest.json");f=read(pred/"freeze.json")
    d=dict(f);sha=d.pop("sha256")
    if sha!=expected or sha!=digest(d) or f["public_manifest"]!=digest(m):raise ValueError("prior freeze changed")
    idx={z["id"]:z["packet"] for z in m["items"]}
    if len(idx)!=len(m["items"]) or len(f["items"])!=len(idx) or set(idx)!={z["id"] for z in f["items"]}:raise ValueError("inventory")
    for z in f["items"]:
        ident=z["id"];p=read_packet(public/f"{ident}.npz");a=read(pred/f"{ident}.json")
        if digest(a)!=z["sha256"] or a["id"]!=ident or a["packet"]!=idx[ident] or packet_digest(p)!=idx[ident]:raise ValueError("prior inputs changed")
        j=a["journals"]["selected"];verify(p,j);yield ident,p,j

def planning(public,pred,expected,out):
    out.mkdir(parents=True,exist_ok=False);items=[]
    for ident,p,j in frozen_inputs(public,pred,expected):
        plans={f"{policy}-{budget}":plan(p,j,budget,policy) for budget in BUDGETS for policy in POLICIES}
        z=dict(id=ident,parent=j["sha256"],plans=plans);write_json(out/f"{ident}.json",z);items.append(dict(id=ident,sha256=digest(z)))
    f=sealed(dict(schema="ns9-plan-freeze-v1",prior=expected,items=items));write_json(out/"freeze.json",f);print("planned",len(items),f["sha256"])

def source_registry(scenario):
    reg={c:dict(lineage=c,verified=True,modality="range") for c in ("B","C")}
    if scenario=="same_acquisition":reg["B"]["lineage"]="A";reg["C"]["lineage"]="A"
    if scenario=="same_external":reg["C"]["lineage"]="B"
    if scenario=="unverified":reg["B"]["verified"]=False;reg["C"]["verified"]=False
    if scenario=="mask_only":reg["B"]["modality"]="mask";reg["C"]["modality"]="mask"
    return reg

def acquisition(p,j,q,truth,scenario):
    reg=source_registry(scenario);g,_=verify(p,j);blocks=[]
    for b in q["blocks"]:
        c=b["channel"];mask=reg[c]["modality"]=="mask";wrong=scenario=="both_wrong" or (scenario=="B_wrong" and c=="B")
        shape=(g if wrong else truth);shift=(1 if c=="B" else -1) if scenario in ("shifted","dishonest_anchors") else 0
        anchors=[]
        for i,a in enumerate(ANCHORS):
            available=not mask and scenario!="unavailable"
            d=a+(0 if scenario=="dishonest_anchors" else shift)
            if scenario=="inconsistent_anchors" and i==2:d+=2
            lo=d-1 if scenario=="interval" else d;hi=d+1 if scenario=="interval" else d
            anchors.append(dict(anchor=i,available=available,lo=lo if available else 0,hi=hi if available else 0))
        geo=[]
        for i,r in enumerate(b["rays"]):
            ids=ray(p.grid.shape,r);hits=np.flatnonzero(shape.ravel()[ids])
            if scenario=="unavailable" or scenario=="interval" and i%7==0:state="missing";lo=hi=0
            elif not len(hits):state="empty";lo=hi=0
            elif mask:state="foreground";lo=hi=0
            else:
                state="hit";lo=hi=int(hits[0])+shift
                if scenario=="interval":lo=max(-2,lo-1);hi=min(len(ids)+1,hi+1)
            geo.append(dict(ray=r,state=state,lo=lo,hi=hi))
        blocks.append(dict(channel=c,anchors=anchors,geometry=geo))
    return sealed(dict(schema="ns9-response-v1",request=q["sha256"],blocks=blocks)),reg

def read_freeze(root,schema,expected):
    f=check(read(root/"freeze.json"),schema)
    if f["sha256"]!=expected:raise ValueError("freeze mismatch")
    return f

def acquire(batch,pred,prior,plans,planhash,out,faults):
    f=read_freeze(plans,"ns9-plan-freeze-v1",planhash)
    if f["prior"]!=prior:raise ValueError("plan prior mismatch")
    lookup={z["id"]:z["sha256"] for z in f["items"]}
    key=read(batch/"private/key.json");keys={z["id"]:z for z in key["items"]};out.mkdir(parents=True,exist_ok=False);items=[]
    for ident,p,j in frozen_inputs(batch/"public",pred,prior):
        z=read(plans/f"{ident}.json")
        if digest(z)!=lookup[ident] or z["parent"]!=j["sha256"]:raise ValueError("plan changed")
        with np.load(batch/"private"/f"{ident}.npz",allow_pickle=False) as a:truth=a["truth"];color=a["color"]
        if model_digest(truth,color)!=keys[ident]["truth"]:raise ValueError("truth changed")
        scenarios=["honest"]+list(FAULTS) if faults and keys[ident]["group"] in ("handle","misleading_material") else ["honest"]
        # Stress tests use the same frozen 96-attempt plans; healthy comparison
        # includes every arm and both budgets for every case.
        replies={}
        for scenario in scenarios:
            arms={k:q for k,q in z["plans"].items() if scenario=="honest" or k.endswith("-96") and not k.startswith("spread")}
            replies[scenario]={}
            for k,q in arms.items():
                rs,reg=acquisition(p,j,q,truth,scenario)
                replies[scenario][k]=dict(response=rs,registry=reg)
        row=dict(id=ident,replies=replies);write_json(out/f"{ident}.json",row);items.append(dict(id=ident,sha256=digest(row)))
    f=sealed(dict(schema="ns9-response-freeze-v1",plan=planhash,items=items));write_json(out/"freeze.json",f);print("acquired",len(items),f["sha256"])

def reviews(public,pred,prior,plans,planhash,responses,responsehash,out):
    pf=read_freeze(plans,"ns9-plan-freeze-v1",planhash);rf=read_freeze(responses,"ns9-response-freeze-v1",responsehash)
    if pf["prior"]!=prior or rf["plan"]!=planhash:raise ValueError("freeze binding")
    pi={z["id"]:z["sha256"] for z in pf["items"]};ri={z["id"]:z["sha256"] for z in rf["items"]}
    out.mkdir(parents=True,exist_ok=False);items=[]
    for ident,p,j in frozen_inputs(public,pred,prior):
        z=read(plans/f"{ident}.json");rs=read(responses/f"{ident}.json")
        if digest(z)!=pi[ident] or digest(rs)!=ri[ident]:raise ValueError("changed plan/reply")
        r={s:{k:review(p,j,z["plans"][k],v["response"],v["registry"]) for k,v in arms.items()} for s,arms in rs["replies"].items()}
        row=dict(id=ident,reviews=r);write_json(out/f"{ident}.json",row);items.append(dict(id=ident,sha256=digest(row)))
    f=sealed(dict(schema="ns9-review-freeze-v1",plan=planhash,response=responsehash,items=items));write_json(out/"freeze.json",f);print("reviewed",len(items),f["sha256"])

def score(batch,pred,prior,plans,planhash,responses,responsehash,reviewdir,reviewhash,out):
    f=read_freeze(reviewdir,"ns9-review-freeze-v1",reviewhash);pf=read_freeze(plans,"ns9-plan-freeze-v1",planhash);rf=read_freeze(responses,"ns9-response-freeze-v1",responsehash)
    if f["plan"]!=planhash or f["response"]!=responsehash or pf["prior"]!=prior or rf["plan"]!=planhash:raise ValueError("freeze binding")
    idx={z["id"]:z["sha256"] for z in f["items"]};pi={z["id"]:z["sha256"] for z in pf["items"]};ri={z["id"]:z["sha256"] for z in rf["items"]};frozen=[]
    # Recompute visible reviews before unsealing truth; score cannot bless a
    # changed journal even if it was rehashed.
    for ident,p,j in frozen_inputs(batch/"public",pred,prior):
        r=read(reviewdir/f"{ident}.json");q=read(plans/f"{ident}.json");v=read(responses/f"{ident}.json")
        if digest(r)!=idx[ident] or digest(q)!=pi[ident] or digest(v)!=ri[ident]:raise ValueError("changed frozen input")
        expected={s:{k:review(p,j,q["plans"][k],a["response"],a["registry"]) for k,a in arms.items()} for s,arms in v["replies"].items()}
        if canonical(expected)!=canonical(r["reviews"]):raise ValueError("changed review")
        frozen.append((ident,j,q,r))
    keys={z["id"]:z for z in read(batch/"private/key.json")["items"]};rows=[]
    for ident,j,q,r in frozen:
        with np.load(batch/"private"/f"{ident}.npz",allow_pickle=False) as a:truth=a["truth"];color=a["color"]
        if model_digest(truth,color)!=keys[ident]["truth"]:raise ValueError("changed truth")
        t=truth.ravel();add=np.array(j["add"],dtype=int)
        for s,arms in r["reviews"].items():
            for arm,z in arms.items():
                row=dict(id=ident,group=keys[ident]["group"],scenario=s,arm=arm,candidate_right=int(t[add].sum()),candidate_wrong=int((~t[add]).sum()),reachable=q["plans"][arm]["reachable_added_cells"],
                    attempts=z["attempts"],usable_range=z["usable_range"],authorized=int(z["authorized"]))
                for k in ("supported","veto","conflict","unresolved"):
                    ids=np.array(z[k],dtype=int);row[k+"_right"]=int(t[ids].sum());row[k+"_wrong"]=int((~t[ids]).sum())
                rows.append(row)
    def aggregate(rows):
        return dict(cases=len(rows),**{k:sum(r[k] for r in rows) for k in rows[0] if k not in ("id","group","scenario","arm")}) if rows else {}
    summaries={}
    for s in sorted({r["scenario"] for r in rows}):
        summaries[s]={}
        for a in sorted({r["arm"] for r in rows if r["scenario"]==s}):
            z=[r for r in rows if r["scenario"]==s and r["arm"]==a]
            summaries[s][a]=dict(all=aggregate(z),groups={g:aggregate([r for r in z if r["group"]==g]) for g in sorted({r["group"] for r in z})})
    result=dict(schema="ns9-score-v1",freeze=reviewhash,rows=rows,summary=summaries);write_json(out,result);print("scored",len(rows))
    for s,v in summaries.items():
        for arm,z in v.items():print(s,arm,{k:z["all"][k] for k in ("attempts","supported_right","supported_wrong","veto_right","veto_wrong","conflict_wrong","unresolved_wrong")})
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("command",choices=["plan","acquire","review","score"]);a.add_argument("--batch",type=Path,required=True);a.add_argument("--pred",type=Path,required=True);a.add_argument("--prior",required=True);a.add_argument("--plans",type=Path,required=True);a.add_argument("--planhash");a.add_argument("--responses",type=Path);a.add_argument("--responsehash");a.add_argument("--reviews",type=Path);a.add_argument("--reviewhash");a.add_argument("--out",type=Path);a.add_argument("--faults",action="store_true");x=a.parse_args()
    if x.command=="plan":planning(x.batch/"public",x.pred,x.prior,x.plans)
    elif x.command=="acquire":acquire(x.batch,x.pred,x.prior,x.plans,x.planhash,x.responses,x.faults)
    elif x.command=="review":reviews(x.batch/"public",x.pred,x.prior,x.plans,x.planhash,x.responses,x.responsehash,x.reviews)
    else:score(x.batch,x.pred,x.prior,x.plans,x.planhash,x.responses,x.responsehash,x.reviews,x.reviewhash,x.out)
