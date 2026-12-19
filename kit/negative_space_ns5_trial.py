"""NS.5 two-wave sparse request/reply exchange, freeze, independent sparse
review request/reply, private score. No private path in planner/freeze.
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
import negative_space as ns1
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns5 as a

FIXTURE=dict(schema="ns5-fixtures-v1",cases=33,body_sizes=[10,12,14],faces=a.FACES,
    groups="six-face pocket/through, paint, shallow tilted, sealed pair, ambient pair unavailable, blocked, interval, missing, review unavailable, four corrupt",
    geometry="known cube registration and size; unknown opening face; tilted cavity centerline, elliptical rim; truth sampled on voxel centers",
    review="separate independently accurate sparse ranges except unavailable control; acquisition corruptions and shift stress",
    budget="two Q-ray acquisition requests (two views), two Q/2-ray disjoint review directions; 3Q total attempts")
def protocol():return dict(core=a.PROTOCOL,fixture=FIXTURE,bank={str(size):a.hypotheses(size) for size in (10,12,14)})
def code_hashes():return {Path(x.__file__).name:m.digest(Path(x.__file__)) for x in (ns1,m,t,b,a)}|{Path(__file__).name:m.digest(Path(__file__))}

def case_rows(seed):
    rng=np.random.default_rng(seed);rows=[]
    def make(kind,face,size,group,depth=None,slope=0.,stretch=None,**extra):
        radius=float(size*rng.uniform(.255,.345))
        if stretch is None:stretch=float(rng.choice([.78,1.]))
        if depth is None:depth={"flat":0,"hidden":0,"paint":0,"pocket":int(size*rng.uniform(.42,.80)),"through":size,"groove":2}[kind]
        h=(kind,face,radius,depth,slope,stretch)
        out=dict(size=size,h=h,group=group,rig=str(rng.choice(["light_a","light_b"])),
                 views=(str(rng.choice(["ns5_initial_a","ns5_initial_b"])),),
                 legal=list(a.ACQUIRE),review_legal=list(a.REVIEW),missing=None,range_interval=0,
                 corrupt=None,review_missing=False,initial_unavailable=False,
                 albedo=np.array([rng.uniform(.55,.82,3),rng.uniform(.22,.47,3)],np.float32),
                 bg=rng.integers(170,235,3,dtype=np.uint8),noise=int(rng.integers(0,2)))
        out.update(extra);return out
    for i,f in enumerate(a.FACES):
        for j,kind in enumerate(("pocket","through")):
            size=(10,12,14)[(i+j)%3]
            rows.append(make(kind,f,size,"oriented",slope=float(rng.choice([-.20,0.,.20]))))
    for f in ("xp","yn","zp"):rows.append(make("paint",f,12,"paint"))
    for i,f in enumerate(("xn","yp","zn")):rows.append(make("groove",f,(10,12,14)[i],"shallow",slope=.22))
    same_a=np.array([[.68,.51,.38],[.27,.22,.18]],np.float32);bg=np.array([211,219,222],np.uint8)
    for k in ("flat","hidden"):
        rows.append(make(k,"yp",12,"sealed_pair",rig="ambient",views=("ns5_initial_a",),albedo=same_a,bg=bg,noise=0,h=(k,"yp",3.5,0,0.,1.)))
    for k in ("paint","pocket"):
        rows.append(make(k,"yp",12,"unobservable_pair",rig="ambient",views=("ns5_initial_top",),missing="all",albedo=same_a,bg=bg,noise=0,
                         h=(k,"yp",3.5,0 if k=="paint" else 7,0.,1.)))
    for f in ("xp","yn","zp"):
        legal=[v for v in a.ACQUIRE if not v.startswith("ns5_"+f+"_")]
        rows.append(make("pocket",f,12,"blocked",depth=7,legal=legal))
    for f in ("xn","yp"):rows.append(make("pocket",f,14,"interval",depth=8,slope=.20,range_interval=1))
    rows.append(make("pocket","zn",12,"missing",depth=7,missing="first_request"))
    rows.append(make("through","yp",12,"review_unavailable",review_missing=True))
    for mode,f in (("single","xp"),("coherent","yp"),("shifted","zn"),("coherent_shifted","xn")):
        rows.append(make("paint",f,12,"corrupt",corrupt=mode))
    assert len(rows)==33,len(rows)
    rng.shuffle(rows);return rows,rng

def truth(c,q):return a.geometry(c["size"],tuple(q["h"]))

def fake(c,q):
    h=q["h"];return a.geometry(c["size"],("through",h[1],h[2],c["size"],0.,h[5]))

def generate(out,seed,limit=None):
    if out.exists():raise ValueError("output exists")
    pub=out/"public";priv=out/"private";pub.mkdir(parents=True);priv.mkdir()
    rows,rng=case_rows(seed);meta=[];key=[];arrays={}
    for c in rows[:limit]:
        i=f"s{int(rng.integers(0,2**56)):014x}"
        mm=dict(id=i,size=c["size"],views=c["views"],rig=c["rig"],legal=c["legal"],review_legal=c["review_legal"])
        q=dict(id=i,h=c["h"],group=c["group"],missing=c["missing"],range_interval=c["range_interval"],corrupt=c["corrupt"],review_missing=c["review_missing"],initial_unavailable=c["initial_unavailable"])
        occ,inner=truth(mm,q)
        if q["corrupt"] in ("coherent","coherent_shifted"):occ,inner=fake(mm,q)
        f=m.render_geometry(occ,inner,c["rig"],c["views"]);rgb=m.rgb_image(f,c["albedo"],c["bg"])
        if c["noise"]:rgb=np.clip(rgb.astype(np.int16)+rng.integers(-c["noise"],c["noise"]+1,rgb.shape),0,255).astype(np.uint8)
        arrays[i+"_rgb"]=rgb;arrays[i+"_mask"]=f.mask;arrays[i+"_available"]=np.full_like(f.mask,not c["initial_unavailable"])
        meta.append(mm);key.append(q)
    np.savez_compressed(pub/"observations.npz",**arrays)
    t.write_json(pub/"packet.json",dict(schema="ns5-public-v1",protocol=b.obj_digest(protocol()),observations=m.digest(pub/"observations.npz"),cases=meta))
    t.write_json(priv/"truth.json",dict(schema="ns5-private-v1",packet=m.digest(pub/"packet.json"),seed=seed,cases=key))
    print("Generated",len(meta),"cases",flush=True)

def load_public(pub):
    p=t.read_json(pub/"packet.json")
    if p["schema"]!="ns5-public-v1" or p["protocol"]!=b.obj_digest(protocol()) or p["observations"]!=m.digest(pub/"observations.npz"):raise ValueError("public source changed")
    ids=t._ids(p["cases"]);arr=np.load(pub/"observations.npz",allow_pickle=False)
    if set(arr.files)!={i+s for i in ids for s in ("_rgb","_mask","_available")}:raise ValueError("public inventory")
    for c in p["cases"]:
        if set(c)!={"id","size","views","rig","legal","review_legal"} or not set(c["views"])<=set(a.INITIAL):raise ValueError("public metadata")
        a.prior(c["size"])
        if len(c["legal"])<2 or len(set(c["legal"]))!=len(c["legal"]) or not set(c["legal"])<=set(a.ACQUIRE) or len(c["review_legal"])<2 or not set(c["review_legal"])<=set(a.REVIEW):raise ValueError("view inventory")
    return p,arr

def obs(arr,c):
    i=c["id"];return m.Observation(arr[i+"_rgb"],arr[i+"_mask"],arr[i+"_available"],tuple(c["views"]),c["rig"],False)

def load_private(pub,priv,p):
    k=t.read_json(priv/"truth.json")
    if k["schema"]!="ns5-private-v1" or k["packet"]!=m.digest(pub/"packet.json") or set(t._ids(k["cases"]))!=set(t._ids(p["cases"])):raise ValueError("private provenance")
    return {r["id"]:r for r in k["cases"]}

def K(i,arm,q):return (i,arm,q)
def request_record(pub,p,arr,history,wave):
    req=[]
    for c in p["cases"]:
        o=obs(arr,c)
        for q in a.QUOTAS:
            for arm in a.ARMS:
                old=history.get(K(c["id"],arm,q),[])
                z=a.plan(c["size"],o,c["legal"],q,arm,wave,old)
                req.append(dict(id=c["id"],arm=arm,quota=q,prior=b.obj_digest(old),**z))
    return dict(schema="ns5-request-v1",wave=wave,packet=m.digest(pub/"packet.json"),code=code_hashes(),requests=req)

def validate_req(pub,p,req,receipt,review=False):
    if m.digest(req)!=receipt:raise ValueError("changed request receipt")
    z=t.read_json(req)
    schema="ns5-review-request-v1" if review else "ns5-request-v1"
    if z["schema"]!=schema or z["packet"]!=m.digest(pub/"packet.json") or z["code"]!=code_hashes():raise ValueError("request provenance")
    if not review and z["wave"] not in (1,2):raise ValueError("wave")
    meta={c["id"]:c for c in p["cases"]}
    expected={K(c["id"],arm,q) for c in p["cases"] for arm in a.ARMS for q in a.QUOTAS}
    if len(z["requests"])!=len(expected) or {K(r["id"],r["arm"],r["quota"]) for r in z["requests"]}!=expected:raise ValueError("request inventory")
    for r in z["requests"]:
        c=meta[r["id"]];plans=r["plans"] if review else [r];budget=r["quota"]//2 if review else r["quota"]
        if len(plans)!=(2 if review else 1):raise ValueError("view count")
        if len({a.axis(s["view"]) for s in plans})!=len(plans):raise ValueError("repeat direction")
        for plan in plans:
            v=plan["view"];pixels=plan["pixels"]
            if v not in (c["review_legal"] if review else c["legal"]) or len(pixels)!=budget or len(set(pixels))!=budget or any(type(x)!=int or x not in a.legal_pixels(c["size"],v) for x in pixels):raise ValueError("illegal ray request")
    return z

def oracle_read(c,q,view,pixel,wave,review,cache=None):
    mode=q["corrupt"];fake_it=not review and (mode in ("coherent","coherent_shifted") or mode=="single" and wave==1 or mode=="shifted" and wave==1)
    if (review and q["review_missing"]) or (not review and (q["missing"]=="all" or q["missing"]=="first_request" and wave==1)):
        return dict(view=view,pixel=pixel,lo=-2,hi=-2,available=False)
    # Calibration error: return code from neighboring raster ray as if it
    # belonged to the requested ray. Invalid intervals become unavailable.
    actual_pixel=pixel
    if not review and (mode=="coherent_shifted" or mode=="shifted" and wave==1):
        actual_pixel=pixel+1 if pixel%m.W<m.W-1 else pixel-1
    ck=(c["id"],view,fake_it)
    if cache is None:cache={}
    if ck not in cache:
        occ,_=fake(c,q) if fake_it else truth(c,q)
        cache[ck]=a.code_grid(occ,view)
    code=int(cache[ck][actual_pixel])
    n=int((m.camera(view).idx[pixel]!=m.N).sum())
    if code<0:return dict(view=view,pixel=pixel,lo=-1,hi=-1,available=True)
    if code>=n:return dict(view=view,pixel=pixel,lo=-2,hi=-2,available=False)
    margin=0 if review else q["range_interval"]
    return dict(view=view,pixel=pixel,lo=max(0,code-margin),hi=min(n-1,code+margin),available=True)

def respond(pub,priv,req,receipt,out,review=False):
    if out.exists():raise ValueError("reply exists")
    p,_=load_public(pub);z=validate_req(pub,p,req,receipt,review);key=load_private(pub,priv,p)
    meta={c["id"]:c for c in p["cases"]};rows=[];cache={}
    # Cache projected full grid codes internally to avoid repeated oracle
    # computation, but serialize only requested rays. No arrays served.
    for r in z["requests"]:
        i=r["id"];c=meta[i];q=key[i];plans=r["plans"] if review else [r];rr=[]
        for plan in plans:
            v=plan["view"]
            for px in plan["pixels"]:
                rr.append(oracle_read(c,q,v,px,0 if review else z["wave"],review,cache))
        rows.append(dict(id=i,arm=r["arm"],quota=r["quota"],readings=rr))
    t.write_json(out,dict(schema="ns5-review-reply-v1" if review else "ns5-reply-v1",request=receipt,packet=z["packet"],rows=rows))
    print("Served",sum(len(r["readings"]) for r in rows),"requested rays",flush=True)

def validate_reply(p,z,receipt,rep,review=False):
    q=t.read_json(rep)
    if q["schema"]!=("ns5-review-reply-v1" if review else "ns5-reply-v1") or q["request"]!=receipt or q["packet"]!=z["packet"]:raise ValueError("reply provenance")
    meta={c["id"]:c for c in p["cases"]};rr={K(x["id"],x["arm"],x["quota"]):x["readings"] for x in q["rows"]}
    if len(rr)!=len(q["rows"]) or len(rr)!=len(z["requests"]):raise ValueError("reply inventory")
    for r in z["requests"]:
        k=K(r["id"],r["arm"],r["quota"]);plans=r["plans"] if review else [r]
        wanted=[(p["view"],i) for p in plans for i in p["pixels"]]
        got=[a.validate_read(meta[r["id"]]["size"],x)[:2] for x in rr[k]]
        if got!=wanted:raise ValueError("reply not requested rays in order")
    return rr

def histories(pub,p,arr,requests,replies,receipts):
    if not len(requests)==len(replies)==len(receipts)<=2:raise ValueError("exchange counts")
    h=defaultdict(list);chain=[]
    for wave,(req,rep,receipt) in enumerate(zip(requests,replies,receipts),1):
        z=validate_req(pub,p,req,receipt)
        if z!=request_record(pub,p,arr,h,wave):raise ValueError("request does not replay from earlier evidence")
        rr=validate_reply(p,z,receipt,rep)
        for k,v in rr.items():h[k].extend(v)
        chain.append(dict(request=receipt,reply=m.digest(rep)))
    return h,chain

def plan(pub,requests,replies,receipts,out):
    if out.exists() or len(requests)>=2:raise ValueError("plan output or budget")
    p,arr=load_public(pub);h,_=histories(pub,p,arr,requests,replies,receipts)
    t.write_json(out,request_record(pub,p,arr,h,len(requests)+1));print("REQUEST_SHA256",m.digest(out),flush=True)

def predictions(p,arr,h):
    pred={}
    for c in p["cases"]:
        i=c["id"];o=obs(arr,c);pred[i]={}
        for q in a.QUOTAS:
            for arm in a.ARMS:
                _,tx=a.propose(c["size"],o,h[K(i,arm,q)],q,arm);pred[i][arm+"-"+str(q)]=tx
    return pred

def freeze(pub,requests,replies,receipts,out):
    if out.exists() or len(requests)!=2:raise ValueError("freeze budget")
    p,arr=load_public(pub);h,chain=histories(pub,p,arr,requests,replies,receipts);pred=predictions(p,arr,h)
    out.mkdir();t.write_json(out/"predictions.json",dict(schema="ns5-predictions-v1",cases=pred))
    t.write_json(out/"freeze.json",dict(schema="ns5-freeze-v1",packet=m.digest(pub/"packet.json"),code=code_hashes(),chain=chain,predictions=m.digest(out/"predictions.json")))
    print("FREEZE_SHA256",m.digest(out/"freeze.json"),flush=True)

def frozen_basic(pub,pred,receipt):
    if m.digest(pred/"freeze.json")!=receipt:raise ValueError("freeze receipt changed")
    f=t.read_json(pred/"freeze.json")
    if f["schema"]!="ns5-freeze-v1" or f["packet"]!=m.digest(pub/"packet.json") or f["code"]!=code_hashes() or f["predictions"]!=m.digest(pred/"predictions.json"):raise ValueError("freeze source changed")
    z=t.read_json(pred/"predictions.json")
    if z["schema"]!="ns5-predictions-v1":raise ValueError("predictions schema")
    return f,z["cases"]

def review_record(pub,p,stored,receipt):
    rows=[]
    for c in p["cases"]:
        i=c["id"]
        for q in a.QUOTAS:
            for arm in a.ARMS:
                tx=stored[i][arm+"-"+str(q)]
                rows.append(dict(id=i,arm=arm,quota=q,transaction=tx["sha256"],plans=a.review_plan(c["size"],tx,q,c["review_legal"])))
    return dict(schema="ns5-review-request-v1",packet=m.digest(pub/"packet.json"),code=code_hashes(),freeze=receipt,requests=rows)

def reviewplan(pub,pred,receipt,out):
    if out.exists():raise ValueError("review request exists")
    p,_=load_public(pub);_,stored=frozen_basic(pub,pred,receipt)
    t.write_json(out,review_record(pub,p,stored,receipt));print("REVIEW_SHA256",m.digest(out),flush=True)

def score(pub,priv,requests,replies,receipts,pred,receipt,review_req,review_rep,review_receipt,out):
    if out.exists():raise ValueError("score exists")
    p,arr=load_public(pub);f,stored=frozen_basic(pub,pred,receipt);h,chain=histories(pub,p,arr,requests,replies,receipts)
    if f["chain"]!=chain or stored!=predictions(p,arr,h):raise ValueError("frozen replay differs")
    review=validate_req(pub,p,review_req,review_receipt,True)
    if review!=review_record(pub,p,stored,receipt):raise ValueError("review not from frozen edit")
    rr=validate_reply(p,review,review_receipt,review_rep,True)
    # Open private answer only after all replay/hash checks.
    key=load_private(pub,priv,p);rows=[]
    for c in p["cases"]:
        i=c["id"];o=obs(arr,c);base=a.prior(c["size"]);qkey=key[i];true,_=truth(c,qkey)
        row=dict(id=i,group=qkey["group"],kind=qkey["h"][0],face=qkey["h"][1],size=c["size"],corrupt=qkey["corrupt"],missing=qkey["missing"],
                 signature=m.signature(o),arms={},no_edit=a.metrics(c["size"],base,true))
        for q in a.QUOTAS:
            for arm in a.ARMS:
                k=K(i,arm,q);name=arm+"-"+str(q);reads=h[k];tx=stored[i][name]
                after,actual=a.propose(c["size"],o,reads,q,arm)
                if actual!=tx or not np.array_equal(a.rollback(after,tx),base):raise ValueError("transaction replay/rollback fails")
                verdict=a.review_veto(c["size"],tx,rr[k],q)
                final=after if verdict in ("no-edit","accepted") else a.rollback(after,tx)
                row["arms"][name]=dict(train=a.metrics(c["size"],after,true),final=a.metrics(c["size"],final,true),review=verdict,
                    first_view=reads[0]["view"],second_view=reads[q]["view"],review_views=[rr[k][0]["view"],rr[k][q//2]["view"]],
                    acquired_available=sum(r["available"] for r in reads),review_available=sum(r["available"] for r in rr[k]),
                    acquisitions=len(reads),review_rays=len(rr[k]),rollback=True,conflicts=tx["conflicts"],strokes=len(tx["strokes"]),
                    response_signature=b.obj_digest(reads),review_signature=b.obj_digest(rr[k]),
                    transaction_signature=b.obj_digest({x:v for x,v in tx.items() if x not in ("source","sha256")}))
        rows.append(row)
    out.mkdir();t.write_json(out/"private-rows.json",rows);print("Scored",len(rows),"cases; all transactions replay and rollback exact.",flush=True)

def aggregate(dirs,out):
    rows=[r for d in dirs for r in t.read_json(d/"private-rows.json")]
    subsets={"clean":[r for r in rows if r["group"]!="corrupt"],"corrupt":[r for r in rows if r["group"]=="corrupt"],
             "visible_pocket":[r for r in rows if r["kind"] in ("pocket","groove") and r["group"] not in ("unobservable_pair","blocked")],
             "oriented":[r for r in rows if r["group"]=="oriented"],"blocked":[r for r in rows if r["group"]=="blocked"],
             "interval":[r for r in rows if r["group"]=="interval"],"missing":[r for r in rows if r["group"]=="missing"],
             "review_unavailable":[r for r in rows if r["group"]=="review_unavailable"],"sealed_pair":[r for r in rows if r["group"]=="sealed_pair"],
             "unobservable_pair":[r for r in rows if r["group"]=="unobservable_pair"]}
    def stats(data,name,phase):
        q=[r["no_edit"] if name=="no-edit" else r["arms"][name][phase] for r in data]
        return dict(cases=len(q),target=sum(x["target"] for x in q),correct=sum(x["correct"] for x in q),false=sum(x["false"] for x in q),missed=sum(x["missed"] for x in q),
                    exact=sum(x["exact"] for x in q),affected=sum(x["correct"]+x["false"]>0 for x in q),
                    false_cases=sum(x["false"]>0 for x in q),false_paths=sum(x["path"] and not x["true_path"] for x in q),true_paths=sum(x["path"] and x["true_path"] for x in q),
                    mean_iou=float(np.mean([x["iou"] for x in q])) if q else None)
    result=dict(schema="ns5-results-v1",protocol=protocol(),cases=len(rows),arms={},identical_controls=[],adaptation={})
    for q in a.QUOTAS:
        adaptive="adaptive-"+str(q);static="static-"+str(q)
        changed=[r for r in rows if r["arms"][adaptive]["second_view"]!=r["arms"][static]["second_view"]]
        result["adaptation"][str(q)]=dict(changed_second_view=len(changed),changed_cases_clean=sum(r["group"]!="corrupt" for r in changed),
                                         adaptive_better=sum(r["arms"][adaptive]["final"]["correct"]>r["arms"][static]["final"]["correct"] for r in rows if r["group"]!="corrupt"),
                                         static_better=sum(r["arms"][adaptive]["final"]["correct"]<r["arms"][static]["final"]["correct"] for r in rows if r["group"]!="corrupt"))
        for arm in a.ARMS:
            name=arm+"-"+str(q);zz=[r["arms"][name] for r in rows]
            result["arms"][name]=dict(train={k:stats(v,name,"train") for k,v in subsets.items()},final={k:stats(v,name,"final") for k,v in subsets.items()},
               acquisition_rays=sum(x["acquisitions"] for x in zz),review_rays=sum(x["review_rays"] for x in zz),
               available_acquisition=sum(x["acquired_available"] for x in zz),available_review=sum(x["review_available"] for x in zz),
               reviews=dict(Counter(x["review"] for x in zz)),rollbacks=sum(x["rollback"] for x in zz),conflicts=sum(x["conflicts"] for x in zz),
               first_views=dict(Counter(x["first_view"] for x in zz)),second_views=dict(Counter(x["second_view"] for x in zz)))
    result["no_edit"]={k:stats(v,"no-edit","final") for k,v in subsets.items()}
    for d in dirs:
        groups=defaultdict(list)
        for row in t.read_json(d/"private-rows.json"):
            if row["group"] in ("sealed_pair","unobservable_pair"):groups[row["signature"]].append(row)
        for g in groups.values():
            if len(g)<2:continue
            same=all(all(x["arms"][arm][field]==g[0]["arms"][arm][field] for field in ("first_view","second_view","response_signature","review_signature","transaction_signature")) for x in g for arm in g[0]["arms"])
            result["identical_controls"].append(dict(group=g[0]["group"],size=len(g),identical=same,all_no_edits=all(x["arms"][arm]["final"]["correct"]+x["arms"][arm]["final"]["false"]==0 for x in g for arm in x["arms"])))
    t.write_json(out,result)
    for arm,z in result["arms"].items():print(arm,z["final"]["clean"],"pocket",z["final"]["visible_pocket"],"corrupt train/final",z["train"]["corrupt"]["false"],z["final"]["corrupt"]["false"],"review",z["reviews"],flush=True)

def main():
    ap=argparse.ArgumentParser();s=ap.add_subparsers(dest="cmd",required=True)
    g=s.add_parser("generate");g.add_argument("--out",type=Path,required=True);g.add_argument("--seed",type=int,required=True);g.add_argument("--limit",type=int)
    for cmd in ("plan","freeze","score"):
        p=s.add_parser(cmd);p.add_argument("--public",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
        p.add_argument("--request",type=Path,action="append",default=[]);p.add_argument("--reply",type=Path,action="append",default=[]);p.add_argument("--request-receipt",action="append",default=[])
        if cmd=="score":
            for k in ("private","pred","review-request","review-reply"):p.add_argument("--"+k,type=Path,required=True)
            p.add_argument("--receipt",required=True);p.add_argument("--review-receipt",required=True)
    p=s.add_parser("respond")
    for k in ("public","private","request","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--receipt",required=True);p.add_argument("--review",action="store_true")
    p=s.add_parser("reviewplan")
    for k in ("public","pred","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--receipt",required=True)
    p=s.add_parser("aggregate");p.add_argument("--score",type=Path,action="append",required=True);p.add_argument("--out",type=Path,required=True)
    z=ap.parse_args()
    with a.registered():
        if z.cmd=="generate":generate(z.out,z.seed,z.limit)
        elif z.cmd=="respond":respond(z.public,z.private,z.request,z.receipt,z.out,z.review)
        elif z.cmd=="reviewplan":reviewplan(z.public,z.pred,z.receipt,z.out)
        elif z.cmd=="aggregate":aggregate(z.score,z.out)
        elif z.cmd=="plan":plan(z.public,z.request,z.reply,z.request_receipt,z.out)
        elif z.cmd=="freeze":freeze(z.public,z.request,z.reply,z.request_receipt,z.out)
        else:score(z.public,z.private,z.request,z.reply,z.request_receipt,z.pred,z.receipt,z.review_request,z.review_reply,z.review_receipt,z.out)
if __name__=="__main__":main()
