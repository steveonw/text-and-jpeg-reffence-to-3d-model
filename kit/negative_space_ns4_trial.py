"""NS.4 fixture generator, public-only request/freeze, separate response oracle,
and private score. Two acquisition requests per active arm, whole-wave receipts.
The oracle returns only requested readings. No candidate outcomes authorize edits.
"""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import negative_space as ns1
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns4 as a

FIXTURE=dict(schema="ns4-fixture-v1",cases=31,base="registered local solid slab with optional handle",
    cases_desc="12 painted/groove/pocket/through, 2 flat, 4 new forms, sealed pair, ambient paint-pocket unavailable pair, 2 unavailable, 5 source corruptions, 2 range interval/missing source stress",
    masks="independent accurate requests by default; corrupt single initial or coherent initial/new acquisitions; shifted acquisition calibration stress",
    depth="exact measured first-hit traversal ordinal or conservative ±1 interval; not metric range or real sensor model",
    budget="two full views each request arm; range and mask cost matched in count, not real acquisition expense")
def protocol():return dict(model=a.PROTOCOL,fixture=FIXTURE,hypotheses=[(asdict(h),v) for h,v in a.HYPOTHESES])
def code_hashes():return {Path(x.__file__).name:m.digest(Path(x.__file__)) for x in (ns1,m,t,b,a)}|{Path(__file__).name:m.digest(Path(__file__))}

def make_cases(seed):
    rng=np.random.default_rng(seed);rows=[]
    def case(kind,shape,rig,group,train=("top","side_z"),variant="straight",depth=None,handle=False,**kw):
        c=t.make_case(rng,kind,shape,rig,handle=handle,depth=depth,train=train,holdout=(),group=group,noise=1 if group=="informative" else 0)
        c.update(variant=variant,initial_corrupt=None,new_corrupt=None,missing=None,range_uncertain=0,initial_unavailable=False,holdout_unavailable=False,hidden=False);c.update(kw);return c
    for i,kind in enumerate(("paint","groove","pocket","through")):
        for j,shape in enumerate(("circle","ellipse","offgrid")):
            c=case(kind,shape,("light_a","light_b")[(i+j)%2],"informative",
                train=(("top","side_z") if j!=1 else ("east","side_z")),handle=(kind=="pocket" and j==1),
                depth=([1,2,2][j] if kind=="groove" else [4,7,9][j] if kind=="pocket" else None))
            rows.append(c)
    rows.extend([case("flat","circle","light_a","flat"),case("flat","circle","light_b","flat",handle=True)])
    for kind,variant,dep,rig in (("pocket","taper",8,"light_a"),("pocket","slope",6,"light_b"),("pocket","asymmetric",5,"light_a"),("through","taper_asymmetric",10,"light_b")):
        rows.append(case(kind,"offgrid",rig,"new_shape",train=("east","side_z"),depth=dep,variant=variant))
    same_a=np.array([[.64,.44,.31],[.25,.23,.20]],np.float32);same_bg=np.array([210,215,222],np.uint8)
    for hidden in (False,True):
        c=case("flat","circle","ambient","sealed_pair",train=("side_x","side_z"),hidden=hidden)
        c.update(albedo=same_a,background=same_bg);rows.append(c)
    for kind in ("paint","pocket"):
        c=case(kind,"ellipse","ambient","unobservable_pair",train=("top",),depth=0 if kind=="paint" else 7,missing="all")
        c.update(h=m.Hypothesis(kind,6.,1.5,45,0 if kind=="paint" else 7),albedo=same_a,background=same_bg);rows.append(c)
    rows.extend([case("through","circle","light_a","unavailable",initial_unavailable=True,missing="all"),
                 case("pocket","ellipse","light_b","unavailable",depth=7,holdout_unavailable=True)])
    for init,new in (("top",None),("all",None),("all","top_a"),("all","all"),("all","shifted")):
        c=case("paint","circle","light_a","corrupted",initial_corrupt=init,new_corrupt=new)
        rows.append(c)
    rows.extend([case("pocket","offgrid","light_b","range_interval",depth=7,range_uncertain=1,train=("east","side_z")),
                 case("through","ellipse","light_a","missing_source",missing="top_a",train=("top","side_z"))])
    assert len(rows)==31,len(rows)
    rng.shuffle(rows);return rows,rng

def actual(q,handle):
    h=m.Hypothesis(**q["hypothesis"]);occ,inner=b.variant_geometry(h,handle,q["variant"])
    if q["hidden"]:
        void=((m.X+.5-18)**2+(m.Y+.5-8)**2+(m.Z+.5-18)**2)<=3.2**2
        occ=occ&~void
    return occ,inner

def wrong(q,handle):
    h=m.Hypothesis(**q["hypothesis"])
    return m.geometry(m.Hypothesis("through",h.radius,h.stretch,h.angle,m.THICKNESS),handle)

def make_read(q,c,view,modality,*,held=False):
    occ,_=actual(q,c["handle"])
    bad=q["new_corrupt"]
    if not held and (bad in ("all","shifted") or bad=="top_a" and view=="ns4_top_a"):
        occ,_=wrong(q,c["handle"])
    avail=np.ones((m.H,m.W),bool)
    if (held and q["holdout_unavailable"]) or (not held and (q["missing"]=="all" or q["missing"]=="top_a" and view=="ns4_top_a")):
        avail[:]=False
    r=a.predicted_reading(occ,view,modality,uncertainty=q["range_uncertain"] if not held else 0,available=avail)
    # A deliberately misregistered acquisition (shift data one pixel, keep the
    # wrong calibration). Use only valid shifted intervals; impossible intervals
    # become missing, not manufactured valid hits.
    if not held and bad=="shifted":
        mask=np.roll(r.mask,1,1);av=np.roll(r.available,1,1);av[:,0]=False
        lo=np.roll(r.lo,1,1);hi=np.roll(r.hi,1,1)
        lens=(m.camera(view).idx!=m.N).sum(1).reshape(m.H,m.W)
        invalid=~av | ((lo>=0)&(hi>=lens))
        lo[invalid]=a.UNKNOWN;hi[invalid]=a.UNKNOWN
        r=a.Reading(view,modality,mask,av,lo,hi)
    return r

def write_read(arr,name,r):
    for k in ("mask","available","lo","hi"):arr[name+"_"+k]=getattr(r,k)

def read_read(arr,name,view,modality):return a.Reading(view,modality,*(arr[name+"_"+k] for k in ("mask","available","lo","hi")))

def generate(out,seed):
    if out.exists():raise ValueError("output exists")
    pub=out/"public";priv=out/"private";pub.mkdir(parents=True);priv.mkdir()
    rows,rng=make_cases(seed);meta=[];key=[];train={};hold={}
    for c in rows:
        name=f"q{int(rng.integers(0,2**56)):014x}";h=c["h"]
        q=dict(id=name,hypothesis=asdict(h),variant=c["variant"],group=c["group"],hidden=c["hidden"],
               initial_corrupt=c["initial_corrupt"],new_corrupt=c["new_corrupt"],missing=c["missing"],range_uncertain=c["range_uncertain"],
               initial_unavailable=c["initial_unavailable"],holdout_unavailable=c["holdout_unavailable"])
        mm=dict(id=name,views=c["train"],rig=c["rig"],handle=c["handle"])
        occ,inner=actual(q,c["handle"])
        f=m.render_geometry(occ,inner,c["rig"],c["train"]);rgb=m.rgb_image(f,c["albedo"],c["background"]);mask=f.mask.copy()
        if q["initial_corrupt"]:
            wf=m.render_geometry(*wrong(q,c["handle"]),c["rig"],c["train"]);wr=m.rgb_image(wf,c["albedo"],c["background"])
            for i,v in enumerate(c["train"]):
                if q["initial_corrupt"]=="all" or v=="top":rgb[i]=wr[i];mask[i]=wf.mask[i]
        if c["noise"]:rgb=np.clip(rgb.astype(np.int16)+rng.integers(-c["noise"],c["noise"]+1,rgb.shape),0,255).astype(np.uint8)
        avail=np.full_like(mask,not q["initial_unavailable"]);train[name+"_rgb"]=rgb;train[name+"_mask"]=mask;train[name+"_available"]=avail
        for v in a.HOLDOUT:write_read(hold,name+"_"+v,make_read(q,mm,v,"range",held=True))
        meta.append(mm);key.append(q)
    np.savez_compressed(pub/"observations.npz",**train);np.savez_compressed(priv/"holdout.npz",**hold)
    t.write_json(pub/"packet.json",dict(schema="ns4-public-v1",protocol=b.obj_digest(protocol()),cases=meta,observations=m.digest(pub/"observations.npz")))
    t.write_json(priv/"truth.json",dict(schema="ns4-private-v1",seed=seed,cases=key,packet=m.digest(pub/"packet.json"),holdout=m.digest(priv/"holdout.npz")))
    print("Generated",len(meta),"cases",flush=True)

def load_public(pub):
    p=t.read_json(pub/"packet.json")
    if p["schema"]!="ns4-public-v1" or p["protocol"]!=b.obj_digest(protocol()) or p["observations"]!=m.digest(pub/"observations.npz"):raise ValueError("input/protocol mismatch")
    ids=t._ids(p["cases"]);arr=np.load(pub/"observations.npz",allow_pickle=False)
    if set(arr.files)!={i+s for i in ids for s in ("_rgb","_mask","_available")}:raise ValueError("public observations inventory")
    for c in p["cases"]:
        if set(c)!={"id","views","rig","handle"} or set(c["views"])&(set(a.ACQUIRE)|set(a.HOLDOUT)):raise ValueError("bad public metadata")
    return p,arr

def private(pub,priv,p):
    k=t.read_json(priv/"truth.json")
    if k["schema"]!="ns4-private-v1" or k["packet"]!=m.digest(pub/"packet.json") or k["holdout"]!=m.digest(priv/"holdout.npz"):raise ValueError("private provenance")
    if set(t._ids(k["cases"]))!=set(t._ids(p["cases"])):raise ValueError("private ID mismatch")
    return {r["id"]:r for r in k["cases"]}

def request_id(name,arm):return name+"_"+arm
def request_record(pub,p,arr,history,wave):
    requests=[]
    for c in p["cases"]:
        o=t._obs(arr,c)
        for arm in a.REQUEST_ARMS:
            prior=history.get((c["id"],arm),[])
            if len(prior)!=wave-1:raise ValueError("invalid wave history")
            view,ranking=a.choose(o,prior,arm);mode="range" if arm.endswith("range") else "mask"
            requests.append(dict(id=c["id"],arm=arm,view=view,modality=mode,ranking=ranking,prior=[r.identity() for r in prior]))
    return dict(schema="ns4-request-v1",wave=wave,packet=m.digest(pub/"packet.json"),code=code_hashes(),requests=requests)

def validate_request(pub,req,receipt,p):
    if m.digest(req)!=receipt:raise ValueError("request receipt mismatch")
    q=t.read_json(req)
    if q["schema"]!="ns4-request-v1" or q["packet"]!=m.digest(pub/"packet.json") or q["code"]!=code_hashes() or q["wave"] not in (1,2):raise ValueError("request provenance")
    ids={(r["id"],arm) for r in p["cases"] for arm in a.REQUEST_ARMS}
    if set((r["id"],r["arm"]) for r in q["requests"])!=ids or len(q["requests"])!=len(ids):raise ValueError("request inventory")
    for r in q["requests"]:
        if r["view"] not in a.ACQUIRE or r["modality"]!=("range" if r["arm"].endswith("range") else "mask") or len(r["prior"])!=q["wave"]-1:raise ValueError("invalid request")
    return q

def reply(pub,priv,req,receipt,out):
    if out.exists():raise ValueError("reply output exists")
    p,_=load_public(pub);q=validate_request(pub,req,receipt,p) # before private
    key=private(pub,priv,p);meta={c["id"]:c for c in p["cases"]};arrays={}
    for r in q["requests"]:
        name=r["id"];arm=r["arm"];z=make_read(key[name],meta[name],r["view"],r["modality"])
        write_read(arrays,request_id(name,arm),z)
    out.mkdir();np.savez_compressed(out/"readings.npz",**arrays)
    t.write_json(out/"reply.json",dict(schema="ns4-reply-v1",request=receipt,packet=q["packet"],wave=q["wave"],arrays=m.digest(out/"readings.npz")))
    print("Responded to",len(q["requests"]),"requests; only requested views.",flush=True)

def read_history(pub,p,arr,exchanges,expected):
    history=defaultdict(list);chain=[]
    if len(exchanges)!=len(expected):raise ValueError("receipt count")
    for wave,(req,rep) in enumerate(exchanges,1):
        receipt=expected[wave-1]
        q=validate_request(pub,req,receipt,p)
        if q!=request_record(pub,p,arr,history,wave):raise ValueError("request not deterministic from previous replies")
        z=t.read_json(rep/"reply.json")
        if z!=dict(schema="ns4-reply-v1",request=receipt,packet=m.digest(pub/"packet.json"),wave=wave,arrays=m.digest(rep/"readings.npz")):raise ValueError("reply provenance")
        rr=np.load(rep/"readings.npz",allow_pickle=False)
        names={request_id(r["id"],r["arm"])+"_"+s for r in q["requests"] for s in ("mask","available","lo","hi")}
        if set(rr.files)!=names:raise ValueError("unexpected response inventory")
        for r in q["requests"]:
            h=history[(r["id"],r["arm"])]
            if any(x.view==r["view"] for x in h):raise ValueError("repeat view")
            h.append(read_read(rr,request_id(r["id"],r["arm"]),r["view"],r["modality"]))
        chain.append(dict(request=receipt,reply=m.digest(rep/"reply.json"),arrays=m.digest(rep/"readings.npz")))
    return history,chain

def plan(pub,exchanges,expected,out):
    if out.exists() or len(exchanges)>=a.BUDGET:raise ValueError("request output or budget")
    p,arr=load_public(pub);history,_=read_history(pub,p,arr,exchanges,expected)
    t.write_json(out,request_record(pub,p,arr,history,len(exchanges)+1));print("REQUEST_SHA256",m.digest(out),flush=True)

def make_predictions(p,arr,history):
    rows={}
    for c in p["cases"]:
        i=c["id"];o=t._obs(arr,c);rows[i]={}
        for arm in a.POLICIES:
            reads=history.get((i,arm),[])
            _,tx=a.propose(o,reads,arm)
            rows[i][arm]=tx
    return rows

def freeze(pub,exchanges,expected,out):
    if out.exists() or len(exchanges)!=a.BUDGET:raise ValueError("invalid freeze")
    p,arr=load_public(pub);history,chain=read_history(pub,p,arr,exchanges,expected)
    rows=make_predictions(p,arr,history);out.mkdir()
    t.write_json(out/"predictions.json",dict(schema="ns4-predictions-v1",cases=rows))
    t.write_json(out/"freeze.json",dict(schema="ns4-freeze-v1",packet=m.digest(pub/"packet.json"),code=code_hashes(),chain=chain,predictions=m.digest(out/"predictions.json")))
    print("FREEZE_SHA256",m.digest(out/"freeze.json"),flush=True)

def validate_frozen(pub,exchanges,expected,pred,receipt):
    if m.digest(pred/"freeze.json")!=receipt:raise ValueError("changed freeze receipt")
    p,arr=load_public(pub);history,chain=read_history(pub,p,arr,exchanges,expected)
    if t.read_json(pred/"freeze.json")!=dict(schema="ns4-freeze-v1",packet=m.digest(pub/"packet.json"),code=code_hashes(),chain=chain,predictions=m.digest(pred/"predictions.json")):raise ValueError("changed source or results")
    stored=t.read_json(pred/"predictions.json")
    if stored!=dict(schema="ns4-predictions-v1",cases=make_predictions(p,arr,history)):raise ValueError("frozen transaction replay differs")
    return p,arr,history,stored["cases"]

def score(pub,priv,exchanges,expected,pred,receipt,out):
    if out.exists():raise ValueError("score exists")
    p,arr,history,frozen=validate_frozen(pub,exchanges,expected,pred,receipt)
    key=private(pub,priv,p);he=np.load(priv/"holdout.npz",allow_pickle=False);rows=[]
    for c in p["cases"]:
        i=c["id"];q=key[i];o=t._obs(arr,c);base=b.base_grid(o.handle);truth,_=actual(q,c["handle"])
        hold=[read_read(he,i+"_"+v,v,"range") for v in a.HOLDOUT]
        row=dict(id=i,group=q["group"],kind=q["hypothesis"]["kind"],hidden=q["hidden"],initial_corrupt=q["initial_corrupt"],
                 new_corrupt=q["new_corrupt"],missing=q["missing"],range_uncertain=q["range_uncertain"],holdout_unavailable=q["holdout_unavailable"],
                 initial_signature=m.signature(o),arms={})
        for arm in a.POLICIES:
            reads=history.get((i,arm),[]);tx=frozen[i][arm]
            after,expected_tx=a.propose(o,reads,arm)
            if tx!=expected_tx or not np.array_equal(a.rollback(after,tx),base):raise ValueError("rollback/replay failed")
            veto=a.holdout(base,after,hold,o.rig,o.handle)
            final=after if veto in ("accepted","no-edit") else a.rollback(after,tx)
            row["arms"][arm]=dict(views=[r.view for r in reads],available_views=sum(int(r.available.any()) for r in reads),source_signatures=[r.identity() for r in reads],
                     train=b.metrics(base,after,truth,o),final=b.metrics(base,final,truth,o),holdout=veto,rollback=True,
                     allowed=tx["allowed"],unresolved=tx["unresolved"],conflicting=tx["conflicting"],protected=tx["protected"],
                     new_evidence=tx["new_evidence"],strokes=len(tx["strokes"]),reject=dict(Counter(k for s in tx["strokes"] for k in s["reasons"])),
                     transaction=b.obj_digest({k:v for k,v in tx.items() if k!="source" and k!="sha256"}))
        rows.append(row)
    out.mkdir();t.write_json(out/"private-rows.json",rows);print("Scored",len(rows),"cases; all rollbacks exact.",flush=True)

def aggregate(dirs,out):
    rows=[r for d in dirs for r in t.read_json(d/"private-rows.json")]
    subsets={"clean":[r for r in rows if r["group"]!="corrupted"],"corrupted":[r for r in rows if r["group"]=="corrupted"],
             "blind_recess":[r for r in rows if r["kind"] in ("groove","pocket") and r["group"] not in ("unobservable_pair","unavailable")],
             "through":[r for r in rows if r["kind"]=="through" and r["group"]!="unavailable"],
             "range_interval":[r for r in rows if r["group"]=="range_interval"],
             "missing_source":[r for r in rows if r["group"]=="missing_source"],
             "sealed_pair":[r for r in rows if r["group"]=="sealed_pair"],
             "unobservable_pair":[r for r in rows if r["group"]=="unobservable_pair"]}
    def stats(data,arm,phase):
        q=[r["arms"][arm][phase] for r in data]
        return dict(cases=len(q),target=sum(g["target"] for g in q),correct=sum(g["correct"] for g in q),false=sum(g["false"] for g in q),
                    missed=sum(g["missed"] for g in q),exact=sum(g["exact"] for g in q),affected=sum(g["removed"]>0 for g in q),
                    false_cases=sum(g["false"]>0 for g in q),false_paths=sum(g["path"] and not g["true_path"] for g in q),
                    true_paths=sum(g["path"] and g["true_path"] for g in q),
                    mean_iou=float(np.mean([g["iou"] for g in q])) if q else None)
    result=dict(schema="ns4-public-results-v1",protocol=protocol(),cases=len(rows),arms={},identical_controls=[])
    for arm in a.POLICIES:
        result["arms"][arm]=dict(train={k:stats(v,arm,"train") for k,v in subsets.items()},final={k:stats(v,arm,"final") for k,v in subsets.items()},
            requests=sum(len(r["arms"][arm]["views"]) for r in rows),available_requests=sum(r["arms"][arm]["available_views"] for r in rows),
            views=dict(Counter(v for r in rows for v in r["arms"][arm]["views"])),
            first_views=dict(Counter(r["arms"][arm]["views"][0] for r in rows if r["arms"][arm]["views"])),
            second_views=dict(Counter(r["arms"][arm]["views"][1] for r in rows if len(r["arms"][arm]["views"])>1)),
            holdout=dict(Counter(r["arms"][arm]["holdout"] for r in rows)),rollbacks=sum(r["arms"][arm]["rollback"] for r in rows),
            conflicts=sum(r["arms"][arm]["conflicting"] for r in rows))
    for d in dirs:
        local=t.read_json(d/"private-rows.json");groups=defaultdict(list)
        for r in local:groups[r["initial_signature"]].append(r)
        for g in groups.values():
            if len(g)>1:
                same=all(g[0]["arms"][a_]["views"]==r["arms"][a_]["views"] and g[0]["arms"][a_]["source_signatures"]==r["arms"][a_]["source_signatures"] and g[0]["arms"][a_]["transaction"]==r["arms"][a_]["transaction"] for a_ in a.POLICIES for r in g)
                result["identical_controls"].append(dict(size=len(g),group=g[0]["group"],identical=same,all_no_edits=all(not r["arms"][a_]["final"]["removed"] for r in g for a_ in a.POLICIES)))
    t.write_json(out,result)
    for arm,z in result["arms"].items():
        print(arm,"clean",z["final"]["clean"],"blind",z["final"]["blind_recess"],"corrupt",z["final"]["corrupted"],"views",z["views"],"veto",z["holdout"],flush=True)

def main():
    ap=argparse.ArgumentParser();subs=ap.add_subparsers(dest="cmd",required=True)
    g=subs.add_parser("generate");g.add_argument("--out",type=Path,required=True);g.add_argument("--seed",type=int,required=True)
    for cmd in ("plan","freeze","score"):
        q=subs.add_parser(cmd);q.add_argument("--public",type=Path,required=True);q.add_argument("--out",type=Path,required=True)
        q.add_argument("--request",type=Path,action="append",default=[]);q.add_argument("--reply",type=Path,action="append",default=[]);q.add_argument("--request-receipt",action="append",default=[])
        if cmd=="score":q.add_argument("--private",type=Path,required=True);q.add_argument("--pred",type=Path,required=True);q.add_argument("--receipt",required=True)
    q=subs.add_parser("respond")
    for k in ("public","private","request","out"):q.add_argument("--"+k,type=Path,required=True)
    q.add_argument("--receipt",required=True)
    q=subs.add_parser("aggregate");q.add_argument("--score",type=Path,action="append",required=True);q.add_argument("--out",type=Path,required=True)
    z=ap.parse_args()
    with a.registered_views():
        if z.cmd=="generate":generate(z.out,z.seed)
        elif z.cmd=="respond":reply(z.public,z.private,z.request,z.receipt,z.out)
        elif z.cmd=="aggregate":aggregate(z.score,z.out)
        else:
            if len(z.request)!=len(z.reply):raise ValueError("history pairing")
            pairs=list(zip(z.request,z.reply))
            if z.cmd=="plan":plan(z.public,pairs,z.request_receipt,z.out)
            elif z.cmd=="freeze":freeze(z.public,pairs,z.request_receipt,z.out)
            else:score(z.public,z.private,pairs,z.request_receipt,z.pred,z.receipt,z.out)
if __name__=="__main__":main()
