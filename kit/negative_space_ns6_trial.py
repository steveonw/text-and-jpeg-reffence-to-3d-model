"""NS6 fresh synthetic fixture and frozen review/score exchange.
NS5 planning/freeze is unchanged; NS6 oracle serves only requested rays.
"""
import argparse
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns5 as a
import negative_space_ns5_trial as old
import negative_space_ns6 as s

def hashes():return old.code_hashes()|{Path(x.__file__).name:m.digest(Path(x.__file__)) for x in (s,)}|{Path(__file__).name:m.digest(Path(__file__))}
def generate(out,seed,limit):
    if out.exists():raise ValueError("output exists")
    pub=out/"public";priv=out/"private";pub.mkdir(parents=True);priv.mkdir()
    rows,rng=old.case_rows(seed)
    # Keep all 33 previous families, then add 10 independent mixed/error
    # challenges. Hidden alternatives are not added to the planner bank.
    template=next(x for x in rows if x["group"]=="oriented")
    for j,mode in enumerate(("depth","rim","shift","small","small","offset","offset","interval","common","partial")):
        f=a.FACES[j%6];size=(10,12,14)[j%3];rad=float(size*rng.uniform(.26,.32));depth=int(size*.48)
        h=("pocket",f,rad,depth,0.,.88);fake=None
        if mode=="depth":fake=("pocket",f,rad,depth+1,0.,.88)
        elif mode=="rim":fake=("pocket",f,rad+.65,depth,0.,.88)
        elif mode=="shift":fake=("pocket",f,rad,depth+2,0.,.88)
        elif mode=="small":h=("paint",f,rad,0,0.,.88);fake=("groove",f,rad,1,0.,.88)
        elif mode=="common":fake=("through",f,rad,size,0.,.88)
        # offset controls use coherent acquisition errors as well as
        # shifted review, one mixed and one otherwise accurate candidate.
        elif mode=="offset" and j==5:fake=("pocket",f,rad+.5,depth+1,0.,.88)
        rows.append(dict(template,size=size,h=h,group="challenge_"+mode,rig="light_a",views=("ns5_initial_a",),
            legal=list(a.ACQUIRE),review_legal=list(a.REVIEW),missing=None,range_interval=0,corrupt=None,review_missing=False,
            initial_unavailable=False,albedo=np.array([[.68,.51,.38],[.27,.22,.18]],np.float32),bg=np.array([211,219,222],np.uint8),noise=0,
            fake=fake,review_offset=1 if mode=="offset" else 0,review_interval=1 if mode=="interval" else 0,
            review_common=mode=="common",review_partial=mode=="partial",acq_shift=mode=="shift"))
    rng.shuffle(rows);meta=[];key=[];arrays={}
    for c in rows[:limit]:
        i=f"n{int(rng.integers(0,2**56)):014x}"
        mm=dict(id=i,size=c["size"],views=c["views"],rig=c["rig"],legal=c["legal"],review_legal=c["review_legal"])
        q={k:c[k] for k in ("h","group","missing","range_interval","corrupt","review_missing","initial_unavailable")}
        q.update(id=i,fake=c.get("fake"),review_offset=c.get("review_offset",0),review_interval=c.get("review_interval",0),review_common=c.get("review_common",False),review_partial=c.get("review_partial",False),acq_shift=c.get("acq_shift",False))
        occ,inner=a.geometry(c["size"],tuple(q["fake"] or q["h"]))
        if q["corrupt"] in ("coherent","coherent_shifted"):occ,inner=old.fake(mm,q)
        f=m.render_geometry(occ,inner,c["rig"],c["views"]);rgb=m.rgb_image(f,c["albedo"],c["bg"])
        if c["noise"]:rgb=np.clip(rgb.astype(np.int16)+rng.integers(-c["noise"],c["noise"]+1,rgb.shape),0,255).astype(np.uint8)
        arrays[i+"_rgb"]=rgb;arrays[i+"_mask"]=f.mask;arrays[i+"_available"]=np.full_like(f.mask,not c["initial_unavailable"])
        meta.append(mm);key.append(q)
    np.savez_compressed(pub/"observations.npz",**arrays)
    t.write_json(pub/"packet.json",dict(schema="ns5-public-v1",protocol=b.obj_digest(old.protocol()),observations=m.digest(pub/"observations.npz"),cases=meta))
    # Calibration bounds are public, error modes/actual offsets are not.
    t.write_json(pub/"review-calibration.json",dict(schema="ns6-calibration-v1",packet=m.digest(pub/"packet.json"),offsets={q["id"]:q["review_offset"] for q in key}))
    t.write_json(priv/"truth.json",dict(schema="ns5-private-v1",packet=m.digest(pub/"packet.json"),seed=seed,cases=key))
    print("Generated",len(meta),"cases",flush=True)

def calibration(pub,p):
    z=t.read_json(pub/"review-calibration.json")
    if z["schema"]!="ns6-calibration-v1" or z["packet"]!=m.digest(pub/"packet.json") or set(z["offsets"])!={x["id"] for x in p["cases"]} or any(type(v)!=int or v not in (0,1) for v in z["offsets"].values()):raise ValueError("calibration provenance")
    return z["offsets"]

def reading(c,q,v,p,wave,review,cache,second=False):
    if not review and not q.get("fake"):return old.oracle_read(c,q,v,p,wave,False,cache)
    offset=q.get("review_offset",0) if review else 0
    unavailable=(review and (q["review_missing"] or q.get("review_partial",False) and second)) or (not review and (q["missing"]=="all" or q["missing"]=="first_request" and wave==1))
    if unavailable:rec=dict(view=v,pixel=p,lo=-2,hi=-2,available=False)
    else:
        shifted=bool(offset or (not review and q.get("acq_shift")))
        actual=p+1 if shifted and p%m.W<m.W-1 else p-1 if shifted else p
        h=q["fake"] if q.get("fake") and (not review or q.get("review_common")) else q["h"]
        ck=(c["id"],v,tuple(h))
        if ck not in cache:cache[ck]=a.code_grid(a.geometry(c["size"],tuple(h))[0],v)
        code=int(cache[ck][actual]);n=int((m.camera(v).idx[p]!=m.N).sum())
        margin=q.get("review_interval",0) if review else q["range_interval"]
        if code<0:rec=dict(view=v,pixel=p,lo=-1,hi=-1,available=True)
        elif code>=n:rec=dict(view=v,pixel=p,lo=-2,hi=-2,available=False)
        else:rec=dict(view=v,pixel=p,lo=max(0,code-margin),hi=min(n-1,code+margin),available=True)
    return dict(rec,offset=offset) if review else rec

def acquisition(pub,priv,req,receipt,out):
    if out.exists():raise ValueError("reply exists")
    p,_=old.load_public(pub);z=old.validate_req(pub,p,req,receipt);key=old.load_private(pub,priv,p);meta={c["id"]:c for c in p["cases"]};cache={};rows=[]
    for r in z["requests"]:
        i=r["id"];rr=[reading(meta[i],key[i],r["view"],x,z["wave"],False,cache) for x in r["pixels"]]
        rows.append(dict(id=i,arm=r["arm"],quota=r["quota"],readings=rr))
    t.write_json(out,dict(schema="ns5-reply-v1",request=receipt,packet=z["packet"],rows=rows))
    print("Acquisition rays",sum(len(r["readings"]) for r in rows),flush=True)

def review_record(pub,p,stored,receipt):
    offsets=calibration(pub,p);rows=[]
    for c in p["cases"]:
        i=c["id"]
        for q in a.QUOTAS:
            for arm in a.ARMS:
                tx=stored[i][f"{arm}-{q}"]
                for plan in s.PLANS:
                    z=a.review_plan(c["size"],tx,q,c["review_legal"]) if plan=="legacy" else s.coverage_plan(c["size"],tx,q,c["review_legal"],offsets[i])
                    rows.append(dict(id=i,arm=arm,quota=q,plan=plan,transaction=tx["sha256"],plans=z))
    return dict(schema="ns6-review-request-v1",packet=m.digest(pub/"packet.json"),calibration=m.digest(pub/"review-calibration.json"),code=hashes(),freeze=receipt,requests=rows)

def validate_review(pub,p,req,receipt):
    if m.digest(req)!=receipt:raise ValueError("review receipt changed")
    z=t.read_json(req)
    if z["schema"]!="ns6-review-request-v1" or z["packet"]!=m.digest(pub/"packet.json") or z["calibration"]!=m.digest(pub/"review-calibration.json") or z["code"]!=hashes():raise ValueError("review provenance")
    meta={c["id"]:c for c in p["cases"]};expected={(i,arm,q,plan) for i in meta for arm in a.ARMS for q in a.QUOTAS for plan in s.PLANS}
    def k(r):return (r["id"],r["arm"],r["quota"],r["plan"])
    if len(z["requests"])!=len(expected) or {k(r) for r in z["requests"]}!=expected:raise ValueError("review inventory")
    for r in z["requests"]:
        c=meta[r["id"]];plans=r["plans"];q=r["quota"]
        if len(plans)!=2 or len({a.axis(x["view"]) for x in plans})!=2:raise ValueError("review view count")
        for x in plans:
            if x["view"] not in c["review_legal"] or len(x["pixels"])!=q//2 or len(set(x["pixels"]))!=q//2 or any(type(y)!=int or y not in a.legal_pixels(c["size"],x["view"]) for y in x["pixels"]):raise ValueError("review pixel inventory")
    return z

def reviewplan(pub,pred,receipt,out):
    if out.exists():raise ValueError("review plan exists")
    p,_=old.load_public(pub);_,stored=old.frozen_basic(pub,pred,receipt)
    t.write_json(out,review_record(pub,p,stored,receipt));print("REVIEW",m.digest(out),flush=True)

def respond(pub,priv,req,receipt,out):
    if out.exists():raise ValueError("reply exists")
    p,_=old.load_public(pub);z=validate_review(pub,p,req,receipt);key=old.load_private(pub,priv,p);meta={c["id"]:c for c in p["cases"]};offsets=calibration(pub,p);cache={};rows=[]
    for r in z["requests"]:
        i=r["id"]
        if offsets[i]!=key[i].get("review_offset",0):raise ValueError("bound mismatch")
        rr=[reading(meta[i],key[i],x["view"],px,0,True,cache,j==1) for j,x in enumerate(r["plans"]) for px in x["pixels"]]
        rows.append({k:r[k] for k in ("id","arm","quota","plan")}|{"readings":rr})
    t.write_json(out,dict(schema="ns6-review-reply-v1",request=receipt,packet=z["packet"],rows=rows));print("Review rays",sum(len(r["readings"]) for r in rows),flush=True)

def load_review(pub,p,z,receipt,rep):
    d=t.read_json(rep)
    if d["schema"]!="ns6-review-reply-v1" or d["request"]!=receipt or d["packet"]!=z["packet"]:raise ValueError("review reply provenance")
    meta={c["id"]:c for c in p["cases"]};offsets=calibration(pub,p)
    def k(r):return (r["id"],r["arm"],r["quota"],r["plan"])
    rr={k(r):r["readings"] for r in d["rows"]}
    if len(rr)!=len(d["rows"]) or set(rr)!={k(r) for r in z["requests"]}:raise ValueError("review reply inventory")
    for r in z["requests"]:
        wanted=[(x["view"],px) for x in r["plans"] for px in x["pixels"]];read=rr[k(r)]
        if [(x["view"],x["pixel"]) for x in read]!=wanted or any(x["offset"]!=offsets[r["id"]] for x in read):raise ValueError("unrequested review or offset change")
        for x in read:s.decode(meta[r["id"]]["size"],x)
    return rr

def public_replay(pub,requests,replies,receipts,pred,receipt,review_req,review_rep,review_receipt,full):
    p,arr=old.load_public(pub);f,stored=old.frozen_basic(pub,pred,receipt)
    if full:h,chain=old.histories(pub,p,arr,requests,replies,receipts)
    else:
        if not len(requests)==len(replies)==len(receipts)==2:raise ValueError("acquisition count")
        h=defaultdict(list);chain=[]
        for req,rep,sha in zip(requests,replies,receipts):
            z=old.validate_req(pub,p,req,sha);rr=old.validate_reply(p,z,sha,rep)
            for k,v in rr.items():h[k].extend(v)
            chain.append(dict(request=sha,reply=m.digest(rep)))
    if f["chain"]!=chain or stored!=old.predictions(p,arr,h):raise ValueError("frozen acquisition replay differs")
    r=validate_review(pub,p,review_req,review_receipt)
    if r!=review_record(pub,p,stored,receipt):raise ValueError("review plan differs")
    rr=load_review(pub,p,r,review_receipt,review_rep);out={}
    for c in p["cases"]:
        i=c["id"];o=old.obs(arr,c);out[i]={}
        for q in a.QUOTAS:
            for arm in a.ARMS:
                k=f"{arm}-{q}";out[i][k]={};tx=stored[i][k]
                for policy in s.POLICIES:
                    reads=rr[(i,arm,q,"coverage" if policy=="cover_robust" else "legacy")]
                    after,j=s.apply(c["size"],o,h[(i,arm,q)],tx,reads,q,policy)
                    if not np.array_equal(s.rollback(after,j),a.prior(c["size"])):raise ValueError("review rollback")
                    out[i][k][policy]=j
    return p,arr,stored,out,rr

def final_manifest(pub,pred_receipt,review_req_receipt,review_rep,out):
    return dict(schema="ns6-final-v1",packet=m.digest(pub/"packet.json"),code=hashes(),calibration=m.digest(pub/"review-calibration.json"),prior_freeze=pred_receipt,review_request=review_req_receipt,review_reply=m.digest(review_rep),journals=m.digest(out/"journals.json"))

def finish(args):
    if args.out.exists():raise ValueError("final exists")
    p,arr,stored,out,rr=public_replay(args.public,args.request,args.reply,args.request_receipt,args.pred,args.receipt,args.review_request,args.review_reply,args.review_receipt,False)
    args.out.mkdir();t.write_json(args.out/"journals.json",dict(schema="ns6-journals-v1",cases=out))
    t.write_json(args.out/"freeze.json",final_manifest(args.public,args.receipt,args.review_receipt,args.review_reply,args.out));print("FINAL",m.digest(args.out/"freeze.json"),flush=True)

def score(args):
    if args.out.exists() or m.digest(args.final/"freeze.json")!=args.final_receipt or t.read_json(args.final/"freeze.json")!=final_manifest(args.public,args.receipt,args.review_receipt,args.review_reply,args.final):raise ValueError("final receipt changed")
    p,arr,stored,out,rr=public_replay(args.public,args.request,args.reply,args.request_receipt,args.pred,args.receipt,args.review_request,args.review_reply,args.review_receipt,True)
    if t.read_json(args.final/"journals.json")!=dict(schema="ns6-journals-v1",cases=out):raise ValueError("reviewed journal replay differs")
    key=old.load_private(args.public,args.private,p);rows=[]
    for c in p["cases"]:
        i=c["id"];h=key[i];true,_=old.truth(c,h);base=a.prior(c["size"])
        row=dict(id=i,group=h["group"],corrupt=h["corrupt"],fake=h.get("fake") is not None,review_common=h.get("review_common",False),signature=m.signature(old.obs(arr,c)),arms={})
        for k,policies in out[i].items():
            arm,q=k.split("-");q=int(q);tx=stored[i][k];proposal=base.copy();proposal.ravel()[tx["ids"]]=False;z=dict(proposed=a.metrics(c["size"],proposal,true),policies={})
            for policy,j in policies.items():
                after=base.copy();after.ravel()[j["ids"]]=False;part=j["partition"];v=a.metrics(c["size"],after,true)
                v.update(confirmed=len(part["confirmed"]),protected=len(part["protected"]),unknown=len(part["unknown"]),confirmed_wrong=int(true.ravel()[part["confirmed"]].sum()),available=part["available"],rollback=True,verdict=j["verdict"],signature=b.obj_digest({x:y for x,y in j.items() if x not in ("parent","sha256")}),review_signature=b.obj_digest(rr[(i,arm,q,"coverage" if policy=="cover_robust" else "legacy")]))
                z["policies"][policy]=v
            row["arms"][k]=z
        rows.append(row)
    args.out.mkdir();t.write_json(args.out/"private-rows.json",rows);print("SCORED",len(rows),"cases",flush=True)

def aggregate(dirs,out):
    rows=[r for d in dirs for r in t.read_json(d/"private-rows.json")]
    # "trusted" excludes unflagged acquisition errors but includes bounds,
    # missing and inaccessible measurements. "common" is separate.
    groups={"all":rows,"trusted":[r for r in rows if not(r["corrupt"] or r["fake"])],"acquisition_error":[r for r in rows if (r["corrupt"] or r["fake"]) and not r["review_common"]],"common":[r for r in rows if r["review_common"]],"mixed":[r for r in rows if r["group"] in ("challenge_depth","challenge_rim","challenge_shift")],"offset":[r for r in rows if r["group"]=="challenge_offset"],"small":[r for r in rows if r["group"]=="challenge_small"],"review_unavailable":[r for r in rows if r["group"]=="review_unavailable"],"partial":[r for r in rows if r["group"]=="challenge_partial"],"interval":[r for r in rows if r["group"] in ("interval","challenge_interval")],"blocked":[r for r in rows if r["group"]=="blocked"]}
    result=dict(schema="ns6-results-v1",protocol=s.PROTOCOL,cases=len(rows),arms={},pairs=[])
    def stat(vals):
        z={k:sum(v.get(k,0) for v in vals) for k in ("target","correct","false","missed","confirmed","protected","unknown","confirmed_wrong","available","rollback","exact")}
        return z|dict(cases=len(vals),false_cases=sum(v["false"]>0 for v in vals),false_paths=sum(v["path"] and not v["true_path"] for v in vals),true_paths=sum(v["path"] and v["true_path"] for v in vals),edited_cases=sum(v["correct"]+v["false"]>0 for v in vals))
    for arm in a.ARMS:
        for q in a.QUOTAS:
            k=f"{arm}-{q}";result["arms"][k]={}
            for group,items in groups.items():
                z=[r["arms"][k] for r in items]
                result["arms"][k][group]=dict(proposed=stat([v["proposed"] for v in z]),policies={policy:stat([v["policies"][policy] for v in z]) for policy in s.POLICIES})
    for d in dirs:
        g=defaultdict(list)
        for row in t.read_json(d/"private-rows.json"):
            if row["group"] in ("sealed_pair","unobservable_pair"):g[row["signature"]].append(row)
        for pair in g.values():
            if len(pair)==2:
                same=all(r["arms"][k]["policies"][p]["signature"]==pair[0]["arms"][k]["policies"][p]["signature"] for r in pair for k in r["arms"] for p in s.POLICIES)
                empty=all(r["arms"][k]["policies"][p]["correct"]+r["arms"][k]["policies"][p]["false"]==0 for r in pair for k in r["arms"] for p in s.POLICIES)
                result["pairs"].append(dict(group=pair[0]["group"],identical=same,no_edits=empty))
    t.write_json(out,result)
    for k,z in result["arms"].items():
        print(k,{p:(z["trusted"]["policies"][p]["correct"],z["acquisition_error"]["policies"][p]["false"],z["common"]["policies"][p]["false"]) for p in s.POLICIES},flush=True)

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("generate");g.add_argument("--out",type=Path,required=True);g.add_argument("--seed",type=int,required=True);g.add_argument("--limit",type=int)
    for cmd in ("acquire","respond"):
        p=sub.add_parser(cmd)
        for k in ("public","private","request","out"):p.add_argument("--"+k,type=Path,required=True)
        p.add_argument("--receipt",required=True)
    p=sub.add_parser("reviewplan")
    for k in ("public","pred","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--receipt",required=True)
    for cmd in ("finish","score"):
        p=sub.add_parser(cmd)
        for k in ("public","pred","review-request","review-reply","out"):p.add_argument("--"+k,type=Path,required=True)
        for k in ("receipt","review-receipt"):p.add_argument("--"+k,required=True)
        for k in ("request","reply","request-receipt"):p.add_argument("--"+k,action="append",required=True,type=str if k=="request-receipt" else Path)
        if cmd=="score":
            for k in ("private","final"):p.add_argument("--"+k,type=Path,required=True)
            p.add_argument("--final-receipt",required=True)
    p=sub.add_parser("aggregate");p.add_argument("--score",type=Path,action="append",required=True);p.add_argument("--out",type=Path,required=True)
    z=ap.parse_args()
    with a.registered():
        if z.cmd=="generate":generate(z.out,z.seed,z.limit)
        elif z.cmd=="acquire":acquisition(z.public,z.private,z.request,z.receipt,z.out)
        elif z.cmd=="respond":respond(z.public,z.private,z.request,z.receipt,z.out)
        elif z.cmd=="reviewplan":reviewplan(z.public,z.pred,z.receipt,z.out)
        elif z.cmd=="finish":finish(z)
        elif z.cmd=="score":score(z)
        else:aggregate(z.score,z.out)
if __name__=="__main__":main()
