"""NS7 anonymous source-family packets, frozen matched-budget review exchange.

NS5 acquisition and NS6 acquisition oracle are retained; only review
channels and their calibration controls change. Hidden score occurs
after all policy journals have been frozen by a public-only operator.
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
import negative_space_ns6 as ns6
import negative_space_ns6_trial as prior
import negative_space_ns7 as s

def hashes():
    return prior.hashes()|{Path(s.__file__).name:m.digest(Path(s.__file__)),Path(__file__).name:m.digest(Path(__file__))}
MODES=("shared_A","shared_AB","shared_ABC","known_alias","mask_limit","mixed_rim","small_paint","anchor_shift","anchor_partial","anchor_conflict","anchor_lie","B_missing","B_false_solid","mask_truth")
def generate(out,seed,limit):
    if out.exists():raise ValueError("output exists")
    pub=out/"public";priv=out/"private";pub.mkdir(parents=True);priv.mkdir()
    rows,rng=old.case_rows(seed);template=next(x for x in rows if x["group"]=="oriented")
    for j,mode in enumerate(MODES):
        face=("yp","xp","zp")[j%3];size=(10,12,14)[j%3];rad=float(size*rng.uniform(.27,.33));depth=int(size*.45)
        h=("pocket",face,rad,depth,0.,.85);fake=("through",face,rad,size,0.,.85)
        if mode=="mixed_rim":fake=("pocket",face,rad+.65,depth,0.,.85)
        if mode=="small_paint":h=("paint",face,rad,0,0.,.85);fake=("groove",face,rad,1,0.,.85)
        if mode in ("anchor_shift","anchor_partial","anchor_conflict","anchor_lie"):fake=("pocket",face,rad,depth+2,0.,.85)
        if mode in ("B_false_solid","mask_truth"):fake=None
        rows.append(dict(template,size=size,h=h,group="source_"+mode,rig="light_a",views=("ns5_initial_a",),legal=list(a.ACQUIRE),review_legal=list(a.REVIEW),
            missing=None,range_interval=0,corrupt=None,review_missing=False,initial_unavailable=False,
            albedo=np.array([[.68,.51,.38],[.27,.22,.18]],np.float32),bg=np.array([211,219,222],np.uint8),noise=0,fake=fake))
    rng.shuffle(rows);meta=[];key=[];arrays={};sources={}
    for c in rows[:limit]:
        i=f"p{int(rng.integers(0,2**56)):014x}";mode=c["group"].removeprefix("source_")
        mm=dict(id=i,size=c["size"],views=c["views"],rig=c["rig"],legal=c["legal"],review_legal=c["review_legal"])
        q={k:c[k] for k in ("h","group","missing","range_interval","corrupt","review_missing","initial_unavailable")}
        q.update(id=i,fake=c.get("fake"),review_offset=0,review_interval=0,review_common=False,review_partial=False,acq_shift=False)
        truth=c["h"];alt=c.get("fake")
        if c["corrupt"] in ("coherent","coherent_shifted"):alt=("through",truth[1],truth[2],c["size"],0.,truth[5])
        channels={k:dict(lineage=k,modality="range") for k in s.CHANNELS}
        if mode=="known_alias":channels["B"]["lineage"]="A"
        if mode in ("mask_limit","mask_truth"):channels["C"]["modality"]="mask_rgb"
        cfg={k:dict(h=truth,u=0,d=0,anchor="exact",range_margin=0,missing=c["review_missing"]) for k in s.CHANNELS}
        if alt is not None:cfg["A"]["h"]=alt
        if c["corrupt"]=="coherent_shifted":cfg["A"]["u"]=1
        if c["group"]=="interval":cfg["B"]["range_margin"]=1
        if mode in ("shared_AB","shared_ABC","known_alias","mask_limit"):cfg["B"]["h"]=alt
        if mode=="shared_ABC":cfg["C"]["h"]=alt
        if mode in ("anchor_shift","anchor_partial","anchor_conflict","anchor_lie"):
            cfg["B"].update(u=1,d=1 if mode!="anchor_partial" else 0,anchor={"anchor_shift":"exact","anchor_partial":"partial","anchor_conflict":"conflict","anchor_lie":"lie"}[mode])
        if mode=="B_missing":cfg["B"]["missing"]=True
        if mode=="B_false_solid":cfg["B"]["h"]=("flat",truth[1],truth[2],0,0.,truth[5])
        q["review_sources"]=cfg
        occ,inner=a.geometry(c["size"],tuple(alt or truth))
        f=m.render_geometry(occ,inner,c["rig"],c["views"]);rgb=m.rgb_image(f,c["albedo"],c["bg"])
        if c["noise"]:rgb=np.clip(rgb.astype(np.int16)+rng.integers(-c["noise"],c["noise"]+1,rgb.shape),0,255).astype(np.uint8)
        arrays[i+"_rgb"]=rgb;arrays[i+"_mask"]=f.mask;arrays[i+"_available"]=np.full_like(f.mask,not c["initial_unavailable"])
        meta.append(mm);key.append(q);sources[i]=channels
    np.savez_compressed(pub/"observations.npz",**arrays)
    t.write_json(pub/"packet.json",dict(schema="ns5-public-v1",protocol=b.obj_digest(old.protocol()),observations=m.digest(pub/"observations.npz"),cases=meta))
    t.write_json(pub/"source-lineage.json",dict(schema="ns7-lineage-v1",packet=m.digest(pub/"packet.json"),cases=sources))
    t.write_json(priv/"truth.json",dict(schema="ns5-private-v1",packet=m.digest(pub/"packet.json"),seed=seed,cases=key))
    print("Generated",len(meta),"cases",flush=True)

def sources(pub,p):
    z=t.read_json(pub/"source-lineage.json")
    if z["schema"]!="ns7-lineage-v1" or z["packet"]!=m.digest(pub/"packet.json") or set(z["cases"])!={r["id"] for r in p["cases"]}:raise ValueError("lineage provenance")
    return {i:s.channel_map(x) for i,x in z["cases"].items()}

def anchor(cfg,i):
    base,slope=s.ANCHORS[i];mode=cfg["anchor"]
    if cfg["missing"] or mode=="partial" and i==1:return dict(anchor=i,available=False,lo=0,hi=0)
    val=base if mode=="lie" else base+slope*cfg["u"]+cfg["d"]
    if mode=="conflict" and i==0:val+=5
    return dict(anchor=i,available=True,lo=val,hi=val)

def geometry_read(c,q,channel,modality,v,p,cache):
    cfg=q["review_sources"][channel];u=cfg["u"];actual=p+u
    if cfg["missing"] or not 0<=p%m.W+u<m.W:return dict(pixel=p,available=False,state="unavailable",lo=0,hi=0,rgb=None)
    ck=(c["id"],channel,v,modality)
    if ck not in cache:
        occ,inner=a.geometry(c["size"],tuple(cfg["h"]))
        code=a.code_grid(occ,v)
        rgb=None
        if modality=="mask_rgb":
            f=m.render_geometry(occ,inner,c["rig"],(v,))
            rgb=m.rgb_image(f,[[.68,.51,.38],[.27,.22,.18]],[211,219,222]).reshape(-1,3)
        cache[ck]=(code,rgb)
    codes,rgb=cache[ck];code=int(codes[actual])
    if modality=="mask_rgb":return dict(pixel=p,available=True,state="foreground" if code>=0 else "empty",lo=0,hi=0,rgb=rgb[actual].tolist())
    if code<0:return dict(pixel=p,available=True,state="empty",lo=0,hi=0,rgb=None)
    d=cfg["d"];r=cfg["range_margin"]
    return dict(pixel=p,available=True,state="hit",lo=max(-1,code+d-r),hi=code+d+r,rgb=None)

def review_record(pub,p,stored,receipt):
    lineage=sources(pub,p);rows=[]
    for c in p["cases"]:
        i=c["id"]
        for q in a.QUOTAS:
            for arm in a.ARMS:
                tx=stored[i][f"{arm}-{q}"];plans=s.plans(c["size"],tx,q,c["review_legal"])
                # One request per schedule; identical channel/view/pixel
                # blocks are reused in oracle implementation (not free to
                # any policy; each schedule is charged Q).
                for name,pair in s.SCHEDULES.items():
                    blocks=[dict(z,channel=ch) for z,ch in zip(plans,pair)]
                    rows.append(dict(id=i,arm=arm,quota=q,schedule=name,transaction=tx["sha256"],blocks=blocks))
    return dict(schema="ns7-review-request-v1",packet=m.digest(pub/"packet.json"),lineage=m.digest(pub/"source-lineage.json"),code=hashes(),freeze=receipt,requests=rows)

def validate_review(pub,p,req,receipt):
    if m.digest(req)!=receipt:raise ValueError("changed review receipt")
    z=t.read_json(req)
    if z["schema"]!="ns7-review-request-v1" or z["packet"]!=m.digest(pub/"packet.json") or z["lineage"]!=m.digest(pub/"source-lineage.json") or z["code"]!=hashes():raise ValueError("review provenance")
    meta={c["id"]:c for c in p["cases"]};expected={(i,arm,q,schedule) for i in meta for arm in a.ARMS for q in a.QUOTAS for schedule in s.SCHEDULES}
    def k(r):return (r["id"],r["arm"],r["quota"],r["schedule"])
    if len(z["requests"])!=len(expected) or {k(x) for x in z["requests"]}!=expected:raise ValueError("review inventory")
    matched={}
    for r in z["requests"]:
        c=meta[r["id"]];bs=r["blocks"];q=r["quota"]
        if len(bs)!=2 or tuple(x["channel"] for x in bs)!=s.SCHEDULES[r["schedule"]] or len({a.axis(x["view"]) for x in bs})!=2:raise ValueError("schedule views")
        for x in bs:
            if x["view"] not in c["review_legal"] or x["anchors"]!=[0,1] or len(x["pixels"])!=q//2-2 or len(set(x["pixels"]))!=q//2-2 or any(type(y)!=int or y not in a.legal_pixels(c["size"],x["view"]) for y in x["pixels"]):raise ValueError("review inventory/budget")
        v=[(x["view"],x["pixels"]) for x in bs];kk=k(r)[:3]
        if kk in matched and matched[kk]!=v:raise ValueError("unmatched schedule pixels")
        matched[kk]=v
    return z

def reviewplan(pub,pred,receipt,out):
    if out.exists():raise ValueError("review plan exists")
    p,_=old.load_public(pub);_,stored=old.frozen_basic(pub,pred,receipt)
    t.write_json(out,review_record(pub,p,stored,receipt));print("REVIEW",m.digest(out),flush=True)

def respond(pub,priv,req,receipt,out):
    if out.exists():raise ValueError("reply exists")
    p,_=old.load_public(pub);z=validate_review(pub,p,req,receipt);key=old.load_private(pub,priv,p);meta={c["id"]:c for c in p["cases"]};src=sources(pub,p);cache={};rows=[]
    for r in z["requests"]:
        i=r["id"];blocks=[]
        for x in r["blocks"]:
            ch=x["channel"];v=x["view"];cfg=key[i]["review_sources"][ch];mod=src[i][ch]["modality"]
            blocks.append(dict(channel=ch,view=v,anchors=[anchor(cfg,j) for j in x["anchors"]],geometry=[geometry_read(meta[i],key[i],ch,mod,v,px,cache) for px in x["pixels"]]))
        rows.append({k:r[k] for k in ("id","arm","quota","schedule")}|{"blocks":blocks})
    t.write_json(out,dict(schema="ns7-review-reply-v1",packet=z["packet"],lineage=z["lineage"],request=receipt,rows=rows))
    print("Review scheduled attempts",sum(len(b["anchors"])+len(b["geometry"]) for r in rows for b in r["blocks"]),flush=True)

def load_review(pub,p,z,receipt,rep):
    d=t.read_json(rep)
    if d["schema"]!="ns7-review-reply-v1" or d["packet"]!=z["packet"] or d["lineage"]!=z["lineage"] or d["request"]!=receipt:raise ValueError("review reply provenance")
    meta={c["id"]:c for c in p["cases"]};src=sources(pub,p)
    def k(r):return (r["id"],r["arm"],r["quota"],r["schedule"])
    rr={k(r):r["blocks"] for r in d["rows"]}
    if len(rr)!=len(d["rows"]) or set(rr)!={k(r) for r in z["requests"]}:raise ValueError("review reply inventory")
    seen={}
    for r in z["requests"]:
        i=r["id"];bs=rr[k(r)]
        if len(bs)!=2:raise ValueError("review blocks")
        for want,got in zip(r["blocks"],bs):
            ch=want["channel"];v=want["view"]
            if got["channel"]!=ch or got["view"]!=v or [x["anchor"] for x in got["anchors"]]!=want["anchors"] or [x["pixel"] for x in got["geometry"]]!=want["pixels"]:raise ValueError("unrequested review sample")
            s.calibration(got["anchors"])
            for x in got["geometry"]:s.validate_geometry(meta[i]["size"],v,x,src[i][ch]["modality"])
            # Same channel/view and candidate pixel list must yield identical
            # replies across matched policy schedules.
            kk=k(r)[:3]+(ch,v)
            if kk in seen and seen[kk]!=got:raise ValueError("inconsistent shared observation")
            seen[kk]=got
    return rr

def public_replay(args,full):
    pub=args.public;p,arr=old.load_public(pub);f,stored=old.frozen_basic(pub,args.pred,args.receipt)
    if full:h,chain=old.histories(pub,p,arr,args.request,args.reply,args.request_receipt)
    else:
        if not len(args.request)==len(args.reply)==len(args.request_receipt)==2:raise ValueError("acquisition count")
        h=defaultdict(list);chain=[]
        for req,rep,sha in zip(args.request,args.reply,args.request_receipt):
            z=old.validate_req(pub,p,req,sha);rr=old.validate_reply(p,z,sha,rep)
            for k,v in rr.items():h[k].extend(v)
            chain.append(dict(request=sha,reply=m.digest(rep)))
    if f["chain"]!=chain or stored!=old.predictions(p,arr,h):raise ValueError("frozen acquisition replay differs")
    review=validate_review(pub,p,args.review_request,args.review_receipt)
    if review!=review_record(pub,p,stored,args.receipt):raise ValueError("review planning replay differs")
    rr=load_review(pub,p,review,args.review_receipt,args.review_reply);src=sources(pub,p);out={}
    for c in p["cases"]:
        i=c["id"];o=old.obs(arr,c);out[i]={}
        for q in a.QUOTAS:
            for arm in a.ARMS:
                k=f"{arm}-{q}";tx=stored[i][k];out[i][k]={}
                for policy,(schedule,_,_) in s.POLICIES.items():
                    current,j=s.apply(c["size"],o,h[(i,arm,q)],tx,q,rr[(i,arm,q,schedule)],src[i],policy)
                    s.rollback(current,j);out[i][k][policy]=j
    return p,arr,stored,out,rr

def final_manifest(args,path):
    return dict(schema="ns7-final-v1",packet=m.digest(args.public/"packet.json"),lineage=m.digest(args.public/"source-lineage.json"),code=hashes(),prior_freeze=args.receipt,review_request=args.review_receipt,review_reply=m.digest(args.review_reply),journals=m.digest(path/"journals.json"))

def finish(args):
    if args.out.exists():raise ValueError("final exists")
    p,arr,stored,out,rr=public_replay(args,False)
    args.out.mkdir();t.write_json(args.out/"journals.json",dict(schema="ns7-journals-v1",cases=out))
    t.write_json(args.out/"freeze.json",final_manifest(args,args.out));print("FINAL",m.digest(args.out/"freeze.json"),flush=True)

def score(args):
    if args.out.exists() or m.digest(args.final/"freeze.json")!=args.final_receipt or t.read_json(args.final/"freeze.json")!=final_manifest(args,args.final):raise ValueError("final receipt changed")
    p,arr,stored,out,rr=public_replay(args,True)
    if t.read_json(args.final/"journals.json")!=dict(schema="ns7-journals-v1",cases=out):raise ValueError("reviewed journal replay differs")
    key=old.load_private(args.public,args.private,p);rows=[]
    for c in p["cases"]:
        i=c["id"];h=key[i];true,_=old.truth(c,h);base=a.prior(c["size"])
        row=dict(id=i,group=h["group"],corrupt=h["corrupt"],fake=h.get("fake") is not None,signature=m.signature(old.obs(arr,c)),arms={})
        for k,policies in out[i].items():
            arm,q=k.split("-");q=int(q);tx=stored[i][k];proposal=base.copy();proposal.ravel()[tx["ids"]]=False;z=dict(proposed=a.metrics(c["size"],proposal,true),policies={})
            for policy,j in policies.items():
                after=base.copy();after.ravel()[j["ids"]]=False;part=j["partition"];v=a.metrics(c["size"],after,true)
                v.update(confirmed=len(part["confirmed"]),protected=len(part["protected"]),unknown=len(part["unknown"]),confirmed_wrong=int(true.ravel()[part["confirmed"]].sum()),available=part["available"],valid_geometry=part["valid_geometry"],rollback=True,
                    calibration=dict(Counter(x["status"] for x in part["calibration"])),mask_foreground=part["mask_foreground"],rgb_dark_foreground=part["rgb_dark_foreground"],nominal_mask_disagrees=part["nominal_mask_disagrees"],
                    signature=b.obj_digest({x:y for x,y in j.items() if x not in ("parent","sha256")}))
                z["policies"][policy]=v
            row["arms"][k]=z
        rows.append(row)
    args.out.mkdir();t.write_json(args.out/"private-rows.json",rows);print("SCORED",len(rows),"cases",flush=True)

def aggregate(dirs,out):
    rows=[r for d in dirs for r in t.read_json(d/"private-rows.json")]
    groups={"all":rows,"ordinary":[r for r in rows if not r["group"].startswith("source_")],"trusted":[r for r in rows if not(r["corrupt"] or r["fake"]) and r["group"]!="source_B_false_solid"],
        "only_A_wrong":[r for r in rows if r["corrupt"] or r["group"] in ("source_shared_A","source_mixed_rim","source_small_paint")],
        "hidden_shared":[r for r in rows if r["group"] in ("source_shared_AB","source_shared_ABC","source_mask_limit")],
        "anchor_fault":[r for r in rows if r["group"] in ("source_anchor_shift","source_anchor_partial","source_anchor_conflict","source_anchor_lie")]}
    for mode in MODES:groups[mode]=[r for r in rows if r["group"]=="source_"+mode]
    result=dict(schema="ns7-results-v1",protocol=s.PROTOCOL,cases=len(rows),arms={},pairs=[])
    def stat(vals):
        z={k:sum(v.get(k,0) for v in vals) for k in ("target","correct","false","missed","confirmed","protected","unknown","confirmed_wrong","available","valid_geometry","rollback","exact","mask_foreground","rgb_dark_foreground","nominal_mask_disagrees")}
        cal=Counter()
        for v in vals:cal.update(v.get("calibration",{}))
        return z|dict(cases=len(vals),false_cases=sum(v["false"]>0 for v in vals),false_paths=sum(v["path"] and not v["true_path"] for v in vals),true_paths=sum(v["path"] and v["true_path"] for v in vals),edited_cases=sum(v["correct"]+v["false"]>0 for v in vals),calibration=dict(cal))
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
    for k,z in result["arms"].items():print(k,{p:(z["trusted"]["policies"][p]["correct"],z["only_A_wrong"]["policies"][p]["false"],z["hidden_shared"]["policies"][p]["false"]) for p in s.POLICIES},flush=True)

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("generate");g.add_argument("--out",type=Path,required=True);g.add_argument("--seed",type=int,required=True);g.add_argument("--limit",type=int)
    p=sub.add_parser("respond")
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
    x=ap.parse_args()
    with a.registered():
        if x.cmd=="generate":generate(x.out,x.seed,x.limit)
        elif x.cmd=="respond":respond(x.public,x.private,x.request,x.receipt,x.out)
        elif x.cmd=="reviewplan":reviewplan(x.public,x.pred,x.receipt,x.out)
        elif x.cmd=="finish":finish(x)
        elif x.cmd=="score":score(x)
        else:aggregate(x.score,x.out)
if __name__=="__main__":main()
