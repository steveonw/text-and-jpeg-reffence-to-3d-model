"""NS.3 prespecified extra acquisition audit, after brush freeze.

The two new near-axis synthetic observations are separate from both the training
and first holdout. Veto-only: never adds cells, changes strokes or refits a shape.
An available ray through a delta is insufficient; the stricter review demands
that EVERY proposed removal be witnessed empty in the independent review union.
Even this assumes the review masks and registration are trustworthy.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import json
import numpy as np
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns3_trial as trial

VIEWS={"ns3_top_offset":(.12,1.,-.17),"ns3_bottom_offset":(-.16,-1.,.11)}
PROTOCOL=dict(schema="ns3-review-v1",views=VIEWS,arms=("extra-mask-veto","extra-ray-required"),
              decision="review only original holdout-passed transactions; never restore vetoed, rerank, split, or add cells",
              masks="synthetic accurate review acquisition; unavailable stays unavailable; no test on corrupt extra views")

@contextmanager
def extra_views():
    # No mutation of NS.2 protocol or its original view dictionary.
    old=m.VIEWS
    m.VIEWS=dict(old,**VIEWS)
    try:yield
    finally:
        m.VIEWS=old;m.camera.cache_clear()

def acquire(pub,priv,pred,receipt,out):
    if out.exists():raise ValueError("review output exists")
    trial.validate(pub,pred,receipt)  # freeze before private key is accessed
    p,_=trial.load_public(pub)
    key=t.read_json(priv/"truth.json")
    if key["packet_sha256"]!=m.digest(pub/"packet.json") or key["holdout_sha256"]!=m.digest(priv/"holdout.npz"):
        raise ValueError("private provenance changed")
    meta={r["id"]:r for r in p["cases"]};arrays={}
    with extra_views():
        for r in key["cases"]:
            name=r["id"];c=meta[name]
            occ,inner=trial.true_geometry(m.Hypothesis(**r["hypothesis"]),c["handle"],r["variant"],r["custom"])
            f=m.render_geometry(occ,inner,c["rig"],tuple(VIEWS))
            arrays[name+"_mask"]=f.mask;arrays[name+"_available"]=np.full_like(f.mask,not r["hold_unavailable"])
    out.mkdir();np.savez_compressed(out/"review.npz",**arrays)
    t.write_json(out/"review.json",dict(schema="ns3-review-v1",protocol=b.obj_digest(PROTOCOL),
                packet=m.digest(pub/"packet.json"),truth=m.digest(priv/"truth.json"),
                receipt=receipt,arrays=m.digest(out/"review.npz"),code=m.digest(Path(__file__))))
    print("Extra review acquired",len(meta),"cases; two new views, masks only.")

def review(pub,priv,pred,score,receipt,acq,out):
    if out.exists():raise ValueError("review score exists")
    frozen=trial.validate(pub,pred,receipt);p,arr=trial.load_public(pub)
    key=t.read_json(priv/"truth.json");manifest=t.read_json(acq/"review.json")
    expect=dict(schema="ns3-review-v1",protocol=b.obj_digest(PROTOCOL),packet=m.digest(pub/"packet.json"),
                truth=m.digest(priv/"truth.json"),receipt=receipt,arrays=m.digest(acq/"review.npz"),code=m.digest(Path(__file__)))
    if manifest!=expect:raise ValueError("review packet changed")
    if key["holdout_sha256"]!=m.digest(priv/"holdout.npz"):raise ValueError("holdout changed")
    score_rows={r["id"]:r for r in t.read_json(score/"private-rows.json")}
    meta={r["id"]:r for r in p["cases"]};additional=np.load(acq/"review.npz",allow_pickle=False)
    hold=np.load(priv/"holdout.npz",allow_pickle=False)
    if set(additional.files)!={i+s for i in meta for s in ("_mask","_available")}:raise ValueError("review array inventory")
    rows=[]
    with extra_views():
        for q in key["cases"]:
            i=q["id"];c=meta[i];o=t._obs(arr,c);he=t._obs(hold,c,q["holdout_views"])
            mask=additional[i+"_mask"];avail=additional[i+"_available"]
            review_obs=m.Observation(np.zeros(mask.shape+(3,),np.uint8),mask,avail,tuple(VIEWS),c["rig"],c["handle"])
            base=b.base_grid(o.handle)
            true,_=trial.true_geometry(m.Hypothesis(**q["hypothesis"]),o.handle,q["variant"],q["custom"])
            pr=frozen[i];row=dict(id=i,group=q["group"],corruption=q["corrupt"],inconsistent=q["inconsistent"],arms={})
            for arm in b.ARMS:
                tx=pr["transactions"][arm]
                after=b.replay(base,o,tx,pr["shape"])
                initial=b.holdout_gate(base,after,he)
                if initial!=score_rows[i]["arms"][arm]["holdout"]:raise ValueError("original review mismatch")
                old=after if initial in ("accepted","no_edit") else b.rollback(after,tx)
                verdict=b.holdout_gate(base,old,review_obs)
                first=old if verdict in ("accepted","no_edit") else base.copy()
                delta=base&~first;unwitnessed=int((delta&~m.observed_empty(review_obs)).sum())
                strict=first if not unwitnessed else base.copy()
                if (base&~first&old).any() or (base&~strict&first).any():raise ValueError("review promoted edit")
                row["arms"][arm]=dict(initial=initial,extra_verdict=verdict,unwitnessed_extra=unwitnessed,
                    mask=b.metrics(base,first,true,o),strict=b.metrics(base,strict,true,o))
            rows.append(row)
    out.mkdir();t.write_json(out/"private-rows.json",rows)

def aggregate(score_dirs,output):
    rows=[r for d in score_dirs for r in t.read_json(d/"private-rows.json") if not r["inconsistent"]]
    subsets={"clean":[r for r in rows if not r["corruption"]],"corrupted":[r for r in rows if r["corruption"]]}
    result=dict(protocol=PROTOCOL,arms={})
    for arm in b.ARMS:
        result["arms"][arm]={}
        for phase in ("mask","strict"):
            result["arms"][arm][phase]={}
            for name,data in subsets.items():
                gs=[r["arms"][arm][phase] for r in data]
                result["arms"][arm][phase][name]=dict(cases=len(gs),affected=sum(g["removed"]>0 for g in gs),
                    true_removed=sum(g["correct"] for g in gs),false_removed=sum(g["false"] for g in gs),
                    cases_with_false=sum(g["false"]>0 for g in gs),false_paths=sum(g["path"] and not g["true_path"] for g in gs),
                    target=sum(g["target"] for g in gs),missed=sum(g["missed"] for g in gs),
                    exact=sum(g["exact"] for g in gs),mean_iou=float(np.mean([g["iou"] for g in gs])))
        result["arms"][arm]["extra_verdict"]=dict(Counter(r["arms"][arm]["extra_verdict"] for r in rows))
        result["arms"][arm]["strict_additional_vetoes"]=sum(r["arms"][arm]["unwitnessed_extra"]>0 for r in rows)
    t.write_json(output,result);print(json.dumps(result,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="cmd",required=True)
    for cmd in ("acquire","review"):
        q=sub.add_parser(cmd)
        for opt in ("public","private","pred","out"):q.add_argument("--"+opt,type=Path,required=True)
        q.add_argument("--receipt",required=True)
        if cmd=="review":
            q.add_argument("--score",type=Path,required=True);q.add_argument("--acq",type=Path,required=True)
    q=sub.add_parser("aggregate");q.add_argument("--score",type=Path,action="append",required=True);q.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.cmd=="acquire":acquire(a.public,a.private,a.pred,a.receipt,a.out)
    elif a.cmd=="review":review(a.public,a.private,a.pred,a.score,a.receipt,a.acq,a.out)
    else:aggregate(a.score,a.out)
