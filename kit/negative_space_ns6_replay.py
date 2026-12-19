"""Retrospective replay of archived NS5 review samples; no new observations."""
import argparse
from pathlib import Path
import numpy as np
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns5 as a
import negative_space_ns5_trial as old
import negative_space_ns6 as s

def run(batch,out):
    if out.exists():raise ValueError("output exists")
    pub=batch/"public";pred=batch/"pred";p,arr=old.load_public(pub)
    receipt=lambda name:(batch/(name+".receipt")).read_text().strip()
    f,stored=old.frozen_basic(pub,pred,receipt("freeze"))
    h,chain=old.histories(pub,p,arr,[batch/"request1.json",batch/"request2.json"],[batch/"reply1.json",batch/"reply2.json"],[receipt("request1"),receipt("request2")])
    if f["chain"]!=chain or stored!=old.predictions(p,arr,h):raise ValueError("prior freeze mismatch")
    rv=old.validate_req(pub,p,batch/"review-request.json",receipt("review"),True)
    if rv!=old.review_record(pub,p,stored,receipt("freeze")):raise ValueError("review plan mismatch")
    rr=old.validate_reply(p,rv,receipt("review"),batch/"review-reply.json",True)
    journals={}
    for c in p["cases"]:
        i=c["id"];o=old.obs(arr,c);journals[i]={}
        for q in a.QUOTAS:
            for arm in a.ARMS:
                k=f"{arm}-{q}";tx=stored[i][k];reads=[dict(r,offset=0) for r in rr[(i,arm,q)]]
                journals[i][k]={}
                for pol in ("whole","select_robust"):
                    after,j=s.apply(c["size"],o,h[(i,arm,q)],tx,reads,q,pol)
                    s.rollback(after,j);journals[i][k][pol]=j
    out.mkdir();t.write_json(out/"journals.json",journals)
    # Only now open the prior answer. This is retrospective (prior results
    # already known), not a fresh blind trial.
    key=old.load_private(pub,batch/"private",p)
    prior={r["id"]:r for r in t.read_json(batch/"score/private-rows.json")};rows=[]
    for c in p["cases"]:
        i=c["id"];true,_=old.truth(c,key[i]);z=dict(group=key[i]["group"],id=i,arms={})
        for k,pols in journals[i].items():
            z["arms"][k]={}
            for pol,j in pols.items():
                after=a.prior(c["size"]);after.ravel()[j["ids"]]=False;v=a.metrics(c["size"],after,true)
                if pol=="whole" and v!=prior[i]["arms"][k]["final"]:raise ValueError("NS5 baseline does not match")
                z["arms"][k][pol]=v
        rows.append(z)
    t.write_json(out/"rows.json",rows);print("Historical replay:",len(rows),"cases, journal hash",m.digest(out/"journals.json"),flush=True)
def aggregate(paths,out):
    rows=[r for d in paths for r in t.read_json(d/"rows.json")];z=dict(cases=len(rows),arms={})
    for k in rows[0]["arms"]:
        z["arms"][k]={}
        for pol in ("whole","select_robust"):
            v=[r["arms"][k][pol] for r in rows];z["arms"][k][pol]=dict(correct=sum(x["correct"] for x in v),false=sum(x["false"] for x in v),false_cases=sum(x["false"]>0 for x in v),true_paths=sum(x["path"] and x["true_path"] for x in v))
    t.write_json(out,z);print(z,flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("run");p.add_argument("--batch",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("aggregate");p.add_argument("--score",type=Path,action="append",required=True);p.add_argument("--out",type=Path,required=True)
    x=ap.parse_args()
    with a.registered():
        if x.cmd=="run":run(x.batch,x.out)
        else:aggregate(x.score,x.out)
