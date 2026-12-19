"""Known NS6 shared-source controls, simulated diverse review (retrospective).
Same old acquisition rays/frozen candidates; new review channels and anchor
allocation at the same cost. Not an independent fresh blind test.
"""
import argparse
from pathlib import Path
import numpy as np
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns5 as a
import negative_space_ns5_trial as old
import negative_space_ns7 as s
import negative_space_ns7_trial as trial

def run(batch,out):
    if out.exists():raise ValueError("output exists")
    pub=batch/"public";p,arr=old.load_public(pub)
    receipt=lambda n:(batch/(n+".receipt")).read_text().strip()
    f,stored=old.frozen_basic(pub,batch/"pred",receipt("freeze"))
    h,chain=old.histories(pub,p,arr,[batch/"request1.json",batch/"request2.json"],[batch/"reply1.json",batch/"reply2.json"],[receipt("request1"),receipt("request2")])
    if f["chain"]!=chain or stored!=old.predictions(p,arr,h):raise ValueError("historical acquisition replay differs")
    key=old.load_private(pub,batch/"private",p)
    selected=[c for c in p["cases"] if key[c["id"]].get("review_common")]
    if len(selected)!=1:raise ValueError("historical shared control inventory")
    out.mkdir();records={};private={}
    for c in selected:
        i=c["id"];q=key[i];o=old.obs(arr,c);meta={ch:dict(lineage=ch,modality="range") for ch in s.CHANNELS}
        q=dict(q,review_sources={ch:dict(h=q["fake"] if ch=="A" else q["h"],u=0,d=0,anchor="exact",range_margin=0,missing=False) for ch in s.CHANNELS})
        private[i]=q;records[i]={};cache={}
        for quota in a.QUOTAS:
            for arm in a.ARMS:
                k=f"{arm}-{quota}";tx=stored[i][k];plans=s.plans(c["size"],tx,quota,c["review_legal"]);schedules={}
                for schedule,pair in s.SCHEDULES.items():
                    schedules[schedule]=[dict(channel=ch,view=x["view"],anchors=[trial.anchor(q["review_sources"][ch],j) for j in (0,1)],
                        geometry=[trial.geometry_read(c,q,ch,"range",x["view"],px,cache) for px in x["pixels"]]) for x,ch in zip(plans,pair)]
                journals={}
                for policy,(schedule,_,_) in s.POLICIES.items():
                    after,j=s.apply(c["size"],o,h[(i,arm,quota)],tx,quota,schedules[schedule],meta,policy);s.rollback(after,j);journals[policy]=j
                records[i][k]=dict(plans=plans,replies=schedules,journals=journals,channels=meta)
    t.write_json(out/"replay.json",records)
    t.write_json(out/"freeze.json",dict(schema="ns7-retrospective-v1",historical_freeze=receipt("freeze"),replay=m.digest(out/"replay.json"),code=trial.hashes()))
    # Retrospective selection and known oracle already had private keys; no
    # blindness claim. Freeze the results before tabulating hidden scores.
    oldrows={r["id"]:r for r in t.read_json(batch/"score/private-rows.json")};rows=[]
    for c in selected:
        i=c["id"];q=private[i];true,_=old.truth(c,q);z=dict(id=i,arms={})
        for k,record in records[i].items():
            metrics={}
            for policy,j in record["journals"].items():
                after=a.prior(c["size"]);after.ravel()[j["ids"]]=False;metrics[policy]=a.metrics(c["size"],after,true)
            z["arms"][k]=dict(ns6_cover=oldrows[i]["arms"][k]["policies"]["cover_robust"],ns7=metrics)
        rows.append(z)
    t.write_json(out/"rows.json",rows);print("Replayed known shared control",m.digest(out/"freeze.json"),flush=True)

def aggregate(paths,out):
    rows=[r for p in paths for r in t.read_json(p/"rows.json")];z=dict(cases=len(rows),scope="known NS6 common-source controls, same frozen acquisition, new simulated source/anchor review, not blind",arms={})
    for k in rows[0]["arms"]:
        v=[r["arms"][k] for r in rows]
        z["arms"][k]=dict(ns6_cover={x:sum(r["ns6_cover"][x] for r in v) for x in ("correct","false")},ns7={pol:{x:sum(r["ns7"][pol][x] for r in v) for x in ("correct","false")} for pol in s.POLICIES})
    t.write_json(out,z);print(z,flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("run");p.add_argument("--batch",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("aggregate");p.add_argument("--score",type=Path,action="append",required=True);p.add_argument("--out",type=Path,required=True)
    x=ap.parse_args()
    with a.registered():
        if x.cmd=="run":run(x.batch,x.out)
        else:aggregate(x.score,x.out)
