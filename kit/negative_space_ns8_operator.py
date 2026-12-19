"""Predict from public packets only. Never opens the withheld scoring key or review data."""
import argparse,json
from pathlib import Path
from negative_space_ns8 import inspect,propose,packet_digest,digest,verify
from negative_space_ns8_cli import read_packet,write_json

def choose(p):
    info=inspect(p);rows=info["axes"];missing=sum(r["missing"] for r in rows);excess=sum(r["excess"] for r in rows)
    sem=sum(r["semantic"] for r in rows)
    if missing and not excess and sem>=2:return "semantic_add"
    if missing or excess:return "reconcile"
    return "paint"

def predict(public,out):
    out.mkdir(parents=True,exist_ok=False);m=json.loads((public/"manifest.json").read_text());items=[]
    for rec in m["items"]:
        id=rec["id"];p=read_packet(public/f"{id}.npz")
        if packet_digest(p)!=rec["packet"]:raise ValueError("changed public packet")
        selected=choose(p);arms={"strict":("reconcile",0),"expanded":("reconcile",1),"paint":("paint",0),"selected":(selected,0)}
        if sum(x["semantic"] for x in inspect(p)["axes"])>=2:arms["semantic"]=("semantic_add",0)
        jmap={}
        for name,(mode,margin) in arms.items():
            _,_,j=propose(p,mode,margin);verify(p,j);jmap[name]=j
        row=dict(id=id,packet=rec["packet"],selected_mode=selected,journals=jmap)
        write_json(out/f"{id}.json",row);items.append(dict(id=id,sha256=digest(row)))
    freeze=dict(schema="ns8-frozen-batch-v1",public_manifest=digest(m),items=items);freeze["sha256"]=digest(freeze)
    write_json(out/"freeze.json",freeze);print("frozen",len(items),"packets",sum(len(json.loads((out/f"{r['id']}.json").read_text())["journals"]) for r in items),"journals",freeze["sha256"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--public",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();predict(a.public,a.out)
