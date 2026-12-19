"""Agent-facing NS8 CLI: inspect / propose / verify / preview / rollback / review.

Input is a portable NPZ with canonical arrays and a JSON manifest. No command
changes its input model, grants authorization, or overwrites an existing path.
Preview files are explicitly unapproved candidates, not production models.
"""
import argparse,json
from pathlib import Path
import numpy as np
from negative_space_ns8 import (Packet,View,SCHEMA,MODES,canonical,validate,
    packet_digest,inspect,propose,verify,rollback,independent_review,model_digest)

def write_json(path,z):
    with Path(path).open("x",encoding="utf8") as f:f.write(canonical(z)+"\n")

def write_packet(path,p):
    validate(p);arrays={"grid":p.grid,"color":p.color,"roi":p.roi,"protected":p.protected};meta=[]
    for i,v in enumerate(p.views):
        m=dict(id=v.id,family=v.family,axis=v.axis,near=v.near,modality=v.modality,rgb=v.rgb is not None,semantic=v.semantic is not None)
        meta.append(m);arrays[f"labels{i}"]=v.labels
        if v.rgb is not None:arrays[f"rgb{i}"]=v.rgb
        if v.semantic is not None:arrays[f"semantic{i}"]=v.semantic
    arrays["manifest"]=np.array(canonical(dict(schema=SCHEMA,views=meta)))
    with Path(path).open("xb") as f:np.savez_compressed(f,**arrays)

def read_packet(path):
    with np.load(path,allow_pickle=False) as z:
        if "manifest" not in z or z["manifest"].shape!=():raise ValueError("manifest")
        m=json.loads(str(z["manifest"]))
        if set(m)!={"schema","views"} or m["schema"]!=SCHEMA or not isinstance(m["views"],list) or not 1<=len(m["views"])<=32:raise ValueError("manifest schema")
        expected={"manifest","grid","color","roi","protected"};views=[]
        for i,v in enumerate(m["views"]):
            if set(v)!={"id","family","axis","near","modality","rgb","semantic"} or type(v["rgb"])!=bool or type(v["semantic"])!=bool:raise ValueError("view manifest")
            l=f"labels{i}";expected.add(l);rgb=sem=None
            if v["rgb"]:r=f"rgb{i}";expected.add(r);rgb=z[r]
            if v["semantic"]:s=f"semantic{i}";expected.add(s);sem=z[s]
            views.append(View(v["id"],v["family"],v["axis"],v["near"],v["modality"],z[l],rgb,sem))
        if set(z.files)!=expected:raise ValueError("unexpected packet arrays")
        return validate(Packet(z["grid"],z["color"],z["roi"],z["protected"],tuple(views)))

def write_preview(path,g,c,j,kind="proposal-preview"):
    # Keep a status marker with the arrays; not a Packet or authorized model.
    with Path(path).open("xb") as f:np.savez_compressed(f,grid=g,color=c,manifest=np.array(canonical(dict(schema="ns8-preview-v1",status=kind,authorized=False,journal=j["sha256"],model=model_digest(g,c)))))

def read_preview(path,j):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={"grid","color","manifest"}:raise ValueError("preview keys")
        m=json.loads(str(z["manifest"]));g=z["grid"];c=z["color"]
        if m!={"schema":"ns8-preview-v1","status":"proposal-preview","authorized":False,"journal":j["sha256"],"model":model_digest(g,c)}:raise ValueError("changed preview metadata")
        return g,c

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for command in ("inspect","propose","verify","preview","rollback","review"):
        a=sub.add_parser(command);a.add_argument("--packet",type=Path,required=True)
        if command in ("propose","inspect","preview","rollback","review"):a.add_argument("--out",type=Path,required=True)
        if command in ("verify","preview","rollback","review"):a.add_argument("--journal",type=Path,required=True)
        if command=="propose":a.add_argument("--mode",choices=MODES,required=True);a.add_argument("--margin",type=int,default=0)
        if command=="rollback":a.add_argument("--preview",type=Path,required=True)
        if command=="review":a.add_argument("--external-packet",type=Path,required=True)
    a=p.parse_args(argv);q=read_packet(a.packet)
    if a.command=="inspect":write_json(a.out,inspect(q));return
    if a.command=="propose":_,_,j=propose(q,a.mode,a.margin);write_json(a.out,j);return
    j=json.loads(a.journal.read_text());g,c=verify(q,j)
    if a.command=="verify":print(canonical(dict(verified=True,authorized=False,journal=j["sha256"],result=j["result"])));return
    if a.command=="preview":write_preview(a.out,g,c,j);return
    if a.command=="rollback":g,c=read_preview(a.preview,j);g,c=rollback(q,g,c,j);write_preview(a.out,g,c,j,"rolled-back-preview");return
    write_json(a.out,independent_review(q,j,read_packet(a.external_packet)))
if __name__=="__main__":main()
