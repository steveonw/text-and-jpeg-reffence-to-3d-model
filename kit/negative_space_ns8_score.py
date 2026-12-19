"""Post-freeze scoring; verifies every packet and journal before opening truth."""
import argparse,json
from pathlib import Path
import numpy as np
from negative_space_ns8 import digest,packet_digest,model_digest,verify,rollback,visible_ids,independent_review
from negative_space_ns8_cli import read_packet,write_json

def count(z):return int(np.count_nonzero(z))
def score(batch,pred,out,expected_freeze):
    pub=batch/"public";priv=batch/"private";review=batch/"review"
    freeze=json.loads((pred/"freeze.json").read_text());q=dict(freeze);sha=q.pop("sha256")
    if sha!=digest(q) or sha!=expected_freeze:raise ValueError("changed freeze")
    m=json.loads((pub/"manifest.json").read_text())
    if freeze["public_manifest"]!=digest(m):raise ValueError("changed public manifest")
    index={r["id"]:r["packet"] for r in m["items"]}
    if len(index)!=len(m["items"]) or {r["id"] for r in freeze["items"]}!=set(index) or len(freeze["items"])!=len(index):raise ValueError("freeze inventory")
    frozen={}
    for row in freeze["items"]:
        id=row["id"];a=json.loads((pred/f"{id}.json").read_text());p=read_packet(pub/f"{id}.npz")
        if a["id"]!=id or digest(a)!=row["sha256"] or packet_digest(p)!=a["packet"] or a["packet"]!=index[id]:raise ValueError("tampered frozen prediction")
        for j in a["journals"].values():
            g,c=verify(p,j);back=rollback(p,g,c,j)
            if model_digest(*back)!=model_digest(p.grid,p.color):raise ValueError("rollback")
        frozen[id]=a
    # Only now unseal the key.
    key=json.loads((priv/"key.json").read_text())
    if {r["id"] for r in key["items"]}!=set(index) or len(key["items"])!=len(index):raise ValueError("key inventory")
    rows=[]
    for r in key["items"]:
        id=r["id"];p=read_packet(pub/f"{id}.npz");e=read_packet(review/f"{id}.npz")
        with np.load(priv/f"{id}.npz",allow_pickle=False) as z:t=z["truth"];tc=z["color"]
        if model_digest(t,tc)!=r["truth"] or r["packet"]!=packet_digest(p) or r["review"]!=packet_digest(e):raise ValueError("changed scoring key")
        visible=np.zeros(t.size,bool)
        for a in range(3):
            for near in (-1,1):
                q=visible_ids(t,a,near);visible[q[q>=0]]=True
        visible=visible.reshape(t.shape)&p.grid&p.roi&~p.protected
        olderr=float(np.abs(p.color[visible].astype(float)-tc[visible]).mean()) if visible.any() else 0.
        a=frozen[id]
        for arm,j in a["journals"].items():
            g,c=verify(p,j);add=g&~p.grid;rem=p.grid&~g
            rawadd=np.array(j["raw_add"],int);rawrem=np.array(j["raw_remove"],int)
            shared=visible&g
            mae=float(np.abs(c[shared].astype(float)-tc[shared]).mean()) if shared.any() else 0.
            rev=independent_review(p,j,e)
            rows.append(dict(id=id,group=r["group"],arm=arm,mode=j["policy"]["mode"],state=j["state"],guards=j["guards"],
                initial_missing=count(t&~p.grid),initial_extra=count(p.grid&~t),correct_add=count(add&t),wrong_add=count(add&~t),correct_remove=count(rem&~t),wrong_remove=count(rem&t),
                raw_wrong_add=count(~t.ravel()[rawadd]),raw_wrong_remove=count(t.ravel()[rawrem]),remaining_missing=count(t&~g),remaining_extra=count(g&~t),
                protected_delta=count(((g!=p.grid)|(c!=p.color).any(3))&p.protected),outside_scope=count(((g!=p.grid)|(c!=p.color).any(3))&~p.roi),
                changed_paint=len(j["paint"]),visible_color_mae_before=olderr,visible_color_mae_after=mae,
                authorized=j["authorized"],quarantined=j["quarantined_editable_cells"],review=rev))
    groups={}
    for arm in sorted({z["arm"] for z in rows}):
        groups[arm]={}
        for group in sorted({z["group"] for z in rows if z["arm"]==arm}):
            z=[x for x in rows if x["arm"]==arm and x["group"]==group]
            keys=["initial_missing","initial_extra","correct_add","wrong_add","correct_remove","wrong_remove","raw_wrong_add","raw_wrong_remove","remaining_missing","remaining_extra","protected_delta","outside_scope","changed_paint","quarantined"]
            groups[arm][group]=dict(cases=len(z),**{k:sum(x[k] for x in z) for k in keys},rejected=sum(x["state"]=="rejected" for x in z),authorized=sum(x["authorized"] for x in z),
                color_mae_before=float(np.mean([x["visible_color_mae_before"] for x in z])),color_mae_after=float(np.mean([x["visible_color_mae_after"] for x in z])))
    result=dict(schema="ns8-score-v1",frozen_sha=sha,cases=len(index),journals=len(rows),arms=groups,rows=rows,
        limitation="Synthetic known grid and canonical orthographic axes; visible masks and semantic hints deliberately supplied. No real-data or autonomous execution authorization.")
    write_json(out,result);print("scored",len(index),len(rows))
    for arm,g in groups.items():
        print(arm,{k:sum(r[k] for r in g.values()) for k in ["correct_add","wrong_add","correct_remove","wrong_remove","raw_wrong_add","raw_wrong_remove","rejected","authorized","protected_delta","outside_scope"]})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--batch",type=Path,required=True);p.add_argument("--pred",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--expected-freeze",required=True);a=p.parse_args();score(a.batch,a.pred,a.out,a.expected_freeze)
