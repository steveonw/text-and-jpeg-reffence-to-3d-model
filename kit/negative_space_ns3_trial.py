"""Fresh NS.3 controlled trials with corruption stress and private scoring.

Fit receives only public observations, freeze before score. Held-out data
vetoes transactions, not shape selection, edit priority or geometry authority.
"""
import argparse
from collections import defaultdict, Counter
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import negative_space as ns1
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b

# Bottom is a near-axial but NOT exact opposite view. Preserve distinct holdout.
TRAIN=("top","bottom","east","side_z")
HOLD=("north","new_diag","new_west")
FIXTURE_PROTOCOL=dict(base_ns2_cases=25,train=TRAIN,holdout=HOLD,
    added=["tapered_pocket","sloped_pocket","asymmetric_pocket","tapered_through",
           "taper_asymmetric_through","single_corrupt_mask","joint_corrupt_acquisition",
           "unavailable_holdout","occluded_corruption"],
    geometry="off-grid radii and angles; varied lighting rigs/albedo/noise; small alternatives, no real photos",
    corruption="wrong top-only photo/mask, coherently wrong multi-view photo/masks, unavailable holdout and side-only holdout",
    shape_selection="NS2 class winner; fixed optional five rim/floor variants need margin, no unknown promotion")

def freeze_protocol():return dict(brush=b.PROTOCOL,fixture=FIXTURE_PROTOCOL)

def code_hashes():
    return {Path(x.__file__).name:m.digest(Path(x.__file__)) for x in (ns1,m,t,b)}|{Path(__file__).name:m.digest(Path(__file__))}

def new_cases(seed):
    rows,rng=t.cases(seed)
    # The 25 NS2-style cases are regenerated from fresh seeds. All informative
    # multi-view cases now get a second near-axial ray direction.
    for c in rows:
        if c["train"]==t.TRAIN:c["train"],c["holdout"]=TRAIN,HOLD
        c["variant"]="straight";c["corrupt"]=None;c["hold_unavailable"]=False
    for kind,variant,depth,rig in (
        ("pocket","taper",8,"light_a"),("pocket","slope",6,"light_b"),
        ("pocket","asymmetric",5,"light_a"),("through","taper",10,"light_b"),
        ("through","taper_asymmetric",10,"light_a")):
        c=t.make_case(rng,kind,"offgrid",rig,train=TRAIN,holdout=HOLD,depth=depth,
                      group="new_shape",noise=2,handle=kind=="pocket" and variant=="slope")
        c.update(variant=variant,corrupt=None,hold_unavailable=False);rows.append(c)
    for corrupt,train,hold,unavailable in (
        ("top",TRAIN,HOLD,False),("all",TRAIN,HOLD,False),
        ("all",TRAIN,HOLD,True),("all",TRAIN,("side_x",),False)):
        # Deliberately misleading train acquisition: a solid painted patch with
        # a photo/mask from a through-hole substituted for selected cameras.
        c=t.make_case(rng,"paint","circle","light_a",train=train,holdout=hold,
                      depth=0,group="mask_corruption",noise=1)
        c.update(variant="straight",corrupt=corrupt,hold_unavailable=unavailable)
        rows.append(c)
    rng.shuffle(rows)
    return rows,rng

def true_geometry(h,handle,variant,custom):
    if custom:return t.custom_geometry(h,handle,custom)
    return b.variant_geometry(h,handle,variant)

def generate(out,seed):
    if out.exists():raise ValueError("fixture output already exists")
    pub=out/"public";priv=out/"private";pub.mkdir(parents=True);priv.mkdir()
    cases,rng=new_cases(seed);meta=[];truth=[];train={};hold={}
    for c in cases:
        name=f"n{int(rng.integers(0,2**56)):014x}";h=c["h"]
        occ,inner=true_geometry(h,c["handle"],c["variant"],c["custom"])
        wrong=None
        if c["corrupt"] or c["inconsistent"]:
            wrong=m.geometry(m.Hypothesis("through",h.radius,h.stretch,h.angle,m.THICKNESS),c["handle"])
        for split,arrays,views in (("train",train,c["train"]),("holdout",hold,c["holdout"])):
            f=m.render_geometry(occ,inner,c["rig"],views)
            rgb=m.rgb_image(f,c["albedo"],c["background"]);mask=f.mask.copy()
            if (split=="train" and c["corrupt"]) or (split=="holdout" and c["inconsistent"]):
                wrong_f=m.render_geometry(*wrong,c["rig"],views)
                wrong_rgb=m.rgb_image(wrong_f,c["albedo"],c["background"])
                for i,v in enumerate(views):
                    if split=="holdout" or c["corrupt"]=="all" or v=="top":
                        rgb[i]=wrong_rgb[i];mask[i]=wrong_f.mask[i]
            if c["noise"]:
                rgb=np.clip(rgb.astype(np.int16)+rng.integers(-c["noise"],c["noise"]+1,rgb.shape),0,255).astype(np.uint8)
            avail=np.ones_like(mask)
            if (split=="train" and c["unavailable"]) or (split=="holdout" and c["hold_unavailable"]):avail[:]=False
            arrays[name+"_rgb"]=rgb;arrays[name+"_mask"]=mask;arrays[name+"_available"]=avail
        meta.append(dict(id=name,views=c["train"],rig=c["rig"],handle=c["handle"]))
        truth.append(dict(id=name,hypothesis=asdict(h),variant=c["variant"],holdout_views=c["holdout"],
                          group=c["group"],custom=c["custom"],inconsistent=c["inconsistent"],
                          corrupt=c["corrupt"],hold_unavailable=c["hold_unavailable"],
                          albedo=c["albedo"].tolist(),background=c["background"].tolist(),noise=c["noise"]))
    np.savez_compressed(pub/"observations.npz",**train);np.savez_compressed(priv/"holdout.npz",**hold)
    t.write_json(pub/"packet.json",dict(schema="ns3-public-v1",protocol_sha256=b.obj_digest(freeze_protocol()),
             cases=meta,observations_sha256=m.digest(pub/"observations.npz")))
    t.write_json(priv/"truth.json",dict(schema="ns3-private-v1",seed=seed,cases=truth,
             packet_sha256=m.digest(pub/"packet.json"),holdout_sha256=m.digest(priv/"holdout.npz")))
    print(f"Generated {len(meta)} cases; public and private split.",flush=True)

def load_public(pub):
    p=t.read_json(pub/"packet.json")
    if p.get("schema")!="ns3-public-v1" or p["protocol_sha256"]!=b.obj_digest(freeze_protocol()) or p["observations_sha256"]!=m.digest(pub/"observations.npz"):
        raise ValueError("public packet/protocol mismatch")
    ids=t._ids(p["cases"]);arr=np.load(pub/"observations.npz",allow_pickle=False)
    if set(arr.files)!={i+s for i in ids for s in ("_rgb","_mask","_available")}:
        raise ValueError("unexpected public arrays")
    for c in p["cases"]:
        if set(c)!={"id","views","rig","handle"}:raise ValueError("unexpected case metadata")
    return p,arr

def fit(public_dirs,output_dirs):
    """Batch all public packets in the same grouped candidate loop, then freeze
    each independently. Never opens truth or heldout directories."""
    if len(public_dirs)!=len(output_dirs) or any(p.exists() for p in output_dirs):
        raise ValueError("invalid output directories")
    groups=defaultdict(list);results=[{} for _ in public_dirs]
    for i,pub in enumerate(public_dirs):
        p,arr=load_public(pub)
        for c in p["cases"]:
            o=t._obs(arr,c);groups[(o.handle,o.rig,o.views)].append((i,c["id"],o))
    for key,items in groups.items():
        print("Fit group",len(items),key,flush=True)
        predictions=m.fit_group((o for _,_,o in items),arm="full")
        for (i,name,o),pred in zip(items,predictions):
            shape=b.choose_shape(pred,o)
            prior=b.base_grid(o.handle)
            tx={arm:b.propose(prior,o,arm,shape)[1] for arm in b.ARMS}
            results[i][name]=dict(source=m.signature(o),shape=shape,class_prediction=pred,transactions=tx)
    for pub,out,res in zip(public_dirs,output_dirs,results):
        out.mkdir(parents=True)
        t.write_json(out/"predictions.json",dict(schema="ns3-frozen-v1",cases=res))
        t.write_json(out/"freeze.json",dict(schema="ns3-receipt-v1",packet=m.digest(pub/"packet.json"),
              arrays=m.digest(pub/"observations.npz"),predictions=m.digest(out/"predictions.json"),
              code=code_hashes(),protocol=b.obj_digest(freeze_protocol())))
        print("FREEZE_SHA256",str(out),m.digest(out/"freeze.json"),flush=True)

def validate(pub,pred,receipt):
    if m.digest(pred/"freeze.json")!=receipt:raise ValueError("freeze receipt changed")
    f=t.read_json(pred/"freeze.json")
    expect=dict(schema="ns3-receipt-v1",packet=m.digest(pub/"packet.json"),arrays=m.digest(pub/"observations.npz"),
                predictions=m.digest(pred/"predictions.json"),code=code_hashes(),protocol=b.obj_digest(freeze_protocol()))
    if f!=expect:raise ValueError("source, inputs, code or predictions changed after freeze")
    p=t.read_json(pred/"predictions.json")
    if p["schema"]!="ns3-frozen-v1":raise ValueError("prediction schema mismatch")
    return p["cases"]

def score(pub,priv,pred,out,receipt):
    if out.exists():raise ValueError("score output already exists")
    # Receipt verification precedes private access.
    frozen=validate(pub,pred,receipt);p,arr=load_public(pub)
    key=t.read_json(priv/"truth.json")
    if key["schema"]!="ns3-private-v1" or key["packet_sha256"]!=m.digest(pub/"packet.json") or key["holdout_sha256"]!=m.digest(priv/"holdout.npz"):
        raise ValueError("private files changed")
    ids=t._ids(key["cases"])
    if set(ids)!=set(frozen) or set(ids)!=set(t._ids(p["cases"])):raise ValueError("ID mismatch")
    hold=np.load(priv/"holdout.npz",allow_pickle=False)
    if set(hold.files)!={i+s for i in ids for s in ("_rgb","_mask","_available")}:raise ValueError("unexpected holdout arrays")
    meta={c["id"]:c for c in p["cases"]};rows=[]
    for q in key["cases"]:
        name=q["id"];c=meta[name];pr=frozen[name];o=t._obs(arr,c)
        he=t._obs(hold,c,q["holdout_views"])
        if set(o.views)&set(he.views):raise ValueError("overlap")
        if pr["source"]!=m.signature(o) or set(pr["transactions"])!=set(b.ARMS):raise ValueError("changed input or arms")
        base=b.base_grid(o.handle)
        true,_=true_geometry(m.Hypothesis(**q["hypothesis"]),o.handle,q["variant"],q["custom"])
        shape=pr["shape"]
        if shape is not None:
            h=m.Hypothesis(**shape["hypothesis"])
            straight,_=m.geometry(h,o.handle)
            raw,_=b.variant_geometry(h,o.handle,shape["variant"])
        else:raw=straight=base
        row=dict(id=name,group=q["group"],kind=q["hypothesis"]["kind"],variant=q["variant"],
                 corruption=q["corrupt"],unavailable_holdout=q["hold_unavailable"],inconsistent=q["inconsistent"],
                 signature=pr["source"],predicted_class=pr["class_prediction"]["decision"],
                 selected_variant=shape["variant"] if shape else None,
                 raw_hypothesis=b.metrics(base,raw,true,o),raw_straight=b.metrics(base,straight,true,o),arms={})
        for arm in b.ARMS:
            tx=pr["transactions"][arm]
            candidate=b.replay(base,o,tx,shape)
            exact_rollback=np.array_equal(b.rollback(candidate,tx),base)
            if not exact_rollback:raise ValueError("rollback failure")
            verdict=b.holdout_gate(base,candidate,he)
            final=candidate if verdict in ("accepted","no_edit") else b.rollback(candidate,tx)
            # The holdout can only veto; it cannot supply new edits or split a rejected transaction.
            if (base&~final&candidate).any():raise ValueError("holdout granted geometry")
            row["arms"][arm]=dict(train=b.metrics(base,candidate,true,o),final=b.metrics(base,final,true,o),
                holdout=verdict,rollback=exact_rollback,stroke_count=len(tx["strokes"]),
                accepted_strokes=sum(s["accepted"] for s in tx["strokes"]),
                rejected_reasons=dict(Counter(reason for s in tx["strokes"] for reason in s["reasons"])),
                unsupported_train=int((base&~candidate&(b.support_counts(o)==0)).sum()),
                shadow_preview=len(tx["hypothesis_only_preview"]),allowed=tx["allowed"],
                remaining=tx["unresolved"],limit_hit=tx["limit_hit"])
        rows.append(row)
    out.mkdir();t.write_json(out/"private-rows.json",rows)
    print("Scored",len(rows),"cases; all transactions replayed and rollback exact.",flush=True)

def aggregate(score_dirs,pred_dirs,output):
    if len(score_dirs)!=len(pred_dirs):raise ValueError("batch inventory mismatch")
    rows=[];duplicates=[]
    for s,p in zip(score_dirs,pred_dirs):
        batch=t.read_json(s/"private-rows.json");rows.extend(batch)
        pr=t.read_json(p/"predictions.json")["cases"]
        groups=defaultdict(list)
        for r in batch:groups[r["signature"]].append(r)
        for g in groups.values():
            if len(g)>1:
                duplicates.append(dict(size=len(g),identical=all(pr[r["id"]]==pr[g[0]["id"]] for r in g),
                                       all_no_edits=all(not r["arms"][a]["final"]["removed"] for r in g for a in b.ARMS)))
    # Deliberately inconsistent holdout separate from comparable geometry.
    valid=[r for r in rows if not r["inconsistent"]]
    clean=[r for r in valid if not r["corruption"]]
    corrupt=[r for r in valid if r["corruption"]]
    def stats(data,arm,phase):
        q=[r["arms"][arm][phase] if arm in b.ARMS else r[arm] for r in data]
        return dict(cases=len(q),affected=sum(g["removed"]>0 for g in q),removed=sum(g["removed"] for g in q),
                    true_removed=sum(g["correct"] for g in q),false_removed=sum(g["false"] for g in q),
                    cases_with_false=sum(g["false"]>0 for g in q),missed=sum(g["missed"] for g in q),
                    target=sum(g["target"] for g in q),exact=sum(g["exact"] for g in q),
                    mean_iou=float(np.mean([g["iou"] for g in q])) if q else None,
                    false_paths=sum(g["path"] and not g["true_path"] for g in q),
                    true_paths=sum(g["path"] and g["true_path"] for g in q),
                    new_train_loss=sum(g["new_train_loss"] for g in q))
    subsets={"clean":clean,"corrupted":corrupt,"new_shapes":[r for r in clean if r["group"]=="new_shape"],
             "all_consistent_truth":valid}
    arms={}
    for arm in b.ARMS:
        arms[arm]=dict(train={k:stats(v,arm,"train") for k,v in subsets.items()},
                       final={k:stats(v,arm,"final") for k,v in subsets.items()},
                       holdout=dict(Counter(r["arms"][arm]["holdout"] for r in rows)),
                       rejected_reasons=dict(sum((Counter(r["arms"][arm]["rejected_reasons"]) for r in rows),Counter())),
                       exact_rollbacks=sum(r["arms"][arm]["rollback"] for r in rows),
                       unsupported_train=sum(r["arms"][arm]["unsupported_train"] for r in rows),
                       max_strokes=max(r["arms"][arm]["stroke_count"] for r in rows),
                       limit_hits=sum(r["arms"][arm]["limit_hit"] for r in rows),
                       all_rows=len(rows))
    raw={key:{k:stats(v,key,"train") for k,v in subsets.items()} for key in ("raw_hypothesis","raw_straight")}
    report=dict(schema="ns3-public-aggregate-v1",protocol=freeze_protocol(),batches=len(score_dirs),total_cases=len(rows),
                clean_cases=len(clean),corrupted_cases=len(corrupt),inconsistent_cases=len(rows)-len(valid),
                duplicate_groups=duplicates,selected_variants=dict(Counter(r["selected_variant"] or "unknown" for r in rows)),
                raw=raw,arms=arms,temporary_transactions_only=True)
    t.write_json(output,report)
    print(json.dumps({"total":len(rows),"clean":len(clean),"corrupt":len(corrupt),
                     "variants":report["selected_variants"],"arms":{a:{"clean":arms[a]["final"]["clean"],"corrupted":arms[a]["final"]["corrupted"],"holdout":arms[a]["holdout"]} for a in b.ARMS}},indent=2))

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="action",required=True)
    g=sub.add_parser("generate");g.add_argument("--out",type=Path,required=True);g.add_argument("--seed",type=int,required=True)
    f=sub.add_parser("fit");f.add_argument("--public",type=Path,action="append",required=True);f.add_argument("--out",type=Path,action="append",required=True)
    s=sub.add_parser("score");s.add_argument("--public",type=Path,required=True);s.add_argument("--private",type=Path,required=True);s.add_argument("--pred",type=Path,required=True);s.add_argument("--out",type=Path,required=True);s.add_argument("--receipt",required=True)
    a=sub.add_parser("aggregate");a.add_argument("--score",type=Path,action="append",required=True);a.add_argument("--pred",type=Path,action="append",required=True);a.add_argument("--out",type=Path,required=True)
    q=ap.parse_args()
    if q.action=="generate":generate(q.out,q.seed)
    elif q.action=="fit":fit(q.public,q.out)
    elif q.action=="score":score(q.public,q.private,q.pred,q.out,q.receipt)
    else:aggregate(q.score,q.pred,q.out)
if __name__=="__main__":main()
