"""Generate synthetic NS.2 fixtures, freeze anonymous training predictions, score separately.

Commands never expose the private holdout/key to fit. All files must use fresh
directories. Score verifies the independently recorded freeze SHA before use.
"""
import argparse
from collections import defaultdict, Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage
import negative_space_ns2 as m

TRAIN=("top","east","north","side_z")
TEST=("new_diag","new_west","bottom")
SIDE=("side_x","side_z")
AMBIENT=("top",)


def write_json(p,obj):
    p.write_bytes(m.canonical(obj))


def read_json(p):
    return json.loads(p.read_text())


def custom_geometry(h,handle,custom):
    if not custom:
        return m.geometry(h,handle)
    # An intentionally off-bank asymmetric recess, not an ellipse. The fitter
    # is not told that this shape exists. Vary depth across its curved floor.
    x=m.X+.5-18;z=m.Z+.5-18;a=np.arctan2(z,x);r=np.hypot(x,z)
    boundary=h.radius*(1+.23*np.cos(a)-.16*np.cos(2*a)+.10*np.sin(3*a))
    depth=3+np.clip(np.floor((1-r/np.maximum(boundary,.1))*4),0,3)
    removal=m.BODY & (r<=boundary) & (m.Y>m.TOP-depth)
    occ=(m.BODY|(m.HANDLE if handle else False)) & ~removal
    inside=np.zeros((m.N,6),bool)
    for face,n in enumerate(m.NORMALS.astype(int)):
        ax=int(np.flatnonzero(n)[0]);inside[:,face]=(occ & np.roll(removal,-int(n[ax]),axis=ax)).ravel()
    return occ,inside


def make_case(rng,kind,shape,rig,handle=False,depth=None,train=TRAIN,holdout=TEST,
              group="informative",albedo=None,bg=None,noise=0,custom=None,inconsistent=False,
              unavailable=False):
    if kind=="flat":
        h=m.Hypothesis("flat")
    else:
        radius=float(rng.choice([5.,5.5,6.0,6.5,7.0]))
        if shape=="circle":stretch,angle=0.,0
        elif shape=="ellipse":stretch,angle=float(rng.choice([1.,1.5])),int(rng.choice(m.ANGLES))
        elif shape=="offgrid":radius+=.23;stretch,angle=1.22,int(rng.choice([23,67,113,157]))
        else:raise ValueError("shape")
        if depth is None:depth={"paint":0,"groove":int(rng.choice([1,2])),"pocket":int(rng.choice([3,5,7,9])),"through":m.THICKNESS}[kind]
        h=m.Hypothesis(kind,radius,stretch,angle,depth)
    if albedo is None:
        albedo=np.array([rng.uniform(.48,.86,3),rng.uniform(.13,.60,3)],np.float32)
        if kind!="paint" and rng.random()<.5:albedo[1]=albedo[0]*rng.uniform(.80,1.,3)
    if bg is None:bg=rng.integers(120,240,3,dtype=np.uint8)
    return dict(h=h,rig=rig,handle=handle,train=tuple(train),holdout=tuple(holdout),
                albedo=np.asarray(albedo,np.float32),background=np.asarray(bg,np.uint8),
                noise=noise,group=group,custom=custom,inconsistent=inconsistent,unavailable=unavailable)


def cases(seed):
    rng=np.random.default_rng(seed);rows=[]
    # Four families, two independently varied directional lights, centered
    # circular / elliptical / off-bank-parameter examples.
    for i,kind in enumerate(("paint","groove","pocket","through")):
        for j,shape in enumerate(("circle","ellipse","offgrid")):
            rows.append(make_case(rng,kind,shape,("light_a","light_b")[(i+j)%2],
                                  handle=(kind=="pocket" and j==1),noise=j,
                                  depth=([1,2,2][j] if kind=="groove" else [4,7,9][j] if kind=="pocket" else None)))
    rows += [make_case(rng,"flat","circle","light_a"),
             make_case(rng,"flat","circle","light_b",handle=True),
             make_case(rng,"pocket","ellipse","light_b",handle=True,depth=5)]
    # In-family model mismatch and a deliberately out-of-bank kidney/sloped floor.
    rows.append(make_case(rng,"pocket","offgrid","light_a",depth=5,group="out_of_bank",custom="kidney"))
    # Same exact visible outer surfaces from side views; hidden tops differ.
    same_a=np.array([[.69,.48,.33],[.28,.26,.23]],np.float32);same_bg=[211,218,222]
    for k in ("paint","groove","pocket","through","flat"):
        c=make_case(rng,k,"circle","ambient",train=SIDE,group="identical_side",
                    albedo=same_a,bg=same_bg,depth=0 if k=="flat" else None)
        if k!="flat": c["h"]=m.Hypothesis(k,6.,0.,0,{"paint":0,"groove":2,"pocket":6,"through":10}[k])
        rows.append(c)
    # Identical dark oval under top-only ambient light: paint versus deep cavity.
    for k in ("paint","pocket"):
        c=make_case(rng,k,"ellipse","ambient",train=AMBIENT,group="identical_top",
                    albedo=same_a,bg=same_bg)
        c["h"]=m.Hypothesis(k,6.,1.5,45,0 if k=="paint" else 7)
        rows.append(c)
    # Explicit unavailable mask control: no evidence is not empty.
    rows.append(make_case(rng,"through","circle","light_a",group="unavailable",unavailable=True))
    # Holdout must be able to veto a misleading / inconsistent acquisition.
    rows.append(make_case(rng,"paint","circle","light_b",group="inconsistent",inconsistent=True))
    rng.shuffle(rows)
    return rows,rng


def generate(out,seed):
    if out.exists():raise ValueError("fixture output already exists")
    pub=out/"public";priv=out/"private";pub.mkdir(parents=True);priv.mkdir()
    rows,rng=cases(seed);meta=[];truth=[];train_arrays={};hold_arrays={}
    for i,c in enumerate(rows):
        name=f"p{int(rng.integers(0,2**56)):014x}"
        h=c["h"];occ,inner=custom_geometry(h,c["handle"],c["custom"])
        for split,arrays,views in (("train",train_arrays,c["train"]),("holdout",hold_arrays,c["holdout"])):
            # A deliberately contradictory new photograph, not a second truth
            # for a clean physical object. Train-side truth is kept separate.
            model,material=occ,inner
            if split=="holdout" and c["inconsistent"]:
                model,material=m.geometry(m.Hypothesis("through",h.radius,h.stretch,h.angle,m.THICKNESS),c["handle"])
            f=m.render_geometry(model,material,c["rig"],views)
            rgb=m.rgb_image(f,c["albedo"],c["background"])
            if c["noise"]:
                rgb=np.clip(rgb.astype(np.int16)+rng.integers(-c["noise"],c["noise"]+1,rgb.shape),0,255).astype(np.uint8)
            avail=np.ones_like(f.mask)
            if split=="train" and c["unavailable"]:avail[:]=False
            arrays[name+"_rgb"]=rgb;arrays[name+"_mask"]=f.mask;arrays[name+"_available"]=avail
        meta.append(dict(id=name,views=c["train"],rig=c["rig"],handle=c["handle"]))
        truth.append(dict(id=name,hypothesis=asdict(h),holdout_views=c["holdout"],group=c["group"],custom=c["custom"],
                          inconsistent=c["inconsistent"],albedo=c["albedo"].tolist(),background=c["background"].tolist(),
                          noise=c["noise"],actual_connected_path=m.connected_path(~occ)))
    np.savez_compressed(pub/"observations.npz",**train_arrays);np.savez_compressed(priv/"holdout.npz",**hold_arrays)
    data=dict(schema="ns2-packet-v1",protocol_sha256=hashlib_sha(m.canonical(m.PROTOCOL)),cases=meta,
              observations_sha256=m.digest(pub/"observations.npz"))
    write_json(pub/"packet.json",data)
    write_json(priv/"truth.json",dict(schema="ns2-private-v1",seed=seed,cases=truth,
              public_packet_sha256=m.digest(pub/"packet.json"),holdout_sha256=m.digest(priv/"holdout.npz")))
    print(f"Generated {len(rows)} anonymous cases; separate train and holdout files.")


def hashlib_sha(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _ids(cases):
    ids=[r["id"] for r in cases]
    if len(set(ids))!=len(ids) or any(not isinstance(x,str) or not x for x in ids):
        raise ValueError("invalid case IDs")
    return ids


def _obs(arr,c,views=None):
    name=c["id"];a=arr
    return m.Observation(a[name+"_rgb"],a[name+"_mask"],a[name+"_available"],tuple(c["views"] if views is None else views),
                         c["rig"],c["handle"])


def load_public(pub):
    p=read_json(pub/"packet.json")
    if p.get("schema")!="ns2-packet-v1" or p["protocol_sha256"]!=hashlib_sha(m.canonical(m.PROTOCOL)):
        raise ValueError("packet protocol mismatch")
    if p["observations_sha256"]!=m.digest(pub/"observations.npz"):raise ValueError("changed public observations")
    ids=_ids(p["cases"]);arr=np.load(pub/"observations.npz",allow_pickle=False)
    if set(arr.files)!={i+s for i in ids for s in ("_rgb","_mask","_available")}:
        raise ValueError("unexpected or missing public arrays")
    # Strict metadata: no hidden labels or geometry parameters permitted.
    for c in p["cases"]:
        if set(c)!={"id","views","rig","handle"}:raise ValueError("unexpected case metadata")
    return p,arr


def fit(pub,out,arm="full"):
    if out.exists():raise ValueError("prediction output already exists")
    p,arr=load_public(pub);groups=defaultdict(list)
    for c in p["cases"]:
        o=_obs(arr,c);groups[(o.handle,o.rig,o.views)].append((c["id"],o))
    results={}
    for key,items in groups.items():
        print(f"Fit {len(items)} cases, rig={key[1]}, views={key[2]}, handle={key[0]}",flush=True)
        predictions=m.fit_group((o for _,o in items),arm=arm)
        for (name,o),pred in zip(items,predictions):results[name]=dict(input_signature=m.signature(o),**pred)
    out.mkdir(parents=True)
    write_json(out/"predictions.json",dict(schema="ns2-frozen-predictions-v1",arm=arm,cases=results))
    write_json(out/"freeze.json",dict(schema="ns2-freeze-v1",arm=arm,packet_sha256=m.digest(pub/"packet.json"),
               arrays_sha256=m.digest(pub/"observations.npz"),predictions_sha256=m.digest(out/"predictions.json"),
               protocol_sha256=hashlib_sha(m.canonical(m.PROTOCOL)),
               inference_sha256=m.digest(Path(m.__file__)),trial_sha256=m.digest(Path(__file__))))
    print("FREEZE_SHA256",m.digest(out/"freeze.json"),flush=True)


def validate_freeze(pub,pred,expected):
    if m.digest(pred/"freeze.json")!=expected:raise ValueError("freeze receipt changed")
    f=read_json(pred/"freeze.json")
    if f["schema"]!="ns2-freeze-v1" or f["packet_sha256"]!=m.digest(pub/"packet.json") or f["arrays_sha256"]!=m.digest(pub/"observations.npz") or f["predictions_sha256"]!=m.digest(pred/"predictions.json"):
        raise ValueError("input or prediction changed after freeze")
    if f["protocol_sha256"]!=hashlib_sha(m.canonical(m.PROTOCOL)) or f["inference_sha256"]!=m.digest(Path(m.__file__)) or f["trial_sha256"]!=m.digest(Path(__file__)):
        raise ValueError("code or protocol changed after freeze")
    p=read_json(pred/"predictions.json")
    if p["schema"]!="ns2-frozen-predictions-v1" or f["arm"]!=p["arm"] or f["arm"] not in m.ARMS:raise ValueError("arm mismatch")
    return p["cases"],p["arm"]


def geometry_score(true,pred,handle):
    truth_occ,true_inner=true;candidate,_=m.geometry(pred,handle)
    base=m.BODY|(m.HANDLE if handle else False)
    # Hypothetical only; no modification of actual prior.
    rem=base&~candidate;target=base&~truth_occ
    return dict(iou=float((truth_occ&candidate).sum()/max(1,(truth_occ|candidate).sum())),
                target_removed=int(target.sum()),proposed_removed=int(rem.sum()),
                true_removed=int((rem&target).sum()),false_removed=int((rem&~target).sum()),
                missing_removed=int((target&~rem).sum()),
                candidate_path=m.connected_path(~candidate))


def score(pub,priv,pred,out,expected):
    if out.exists():raise ValueError("score output already exists")
    # Validate the freeze before opening the hidden answers or held-out images.
    frozen,arm=validate_freeze(pub,pred,expected);p,arr=load_public(pub)
    key=read_json(priv/"truth.json")
    if key["public_packet_sha256"]!=m.digest(pub/"packet.json") or key["holdout_sha256"]!=m.digest(priv/"holdout.npz"):
        raise ValueError("private score inputs changed")
    ids=_ids(key["cases"])
    if set(ids)!=set(frozen) or set(ids)!=set(_ids(p["cases"])):raise ValueError("case ID mismatch")
    hold=np.load(priv/"holdout.npz",allow_pickle=False)
    if set(hold.files)!={i+s for i in ids for s in ("_rgb","_mask","_available")}:raise ValueError("unexpected holdout arrays")
    meta={c["id"]:c for c in p["cases"]};rows=[]
    for t in key["cases"]:
        name=t["id"];c=meta[name];prediction=frozen[name];tr=_obs(arr,c)
        if prediction["input_signature"]!=m.signature(tr):raise ValueError("inference signature mismatch")
        te=_obs(hold,c,t["holdout_views"])
        if set(tr.views)&set(te.views):raise ValueError("training/holdout views overlap")
        result=m.holdout_veto(prediction,te,arm=arm)
        h=m.Hypothesis(**t["hypothesis"]);kind="inconsistent" if t["inconsistent"] else h.kind
        true_geom=custom_geometry(h,c["handle"],t["custom"])
        if result["decision"]!="unknown":
            chosen=m.Hypothesis(**prediction["winner"]["hypothesis"])
            g=geometry_score(true_geom,chosen,c["handle"]) if not t["inconsistent"] else None
        else:chosen=None;g=None
        outcome="unknown" if result["decision"]=="unknown" else "correct" if result["decision"]==kind else "wrong"
        rows.append(dict(id=name,group=t["group"],kind=kind,true_hypothesis=asdict(h),train_decision=prediction["decision"],
                         train_reason=prediction["reason"],path=prediction["path"],actual_path=t["actual_connected_path"],
                         fitted=asdict(chosen) if chosen else None,outcome=outcome,geometry=g,
                         input_signature=prediction["input_signature"],**result))
    # Score identical public observations as a group; compare substantive frozen
    # records, not just outcomes, excluding no case fields (predictions have no ID).
    sig=defaultdict(list)
    for r in rows:sig[r["input_signature"]].append(r)
    duplicates=[]
    for s,rr in sig.items():
        if len(rr)>1:
            eq=all(frozen[r["id"]]==frozen[rr[0]["id"]] for r in rr)
            duplicates.append(dict(size=len(rr),group=rr[0]["group"],identical_predictions=eq,
                                   all_unknown=all(r["decision"]=="unknown" for r in rr)))
    by_class={k:dict(Counter(r["outcome"] for r in rows if r["kind"]==k)) for k in sorted({r["kind"] for r in rows})}
    by_group={k:dict(Counter(r["outcome"] for r in rows if r["group"]==k)) for k in sorted({r["group"] for r in rows})}
    metrics=[r["geometry"] for r in rows if r["geometry"] is not None]
    good_circle=[r for r in rows if r["outcome"]=="correct" and r["kind"] not in ("flat","inconsistent") and r["true_hypothesis"]["stretch"]==0]
    summary=dict(schema="ns2-public-aggregate-v1",protocol=m.PROTOCOL,arm=arm,cases=len(rows),
                 outcomes=dict(Counter(r["outcome"] for r in rows)),by_class=by_class,by_group=by_group,
                 train_decisions=dict(Counter(r["train_decision"] for r in rows)),
                 heldout_vetoes=sum(r["train_decision"]!="unknown" and r["decision"]=="unknown" for r in rows),
                 observed_connected_paths=sum(r["path"] for r in rows),
                 false_observed_paths=sum(r["path"] and not r["actual_path"] for r in rows),
                 accepted_through=sum(r["decision"]=="through" for r in rows),
                 false_through=sum(r["decision"]=="through" and r["kind"]!="through" for r in rows),
                 identical_groups=duplicates,circle_controls=dict(accepted=len(good_circle),
                        invented_ellipse=sum(r["fitted"]["stretch"]>0 for r in good_circle)),
                 accepted_geometry=dict(cases=len(metrics),mean_iou=float(np.mean([g["iou"] for g in metrics])) if metrics else None,
                     min_iou=min((g["iou"] for g in metrics),default=None),
                     total_true_removed=sum(g["true_removed"] for g in metrics),
                     total_false_removed=sum(g["false_removed"] for g in metrics),
                     total_missing_removed=sum(g["missing_removed"] for g in metrics)),
                 candidate_edits_applied=0)
    out.mkdir(parents=True);write_json(out/"aggregate.json",summary);write_json(out/"private-rows.json",rows)
    print(json.dumps({k:v for k,v in summary.items() if k!="protocol"},indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="action",required=True)
    g=sub.add_parser("generate");g.add_argument("--out",type=Path,required=True);g.add_argument("--seed",type=int,required=True)
    f=sub.add_parser("fit");f.add_argument("--public",type=Path,required=True);f.add_argument("--out",type=Path,required=True);f.add_argument("--arm",choices=m.ARMS,default="full")
    s=sub.add_parser("score");s.add_argument("--public",type=Path,required=True);s.add_argument("--private",type=Path,required=True);s.add_argument("--pred",type=Path,required=True);s.add_argument("--out",type=Path,required=True);s.add_argument("--expected-freeze",required=True)
    a=ap.parse_args()
    if a.action=="generate":generate(a.out,a.seed)
    elif a.action=="fit":fit(a.public,a.out,a.arm)
    else:score(a.public,a.private,a.pred,a.out,a.expected_freeze)


if __name__=="__main__":main()
