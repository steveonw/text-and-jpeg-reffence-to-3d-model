"""Combine separately frozen/scored NS.2 batches; audit proposed cells against trusted rays.

This is post-score only. Do not provide batch private files or these per-cell
audits to a blinded inference process. The aggregate contains only counts.
"""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
import negative_space_ns2 as m
import negative_space_ns2_trial as t


def combine(batches,renderer_check=None):
    all_arms={};private={}
    for arm in m.ARMS:
        rows=[];proof=[]
        for d in batches:
            p,arr=t.load_public(d/"public");meta={r["id"]:r for r in p["cases"]}
            key=t.read_json(d/"private/truth.json")
            truths={r["id"]:r for r in key["cases"]}
            directory=d/("pred-"+arm)
            receipts=dict(line.split() for line in (d/"freeze-receipts.txt").read_text().splitlines())
            predictions,actual_arm=t.validate_freeze(d/"public",directory,receipts[arm])
            if actual_arm!=arm:raise ValueError("arm receipt mismatch")
            r=t.read_json(d/("score-"+arm)/"private-rows.json")
            if set(x["id"] for x in r)!=set(meta):raise ValueError("score IDs mismatch")
            for x in r:
                rows.append(x)
                if x["geometry"] is None:continue
                name=x["id"];c=meta[name];truth=truths[name]
                o=t._obs(arr,c)
                if predictions[name]["input_signature"]!=m.signature(o):raise ValueError("signature mismatch")
                h=m.Hypothesis(**x["fitted"]);actual=m.Hypothesis(**truth["hypothesis"])
                candidate,_=m.geometry(h,c["handle"])
                true,_=t.custom_geometry(actual,c["handle"],truth["custom"])
                base=m.BODY|(m.HANDLE if c["handle"] else False)
                proposed=base&~candidate;target=base&~true
                witnessed=m.observed_empty(o)&base
                certified=proposed&witnessed
                proof.append(dict(batch=d.name,id=name,group=x["group"],kind=x["kind"],
                    proposed=int(proposed.sum()),supported_by_background=int(certified.sum()),
                    unsupported=int((proposed&~witnessed).sum()),
                    certified_true=int((certified&target).sum()),
                    certified_false=int((certified&~target).sum()),
                    remaining_witnessed=int((witnessed&~proposed).sum())))
        geom=[r["geometry"] for r in rows if r["geometry"] is not None]
        informative=[r for r in rows if r["group"]=="informative"]
        by_class={k:dict(Counter(r["outcome"] for r in rows if r["kind"]==k)) for k in sorted({r["kind"] for r in rows})}
        by_group={k:dict(Counter(r["outcome"] for r in rows if r["group"]==k)) for k in sorted({r["group"] for r in rows})}
        circle=[r for r in rows if r["outcome"]=="correct" and r["kind"] not in ("flat","inconsistent") and r["true_hypothesis"]["stretch"]==0]
        identical=[]
        for d in batches:
            a=t.read_json(d/("score-"+arm)/"aggregate.json");identical.extend(a["identical_groups"])
        all_arms[arm]=dict(cases=len(rows),outcomes=dict(Counter(r["outcome"] for r in rows)),
             informative=dict(Counter(r["outcome"] for r in informative)),by_class=by_class,by_group=by_group,
             heldout_vetoes=sum(r["train_decision"]!="unknown" and r["decision"]=="unknown" for r in rows),
             observed_paths=sum(r["path"] for r in rows),false_observed_paths=sum(r["path"] and not r["actual_path"] for r in rows),
             accepted_through=sum(r["decision"]=="through" for r in rows),false_through=sum(r["decision"]=="through" and r["kind"]!="through" for r in rows),
             identical_groups=identical,circle_controls=dict(accepted=len(circle),invented_ellipse=sum(r["fitted"]["stretch"]>0 for r in circle)),
             geometry=dict(accepted=len(geom),mean_iou=float(np.mean([g["iou"] for g in geom])) if geom else None,
                           min_iou=min((g["iou"] for g in geom),default=None),
                           exact_voxel_matches=sum(g["false_removed"]==0 and g["missing_removed"]==0 for g in geom),
                           true_removed=sum(g["true_removed"] for g in geom),false_removed=sum(g["false_removed"] for g in geom),
                           missing_removed=sum(g["missing_removed"] for g in geom)),
             background_ray_audit={k:sum(x[k] for x in proof) for k in ("proposed","supported_by_background","unsupported","certified_true","certified_false","remaining_witnessed")})
        private[arm]=proof
    return dict(schema="ns2-comparison-v1",protocol=m.PROTOCOL,batches=len(batches),arms=all_arms,
                cpu3d_projection=renderer_check,candidate_edits_applied=0),private


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--batch",type=Path,action="append",required=True)
    ap.add_argument("--renderer-check",type=Path)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--private-audit",type=Path,required=True)
    a=ap.parse_args();r=t.read_json(a.renderer_check) if a.renderer_check else None
    aggregate,private=combine(a.batch,r);a.output.parent.mkdir(parents=True,exist_ok=True)
    t.write_json(a.output,aggregate);t.write_json(a.private_audit,private)
