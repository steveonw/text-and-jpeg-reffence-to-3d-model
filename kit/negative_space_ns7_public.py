"""Summarize private-row aggregates as a compact, public, no-case-ID table."""
import argparse,json
from pathlib import Path
COLUMNS=("correct","false","false_cases","confirmed","protected","unknown","confirmed_wrong","available","valid_geometry","true_paths","false_paths","mask_foreground","rgb_dark_foreground","nominal_mask_disagrees")
CAL=("nominal","exact","bounded","missing","conflict")
def make(z):
    out=dict(schema="ns7-public-results-v1",protocol=z["protocol"],cases=z["cases"],pairs=z["pairs"],policy_columns=COLUMNS,calibration_columns=CAL,arms={})
    for arm,groups in z["arms"].items():
        out["arms"][arm]={}
        for name,v in groups.items():
            prop=v["proposed"]
            out["arms"][arm][name]=dict(cases=prop["cases"],target=prop["target"],proposed=[prop["correct"],prop["false"]],
                policies={p:[x[k] for k in COLUMNS]+[x["calibration"].get(k,0) for k in CAL] for p,x in v["policies"].items()})
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);x=p.parse_args()
    if x.out.exists():raise ValueError("public output exists")
    z=make(json.loads(x.input.read_text()));x.out.write_text(json.dumps(z,sort_keys=True,separators=(",",":"))+"\n")
