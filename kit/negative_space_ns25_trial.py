"""Reproducible synthetic screen-space sensitivity controls (no private data)."""
import argparse,json
from pathlib import Path
import numpy as np
from negative_space_ns25 import triage,summarize,axis_groups
def run():
    base=np.zeros((31,31),bool);base[4:27,4:27]=True
    opening=base.copy();opening[10:21,11:20]=False
    full=np.ones_like(base);available=full.copy();available[10:21,11:20]=False
    rgb=np.zeros((*base.shape,3),np.uint8)
    cases=[('matching',base,[base,base],full,rgb),
           ('extra_bridge',base,[opening,opening],full,rgb),
           ('missing_surface',opening,[base,base],full,rgb),
           ('ambiguous_paint_or_opening',base,[opening,base],full,rgb),
           ('unknown_aperture',base,[opening,opening],available,rgb),
           ('one_pixel_shift',np.roll(base,1,axis=1),[base,base],full,rgb),
           ('appearance_only',base,[base,base],full,rgb+100),
           ('all_hypotheses_wrong',base,[opening,opening],full,rgb)]
    result=[]
    for name,p,m,a,color in cases:
        result.append(dict(case=name,truth_note='solid source is correct; correlated erroneous target masks' if name=='all_hypotheses_wrong' else None,
                           sensitivity={str(t):summarize(triage(p,m,t,available=a),full,rgb,color) for t in (0,1,2,4)}))
    return dict(schema='ns25-synthetic-screen-triage-v1',cases=result,opposite_direction_groups=axis_groups([[0,0,1],[0,0,-1],[1,0,0],[0,0,1]]),authorized=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
