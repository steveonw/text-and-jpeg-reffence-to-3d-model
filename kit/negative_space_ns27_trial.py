"""Deterministic synthetic controls; no private data or images."""
import argparse
import json
from pathlib import Path
import numpy as np
from negative_space_ns27 import fit_colors,assess_region

def trial():
    rgb=np.array([[0]*3,[255]*3,[45,70,85],[180,100,40],[120,140,160],[60,90,110]],np.uint8)
    target=rgb.copy();target[2]=[90,110,130];target[3]=[135,120,90]
    ids=np.tile([2,3,4],(6,1))
    b=np.array([[.9,.1,0],[.1,.9,0],[.5,.5,0],[.7,.3,0],[.3,.7,0],[.25,.75,0]])
    samples=np.sum(b[:,:,None]*target[ids],axis=1)
    editable=np.ones(len(rgb),bool)
    fit={}
    for mode in ('diagonal','ridge'):
        new=fit_colors(rgb,ids[:4],b[:4],samples[:4],np.ones(4),editable,mode=mode)
        def error(colors):return float(np.abs(np.sum(b[4:,:,None]*colors[ids[4:]],axis=1)-samples[4:]).mean())
        fit[mode]=dict(heldout=assess_region({'view':(2,error(rgb))},{'view':(2,error(new))}),
                       unsupported_unchanged=bool(np.array_equal(new[[0,1,4,5]],rgb[[0,1,4,5]])),
                       changed_vertices=int(np.any(new!=rgb,axis=1).sum()))
    return dict(schema='ns27-synthetic-v1',recipes=fit,
                regression_control=assess_region({'a':(10,20.),'b':(10,20.)},{'a':(10,1.),'b':(10,21.)}),
                unchanged_control=assess_region({'a':(10,0.)},{'a':(10,0.)}),authorized=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(trial(),indent=2,sort_keys=True)+'\n')
