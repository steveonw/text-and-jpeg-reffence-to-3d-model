"""Public synthetic-only line-aware appearance controls."""
import argparse,json
from pathlib import Path
import numpy as np
from negative_space_ns28 import line_metrics,compare_metrics,fit_line_colors
def trial():
    ref=np.zeros((9,21,3),np.uint8);ref[:,10:]=200
    offset=ref+20
    blurred=ref.copy();blurred[:,9:11]=100
    mask=np.ones(ref.shape[:2],bool)
    a=line_metrics(ref,offset,mask);b=line_metrics(ref,blurred,mask)
    source=np.array([[0]*3,[255]*3,[90]*3,[110]*3,[130]*3],np.uint8)
    ids=np.array([[2,3,4],[2,3,4]]);bary=np.array([[1.,0,0],[0,1.,0]])
    target=np.array([[50]*3,[170]*3],np.uint8)
    opts={}
    for strength in (0.,3.):
        new=fit_line_colors(source,ids,bary,target,np.ones(2),np.ones(5,bool),np.array([[0,1]]),line_strength=strength)
        opts[str(strength)]={'colors':new.tolist(),'line_contrast':int(new[3,0])-int(new[2,0]),'protected_unchanged':bool(np.array_equal(source[[0,1,4]],new[[0,1,4]]))}
    return {'schema':'ns28-synthetic-v1','offset_vs_blur':compare_metrics({'synthetic':a},{'synthetic':b}),
            'fit_contrast':opts,'authorization':False}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out.write_text(json.dumps(trial(),sort_keys=True,indent=2)+'\n')
