"""Read-only static GLB inspection CLI. Copy is exact archival bytes only."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from negative_space_ns11 import load,inventory,raster,trace,exact_copy,compare_masks
from negative_space import cutout

def write_json(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['inventory','copy','raster','trace','compare'])
    p.add_argument('--mesh',required=True);p.add_argument('--scene',type=int)
    p.add_argument('--camera');p.add_argument('--pixel',type=int,nargs=2);p.add_argument('--reference');p.add_argument('--background',type=int,nargs=3)
    p.add_argument('--out',required=True);a=p.parse_args(argv);s=load(a.mesh,a.scene)
    if a.command=='inventory':write_json(a.out,inventory(s));return
    if a.command=='copy':exact_copy(s,a.out);return
    if a.camera is None:p.error('camera required')
    cam=json.loads(Path(a.camera).read_text())
    if a.command=='trace':
        if a.pixel is None:p.error('pixel required')
        write_json(a.out,trace(s,cam,*a.pixel));return
    r=raster(s,cam)
    if a.command=='compare':
        from PIL import Image
        if a.reference is None or a.background is None:p.error('reference and background required')
        rgb=np.array(Image.open(a.reference).convert('RGB'))
        c=cutout(rgb,np.array(a.background),'flat-render');x=compare_masks(r['face']>=0,c.candidate,(np.abs(rgb.astype(int)-a.background).sum(2)<=2))
        r.update({k:v for k,v in x.items() if isinstance(v,np.ndarray)})
        r['metrics']=json.dumps(x['metrics'],sort_keys=True);r['reference_sha256']=hashlib.sha256(Path(a.reference).read_bytes()).hexdigest();r['reference_provenance']='RGB hypothesis, not independent mask'
    r['camera_sha256']=hashlib.sha256(Path(a.camera).read_bytes()).hexdigest()
    with Path(a.out).open('xb') as f:np.savez_compressed(f,**r)

if __name__=='__main__':main()
