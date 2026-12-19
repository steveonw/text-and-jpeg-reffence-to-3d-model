"""Deterministic anonymous synthetic packet for NS.26 interface verification."""
from pathlib import Path
import argparse,json,tempfile,contextlib,io
import numpy as np
from PIL import Image
from negative_space_ns26 import Packet,overview,ray,precision,main,digest,write_json
from negative_space_ns11_trial import fixture,glb

def create_packet(root,case='bridge'):
    root=Path(root)
    for d in ('inputs/art','inputs/source','session'):(root/d).mkdir(parents=True,exist_ok=True)
    w=h=32;bg=[230]*3;base=np.zeros((h,w),bool);base[4:28,4:28]=True
    opening=base.copy();opening[10:22,11:21]=False
    if case=='bridge':p,r=base,opening
    elif case=='missing':p,r=opening,base
    elif case=='color':p,r=base,base
    elif case=='matching':p,r=base,base
    else:raise ValueError('case')
    cams=[];views=['A','B']
    for k,view in enumerate(views):
        a,b=(p,r) if k==0 else (np.fliplr(p),np.fliplr(r))
        art=np.full((h,w,3),bg,np.uint8);art[b]=[80,130,15]
        src=np.full((h,w,3),bg,np.uint8);src[a]=[200,20,100] if case=='color' else [80,130,15]
        Image.fromarray(art).save(root/f'inputs/art/{view}.png')
        Image.fromarray(src).save(root/f'inputs/source/{view}.png')
        np.savez_compressed(root/f'inputs/source/{view}.npz',depth=np.where(a,.25,np.nan))
        sign=1 if k==0 else -1
        cams.append(dict(id=view,origin=[0,0,0],right=[sign,0,0],down=[0,-1,0],toward_camera=[0,0,sign],pixels_per_unit=32,centre_px=[16,16]))
    write_json(root/'inputs/cameras.json',dict(background_rgb=bg,views=cams))
    d,b=fixture();(root/'inputs/subject.glb').write_bytes(glb(d,b))
    files={str(p.relative_to(root)):digest(p) for p in sorted((root/'inputs').rglob('*')) if p.is_file()}
    write_json(root/'packet.json',dict(schema='artwork-inspection-packet-v1',view_ids=views,files=files,provenance={'art':'synthetic','source':'synthetic model'}))
    return root

def run():
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for case in ('bridge','missing','color','matching'):
            root=create_packet(Path(tmp)/case,case);p=Packet(root);r=overview(p)
            rows.append(dict(case=case,totals=r['totals'],axis_groups=r['axis_groups'],mirrors=r['exact_opposite_mirrors'],rgb_mae=r['rows'][0]['stats']['2']['rgb_mae'],authorized=False))
        root=create_packet(Path(tmp)/'receipt')
        with contextlib.redirect_stdout(io.StringIO()):
            main(['--packet',str(root),'ray','A','15','15'])
            main(['--packet',str(root),'crop','A','5','5','27','27'])
        receipts=[json.loads(p.read_text()) for p in sorted((root/'session').glob('receipt-*.json'))]
        # Hash receipt output contents locally; no external data or private trials.
        good=all(digest(root/'session'/v['name'])==v['sha256'] for r in receipts for v in r['outputs'])
        return dict(schema='ns26-synthetic-interface-v1',cases=rows,receipt_controls=dict(completed=len(receipts),output_hashes_match=good),authorized=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True);write_json(a.out,run())
