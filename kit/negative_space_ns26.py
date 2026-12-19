"""Read-only bounded operator interface to artwork/source-image evidence.

Packet input data is pinned, tool requests and outputs logged. This is an
application-level budget/receipt, not an OS sandbox. No target geometry edits.
"""
from pathlib import Path
import argparse, hashlib, json, os, re
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from negative_space import cutout
from negative_space_ns25 import triage, summarize, axis_groups, probe
from negative_space_ns11 import load, topology

BUDGET=12
TOLS=(0,2,4)
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,obj):
    Path(p).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')

def valid_rect(rect, shape):
    h,w=shape
    if rect is None:return (0,0,w,h)
    if len(rect)!=4 or any(type(i)!=int for i in rect):raise ValueError("integer x0 y0 x1 y1 required")
    x0,y0,x1,y1=rect
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError("rectangle outside image")
    return tuple(rect)

def exact_mirror(a,b,shape):
    """Only for opposite, same-origin, symmetric centered orthographic views."""
    h,w=shape
    try:
        return (np.allclose(a['right'],-np.asarray(b['right']),atol=1e-8,rtol=0)
                and np.allclose(a['down'],b['down'],atol=1e-8,rtol=0)
                and np.allclose(a['toward_camera'],-np.asarray(b['toward_camera']),atol=1e-8,rtol=0)
                and np.array_equal(a['origin'],b['origin'])
                and a['pixels_per_unit']==b['pixels_per_unit']
                and a['centre_px']==b['centre_px']==[w/2,h/2])
    except (KeyError,TypeError,ValueError):return False

def witnesses(mask, limit=4):
    lab,n=ndi.label(mask);sizes=np.bincount(lab.ravel());sizes[0]=0;out=[]
    for j in sorted(range(1,n+1),key=lambda i:(-sizes[i],i))[:limit]:
        yy,xx=np.where(lab==j)
        center=np.array([yy.mean(),xx.mean()])
        i=int(np.argmin((yy-center[0])**2+(xx-center[1])**2))
        out.append(dict(pixels=int(len(yy)),row=int(yy[i]),column=int(xx[i]),
                        bbox=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]))
    return out

class Packet:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.doc=json.loads((self.root/'packet.json').read_text())
        if self.doc['schema']!='artwork-inspection-packet-v1':raise ValueError('schema')
        self.pins=self.doc['files'];self.views=self.doc['view_ids']
        if not self.views or len(set(self.views))!=len(self.views) or any(not re.fullmatch(r'[A-Za-z0-9_-]+',v) for v in self.views):raise ValueError('view IDs')
        for rel,sha in self.pins.items():
            p=self.path(rel)
            if not re.fullmatch(r'[0-9a-f]{64}',sha) or digest(p)!=sha:raise ValueError('input pin mismatch: '+rel)
        camera=json.loads(self.pinned('inputs/cameras.json').read_text());self.bg=np.array(camera['background_rgb'])
        self.cams={v['id']:v for v in camera['views'] if v['id'] in self.views}
        if set(self.cams)!=set(self.views):raise ValueError('camera mismatch')
    def path(self,rel):
        p=(self.root/rel).resolve()
        if not p.is_relative_to(self.root/'inputs') or not p.is_file():raise ValueError('invalid input path')
        return p
    def pinned(self,rel):
        if rel not in self.pins:raise ValueError('unpinned input')
        return self.path(rel)
    def view(self,view):
        if view not in self.views:raise ValueError('unknown view')
        r=np.asarray(Image.open(self.pinned(f'inputs/art/{view}.png')).convert('RGB'))
        s=np.asarray(Image.open(self.pinned(f'inputs/source/{view}.png')).convert('RGB'))
        with np.load(self.pinned(f'inputs/source/{view}.npz'),allow_pickle=False) as a:z=a['depth']
        if r.shape!=s.shape or r.shape[:2]!=z.shape or np.isinf(z).any():raise ValueError('bad raster')
        p=np.isfinite(z);cm=cutout(r,self.bg,'flat-render');raw=np.abs(r.astype(int)-self.bg).sum(2)>2
        return r,s,z,p,[raw,cm.legacy,cm.candidate]

def analyze(packet,view,rect=None):
    r,s,z,p,m=packet.view(view);x0,y0,x1,y1=valid_rect(rect,p.shape)
    win=np.zeros_like(p);win[y0:y1,x0:x1]=True
    stats={};maps={}
    for t in TOLS:
        a=triage(p,m,t);maps[t]=a;stats[str(t)]=summarize(a,win,r,s)
    a=maps[2];points={}
    for label,mask in [('extra',a.excess),('missing',a.missing)]:
        points[label]=witnesses(mask&win)
    return dict(view=view,rect=[x0,y0,x1,y1],stats=stats,flat_iou=float((p&m[-1]&win).sum()/max(1,((p|m[-1])&win).sum())),components=points),r,s,z,p,m,a

def overview(packet):
    rows=[];maps={}
    for view in packet.views:
        row,r,s,z,p,m,a=analyze(packet,view)
        rows.append(row);maps[view]=(a.excess.copy(),a.missing.copy())
    groups=axis_groups([packet.cams[v]['toward_camera'] for v in packet.views])
    comparisons=[]
    for g in groups:
        if len(g)==2:
            a,b=(packet.views[i] for i in g)
            if exact_mirror(packet.cams[a],packet.cams[b],maps[a][0].shape):
                comparisons.append(dict(views=[a,b],**{kind:dict(mirrored_matches=int((maps[a][j]&np.flip(maps[b][j],axis=1)).sum()),unique_lines=int((maps[a][j]|np.flip(maps[b][j],axis=1)).sum())) for j,kind in enumerate(('extra','missing'))}))
    totals={str(t):{k:sum(row['stats'][str(t)][k] for row in rows) for k in ('excess','missing','mask_disagreement_or_unavailable')} for t in TOLS}
    return dict(rows=rows,mean_flat_iou=float(np.mean([r['flat_iou'] for r in rows])),totals=totals,axis_groups=[[packet.views[i] for i in g] for g in groups],exact_opposite_mirrors=comparisons,authorized=False)

def crop(packet,view,rect,imagepath):
    result,r,s,z,p,m,a=analyze(packet,view,rect);x0,y0,x1,y1=result['rect']
    overlay=r.copy()
    for mask,color in [(p&~m[-1],[245,179,168]),(~p&m[-1],[155,210,243]),(~(a.consensus_foreground|a.consensus_background)&(p|np.logical_or.reduce(m)),[239,196,71]),(a.excess,[203,31,42]),(a.missing,[0,100,221])]:
        overlay[mask]=color
    imgs=[Image.fromarray(k).crop((x0,y0,x1,y1)) for k in (r,s,overlay)]
    ratio=min(480/imgs[0].width,600/imgs[0].height)
    size=(max(1,round(imgs[0].width*ratio)),max(1,round(imgs[0].height*ratio)))
    im=Image.new('RGB',(3*size[0]+40,size[1]+58),'#152c36');d=ImageDraw.Draw(im)
    for j,(img,lab) in enumerate(zip(imgs,('ARTWORK','SOURCE MODEL','DIAGNOSTIC'))):
        x=10+j*(size[0]+10);d.text((x,9),lab,fill='white');im.paste(img.resize(size,Image.Resampling.NEAREST if ratio>1 else Image.Resampling.LANCZOS),(x,29))
    d.text((10,size[1]+35),'Pale = raw outline; gold = mask conflict; red/blue = 2 px core. Not target depth.',fill='white')
    im.save(imagepath);result['image']=imagepath.name
    return result

def precision(packet,sweep=False):
    s=load(packet.pinned('inputs/subject.glb'));v,f=s.positions,s.faces
    area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)/2
    a=np.flatnonzero(area<=1e-14)
    result=dict(source_sha256=s.source_sha256,raw_topology=topology(v,f),exact_zero_area=int((area==0).sum()),
                tiny_area_threshold=1e-14,tiny_count=int(len(a)),authorized=False)
    if sweep:
        result['tiny_faces']=[dict(face=int(i),area=float(area[i]),centroid=v[f[i]].mean(0).tolist()) for i in a[:100]]
        result['quantization_sweep']=[]
        for tol in (1e-9,1e-8,1e-7,1e-6):
            _,idx,rev=np.unique(np.rint(v/tol).astype(np.int64),axis=0,return_index=True,return_inverse=True)
            result['quantization_sweep'].append(dict(quantization=tol,merged_vertices=len(v)-len(idx),topology=topology(v[idx],rev[f])))
    return result

def ray(packet,view,row,column):
    r,s,z,p,m=packet.view(view);a=triage(p,m,2);w=probe(a,z,row,column);c=packet.cams[view]
    u=(column+.5-c['centre_px'][0])/c['pixels_per_unit'];v=(row+.5-c['centre_px'][1])/c['pixels_per_unit']
    o=np.asarray(c['origin'])+u*np.asarray(c['right'])+v*np.asarray(c['down']);d=np.asarray(c['toward_camera'])
    w.update(view=view,ray_origin=o.tolist(),ray_direction=d.tolist(),source_point=None if w['source_visible_depth'] is None else (o+w['source_visible_depth']*d).tolist())
    return w

def main(args=None):
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,default=Path.cwd())
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('overview');c=sub.add_parser('crop');c.add_argument('view');c.add_argument('rect',type=int,nargs=4)
    c=sub.add_parser('topology');c.add_argument('--precision',action='store_true')
    c=sub.add_parser('ray');c.add_argument('view');c.add_argument('row',type=int);c.add_argument('column',type=int)
    a=p.parse_args(args);pk=Packet(a.packet);session=pk.root/'session';session.mkdir(exist_ok=True)
    # Single invocation lock; exclusive log files avoid accidental overwrite.
    lock=session/'.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise ValueError('concurrent invocation refused')
    try:
        os.close(fd);receipts=sorted(session.glob('receipt-*.json'));k=len(receipts)+1
        if k>BUDGET:raise ValueError('diagnostic budget exhausted')
        request={k:v for k,v in vars(a).items() if k!='packet'};stem=f'{k:02d}-{a.command}'
        receipt=session/f'receipt-{k:02d}.json'
        write_json(receipt,dict(request=request,status='started'))
        try:
            if a.command=='overview':res=overview(pk)
            elif a.command=='crop':res=crop(pk,a.view,a.rect,session/(stem+'.png'))
            elif a.command=='topology':res=precision(pk,a.precision)
            else:res=ray(pk,a.view,a.row,a.column)
            out=session/(stem+'.json');write_json(out,res)
            files=[dict(name=out.name,sha256=digest(out))]
            if (session/(stem+'.png')).exists():files.append(dict(name=stem+'.png',sha256=digest(session/(stem+'.png'))))
            write_json(receipt,dict(request=request,status='complete',outputs=files))
            print(json.dumps(dict(result=res,receipt=receipt.name,remaining=BUDGET-k),sort_keys=True,allow_nan=False))
        except Exception as exc:
            write_json(receipt,dict(request=request,status='failed',error=str(exc)));raise
    finally:lock.unlink()
if __name__=='__main__':main()
