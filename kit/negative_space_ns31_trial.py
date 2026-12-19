"""Synthetic fixed-correspondence inverse photometry trial, separate hidden scoring."""
import argparse,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from negative_space_ns31 import (Gates,unit,infer,rim_mask,detrend,relief_class,NORMAL_OK,NO_DEPTH,NONINTEGRABLE,
    POINT_NAMES,SHAPE_NAMES,RANGE_NAMES,RANGE_AGREES,RANGE_CONFLICT)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def load(p):return json.loads(Path(p).read_text())
def manifest(p):return {f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob('*')) if f.is_file()}
def cfg_hash(c):return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def grid(cfg):
    n=cfg['grid_size'];extent=cfg['half_extent'];a=np.linspace(-extent,extent,n)
    x,y=np.meshgrid(a,a);return x,y,float(a[1]-a[0])
def bump(x,y,c,r,a):
    dx=x-c[0];dy=y-c[1];k=np.maximum(1-(dx*dx+dy*dy)/r**2,0)
    return a*k**3,-6*a*k**2*dx/r**2,-6*a*k**2*dy/r**2
def setup(cfg,seed,rep,kind):
    x,y,spacing=grid(cfg);rng=np.random.default_rng(np.random.SeedSequence([seed,rep]))
    c=rng.uniform(-.055,.055,2);amp=float(rng.uniform(.11,.145));radius=float(rng.uniform(.54,.60));base=float(rng.uniform(.52,.64))
    z=np.zeros_like(x);p=z.copy();q=z.copy()
    zz,pp,qq=bump(x,y,c,radius,amp)
    elevated={'raised_bump','bump_paint','depth_offset_twin','cast_shadow','glossy','missing_center','equal_elevation','uncertified_light','rotated_light_error','registration_shift'}
    if kind in elevated:z,p,q=zz.copy(),pp.copy(),qq.copy()
    if kind in ['recessed_dent','dent_paint']:z,p,q=-zz,-pp,-qq
    if kind=='depth_offset_twin':z=z+.42
    if kind=='tilted_plane':z=.12*x-.09*y;p=np.full_like(x,.12);q=np.full_like(x,-.09)
    if kind=='mixed_relief':
        a,ap,aq=bump(x,y,(-.34,c[1]),.35,.075);b,bp,bq=bump(x,y,(.34,c[1]),.35,-.075)
        z,p,q=a+b,ap+bp,aq+bq
    if kind=='thin_relief':z,p,q=bump(x,y,c,.265,.058)
    physical=unit(np.stack((-p,-q,np.ones_like(p)),axis=-1))
    shading=physical.copy()
    if kind in ['normal_map_twin','false_range_twin']:shading=unit(np.stack((-pp,-qq,np.ones_like(pp)),axis=-1))
    if kind=='nonintegrable':
        sp=-.23*y;sq=.23*x;shading=unit(np.stack((-sp,-sq,np.ones_like(sp)),axis=-1))
    albedo=np.full_like(x,base)
    if kind in ['paint_only','bump_paint','dent_paint']:
        stripe=np.abs(x-.10*np.sin(5*y+c[1]))<.085;albedo[stripe]=base-.25
        albedo[(np.abs(y-.42)<.045)&(np.abs(x)<.58)]=base+.20
    sphere=(np.array([c[0]+.10,c[1]-.07,.41]),.15) if kind=='cast_shadow' else None
    glossy=.34*np.exp(-((x-c[0])**2+(y-c[1])**2)/.28**2) if kind=='glossy' else np.zeros_like(x)
    return dict(x=x,y=y,spacing=spacing,z=z,physical=physical,shading=shading,albedo=albedo,sphere=sphere,glossy=glossy,center=c,kind=kind,range_truth=zz if kind=='false_range_twin' else z)
def sphere_hit(p,d,center,r):
    q=p-np.asarray(center);b=q@d;c=np.sum(q*q,axis=-1)-r*r;disc=b*b-c
    return (disc>0)&(b<0)&((-b+np.sqrt(np.maximum(disc,0)))>1e-6)
def render(cfg,s,l,c):
    sh=s['shading'];nd=sh@l;seen=(s['physical']@c)>0
    block=np.zeros_like(seen)
    if s['sphere']:
        pts=np.stack((s['x'],s['y'],s['z']),axis=-1);ctr,r=s['sphere'];block=sphere_hit(pts,l,ctr,r);seen&=~sphere_hit(pts,c,ctr,r)
    h=unit(l+c)
    intensity=s['albedo']*(cfg['ambient']+cfg['diffuse']*np.maximum(nd,0)*(~block))+s['glossy']*np.maximum(sh@h,0)**22*(nd>0)*(~block)
    return intensity,seen
def observations(cfg,s,seed,rep,arm):
    ls=unit(cfg['light_directions']);k=len(ls)
    if s['kind']=='equal_elevation':
        angles=np.arange(k)*2*np.pi/k;ls=unit(np.column_stack((np.cos(angles),np.sin(angles),np.ones(k))))
    if arm==cfg['arms'][0]:
        ls=np.repeat(ls[:1],k,axis=0);ang=np.arange(k)*2*np.pi/k;cam=unit(np.column_stack((.35*np.cos(ang),.35*np.sin(ang),np.ones(k))))
    else:cam=np.repeat([[0.,0.,1.]],k,axis=0)
    true_ls=ls.copy()
    if s['kind']=='rotated_light_error':
        a=np.deg2rad(28);rot=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        true_ls=ls@rot.T
    n=cfg['grid_size'];rng=np.random.default_rng(np.random.SeedSequence([seed,rep,67]))
    noise=rng.uniform(-.00025,.00025,(k,n,n));values=[];masks=[]
    for i,(l,c) in enumerate(zip(true_ls,cam)):
        val,m=render(cfg,s,l,c);val=val+noise[i]
        if s['kind']=='missing_center':m&=((s['x']-s['center'][0])**2+(s['y']-s['center'][1])**2>.19**2)
        if s['kind']=='registration_shift':
            shift=[-2,1,2,-1,0,1,-1,0][i];val=np.roll(val,shift,axis=1);m=np.roll(m,shift,axis=1)
            if shift>0:m[:,:shift]=False
            if shift<0:m[:,shift:]=False
        values.append(val);masks.append(m)
    y,x=np.indices((n,n));rv=((x+2*y)%7)==0
    rz=s['range_truth']+rng.uniform(-.0005,.0005,(n,n))
    return dict(lights=ls,radiance=np.array(values),valid=np.array(masks),spacing=np.array(s['spacing']),
                range_z=np.where(rv,rz,np.nan),range_valid=rv,certified=np.array(s['kind']!='uncertified_light'))
def gates(cfg):return Gates(**{k:cfg[k] for k in Gates.__dataclass_fields__})
def build(cfg,root,seed,reps):
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir();key=[]
    order=[(r,k) for r in range(reps) for k in cfg['cases']];np.random.default_rng(seed+8).shuffle(order)
    for i,(r,k) in enumerate(order):
        name=f'case-{i:03d}';s=setup(cfg,seed,r,k);key.append(dict(case=name,rep=r,kind=k))
        for arm in cfg['arms']:np.savez_compressed(root/'inputs'/f'{name}-{arm}.npz',**observations(cfg,s,seed,r,arm))
    dump(root/'answer-key.json',dict(seed=seed,key=key));dump(root/'input-seal.json',manifest(root/'inputs'))
    dump(root/'protocol-seal.json',dict(protocol=cfg_hash(cfg),key=sha(root/'answer-key.json')))
def predict(cfg,root):
    require(cfg_hash(cfg)==load(root/'protocol-seal.json')['protocol'],'changed protocol')
    require(manifest(root/'inputs')==load(root/'input-seal.json'),'changed inputs')
    out=root/'predictions';out.mkdir(exist_ok=False)
    for f in sorted((root/'inputs').glob('*.npz')):
        with np.load(f,allow_pickle=False) as z:
            d=dict(z);d['certified']=bool(d['certified'].item());d['spacing']=float(d['spacing'].item());p=infer(**d,gates=gates(cfg))
        np.savez_compressed(out/f.name,**p)
    dump(root/'prediction-seal.json',manifest(out))
def angle(a,b):
    return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1)))
def scalar(v):return float(v) if np.isfinite(v) else None
def measure(cfg,s,p):
    ok=p['point_state']==NORMAL_OK;shape=int(p['shape']);actual=relief_class(detrend(s['z'],s['spacing']),cfg['relief_threshold'])
    n=int(ok.sum());mae_phy=float(angle(p['normal'][ok],s['physical'][ok]).mean()) if n else None
    mae_sh=float(angle(p['normal'][ok],s['shading'][ok]).mean()) if n else None
    albedo=float(np.abs(p['albedo'][ok]-s['albedo'][ok]).mean()) if n else None
    errs=[];den=0
    for l in unit(cfg['holdout_lights']):
        ref,seen=render(cfg,s,l,np.array([0.,0,1.]));m=ok&seen
        if m.any():
            fitted=p['albedo'][m]*(cfg['ambient']+cfg['diffuse']*np.maximum(p['normal'][m]@l,0))
            flat=p['albedo'][m]*(cfg['ambient']+cfg['diffuse']*l[2])
            errs.append([np.abs(fitted-ref[m]).sum(),np.abs(flat-ref[m]).sum()]);den+=m.sum()
    depth_error=None;peak_truth=float(np.max(np.abs(detrend(s['z'],s['spacing']))));peak_fit=None
    if np.isfinite(p['height']).all():
        rel=s['z']-s['z'][rim_mask(s['z'].shape[0])].mean()
        depth_error=float(np.sqrt(np.mean((p['height']-rel)**2)));peak_fit=float(np.max(np.abs(detrend(p['height'],s['spacing']))))
    return dict(shape=SHAPE_NAMES[shape],truth_shape=SHAPE_NAMES[actual],correct_shape=shape==actual,range_state=RANGE_NAMES[int(p['range_state'])],
        range_error=scalar(p['range_error']),fit_points=n,total_points=ok.size,physical_normal_mae_deg=mae_phy,shading_normal_mae_deg=mae_sh,
        intrinsic_albedo_mae=albedo,novel_mae=float(np.sum(errs,axis=0)[0]/den) if den else None,flat_novel_mae=float(np.sum(errs,axis=0)[1]/den) if den else None,
        novel_samples=int(den),relative_height_rmse=depth_error,true_peak_relief=peak_truth,inferred_peak_relief=peak_fit,curl_rms=scalar(p['curl_rms']),
        gradient_residual=scalar(p['gradient_residual']),point_states={k:int((p['point_state']==i).sum()) for i,k in enumerate(POINT_NAMES)},authorized=bool(p['authorized']))
def gray(v,m):
    rgb=np.repeat(np.uint8(np.rint(255*np.clip(v,0,1)**(1/2.2)))[...,None],3,axis=-1);rgb[~m]=[85,103,119];return rgb
def normals_map(v):
    m=np.isfinite(v).all(axis=-1);rgb=np.uint8(np.rint(np.clip((np.nan_to_num(v)+1)*.5,0,1)*255));rgb[~m]=[85,103,119];return rgb
def height_map(z,scale=.16):
    m=np.isfinite(z);u=np.clip(np.nan_to_num(z)/scale,-1,1);base=np.array([233.,235.,233.]);lo=np.array([38.,99.,171.]);hi=np.array([205.,89.,51.]);rgb=base+np.abs(u)[...,None]*(np.where((u>=0)[...,None],hi,lo)-base)
    rgb[~m]=[85,103,119];return rgb.astype(np.uint8)
def atlas(cfg,s,p,d,path):
    a,b=d['radiance'][:2];m,mm=d['valid'][:2]
    h=detrend(p['height'],s['spacing']) if np.isfinite(p['height']).all() else p['height']
    maps=[gray(a,m),gray(b,mm),normals_map(p['normal']),height_map(detrend(s['z'],s['spacing'])),height_map(h)]
    Image.fromarray(np.concatenate(maps,axis=1)).save(path)
def score(cfg,root):
    require(load(root/'protocol-seal.json')==dict(protocol=cfg_hash(cfg),key=sha(root/'answer-key.json')),'changed protocol/key')
    require(manifest(root/'inputs')==load(root/'input-seal.json'),'changed inputs')
    require(manifest(root/'predictions')==load(root/'prediction-seal.json'),'changed predictions')
    key=load(root/'answer-key.json');seed=key['seed'];rows=[];out=root/'images';out.mkdir(exist_ok=False)
    idx={(e['rep'],e['kind']):e['case'] for e in key['key']}
    for e in key['key']:
        s=setup(cfg,seed,e['rep'],e['kind'])
        for arm in cfg['arms']:
            with np.load(root/'predictions'/f"{e['case']}-{arm}.npz",allow_pickle=False) as p:
                rows.append({**e,'arm':arm,**measure(cfg,s,p)})
                if arm==cfg['arms'][1] and e['rep']==0:
                    with np.load(root/'inputs'/f"{e['case']}-{arm}.npz",allow_pickle=False) as d:atlas(cfg,s,p,d,out/f"{e['kind']}.png")
    twins=[]
    for r in sorted(set(e['rep'] for e in key['key'])):
        for k in ('normal_map_twin','false_range_twin','depth_offset_twin'):
            if (r,k) not in idx or (r,'raised_bump') not in idx:continue
            for arm in cfg['arms']:
                a=idx[(r,'raised_bump')]+'-'+arm+'.npz';b=idx[(r,k)]+'-'+arm+'.npz'
                with np.load(root/'inputs'/a) as x,np.load(root/'inputs'/b) as y:
                    same=all(np.array_equal(x[f],y[f],equal_nan=True) for f in x.files if f not in ['range_z','range_valid'])
                with np.load(root/'predictions'/a) as x,np.load(root/'predictions'/b) as y:
                    equal=all(np.array_equal(x[f],y[f],equal_nan=True) for f in x.files if f not in ['range_state','range_error'])
                twins.append(dict(rep=r,kind=k,arm=arm,identical_optical_inputs=same,identical_optical_predictions=equal))
    groups=defaultdict(list)
    for r in rows:groups[(r['kind'],r['arm'])].append(r)
    summary=[]
    for (kind,arm),rs in sorted(groups.items()):
        a=dict(kind=kind,arm=arm,cases=len(rs),truth=[r['truth_shape'] for r in rs],shape_counts={k:sum(r['shape']==k for r in rs) for k in SHAPE_NAMES},
               correct_shape=sum(r['correct_shape'] for r in rs),range_counts={k:sum(r['range_state']==k for r in rs) for k in RANGE_NAMES},
               fit_points=sum(r['fit_points'] for r in rs),total_points=sum(r['total_points'] for r in rs),point_states={k:sum(r['point_states'][k] for r in rs) for k in POINT_NAMES},
               authorized=sum(r['authorized'] for r in rs))
        for name,weight in [('physical_normal_mae_deg','fit_points'),('shading_normal_mae_deg','fit_points'),('intrinsic_albedo_mae','fit_points'),('novel_mae','novel_samples'),('flat_novel_mae','novel_samples')]:
            valid=[r for r in rs if r[name] is not None];den=sum(r[weight] for r in valid);a[name]=sum(r[name]*r[weight] for r in valid)/den if den else None
        for name in ['relative_height_rmse','true_peak_relief','inferred_peak_relief','curl_rms','gradient_residual']:
            valid=[r[name] for r in rs if r[name] is not None];a[name]=float(np.mean(valid)) if valid else None
        summary.append(a)
    dump(root/'measurements.json',dict(scenes=len(key['key']),arms=len(rows),twins=twins,summary=summary,per_case=rows))
def main():
    a=argparse.ArgumentParser();a.add_argument('--protocol',type=Path,required=True);a.add_argument('--root',type=Path,required=True);a.add_argument('--mode',choices=['build','predict','score','all'],required=True);a.add_argument('--development',action='store_true');v=a.parse_args();cfg=load(v.protocol);tag='development' if v.development else 'fresh'
    if v.mode in ('build','all'):build(cfg,v.root,cfg[tag+'_seed'],cfg[tag+'_reps'])
    if v.mode in ('predict','all'):predict(cfg,v.root)
    if v.mode in ('score','all'):score(cfg,v.root)
if __name__=='__main__':main()
