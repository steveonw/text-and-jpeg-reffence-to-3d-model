"""Frozen analytic radiometry control trial. Orthographic source-correspondence samples, not photographs."""
import argparse,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from negative_space_ns30 import (Gates, classify, unit, NAMES, WITNESSES, DIFFUSE_CANDIDATE, CORROBORATED, CONTRADICTED)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
def manifest(p):
    return {f.relative_to(p).as_posix():sha(f) for f in sorted(p.rglob('*')) if f.is_file()}
def load(p):return json.loads(Path(p).read_text())
def cfg_hash(cfg):return hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def grid(cfg):
    n=cfg['grid_size'];x,y=np.meshgrid(np.linspace(-.83,.83,n),np.linspace(.83,-.83,n))
    return x.ravel(),y.ravel()
def shape(x,y,curv,bump,center):
    # Curved dome plus a Gaussian raised/recessed defect. Analytic gradients.
    cx,cy=center;dx=x-cx;dy=y-cy;w=.22
    exp=np.exp(-(dx*dx+dy*dy)/(2*w*w))
    z=-curv*(x*x+y*y)+bump*exp
    zx=-2*curv*x-bump*dx/w**2*exp;zy=-2*curv*y-bump*dy/w**2*exp
    return np.column_stack((x,y,z)),unit(np.column_stack((-zx,-zy,np.ones(len(x)))))
def sphere_hit(p,d,center,r):
    q=p-np.asarray(center);b=q@d;c=np.sum(q*q,axis=1)-r*r
    disc=b*b-c
    return (disc>0)&((-b+np.sqrt(np.maximum(disc,0)))>.00001)&(b<0)
def setup(cfg,seed,rep,kind):
    x,y=grid(cfg);rng=np.random.default_rng(np.random.SeedSequence([seed,rep]))
    curvature=float(rng.uniform(.10,.22)); center=rng.uniform(-.13,.13,2)
    base=float(rng.uniform(.52,.65)); line_x=center[0]+.13*np.sin(4*y+center[1])
    thin=kind=='thin_paint';mark=(np.abs(x-line_x)<(.030 if thin else .082))&(np.abs(y)<.72)
    if kind=='limited_illumination':curvature=0.
    p,n=shape(x,y,curvature,0,center)
    bump=(.12 if kind=='raised_bump' else -.12 if kind=='recessed_dent' else 0)
    tp,tn=shape(x,y,curvature,bump,center)
    original=np.full(len(x),base);albedo=original.copy()
    paint=kind in ['dark_paint','bright_paint','thin_paint','mixed_paint_shadow','occluded_paint','limited_illumination','uncertified_lighting','registration_shift']
    if paint:albedo[mark]=base+(.24 if kind=='bright_paint' else -.34)
    effective=albedo.copy()
    if kind in ['attenuation_twin','false_material_witness']:effective[mark]=base-.34
    blocker=None
    if kind=='cast_shadow':blocker=(np.array([center[0]+.22,center[1]+.03,.44]),.19)
    if kind=='mixed_paint_shadow':blocker=(np.array([center[0]+.28,center[1]-.19,.41]),.16)
    if kind=='occluded_paint':blocker=(np.array([center[0]+.02,center[1]+.03,.42]),.21)
    spec=np.exp(-((x-center[0])**2+(y-center[1])**2)/(.42**2))*.42 if kind=='glossy' else np.zeros(len(x))
    return dict(x=x,y=y,source=p,source_normals=n,target=tp,target_normals=tn,source_albedo=original,albedo=albedo,effective=effective,blocker=blocker,spec=spec,mark=mark,kind=kind)
def calibrated_lights(cfg,kind):
    ls=unit(cfg['light_directions'])
    if kind=='limited_illumination':
        az=np.arange(len(ls))*2*np.pi/len(ls);ls=unit(np.column_stack((.65*np.cos(az),.65*np.sin(az),np.ones(len(ls)))))
    return ls
def render(cfg,s,light,camera):
    # Linear radiometric model: ambient + Lambertian direct. Sphere casts a
    # shadow iff a forward ray intersects it. Add an explicit glossy half-vector
    # lobe; no global illumination, interreflection, sensor tone curve or pixels.
    p=s['target'];n=s['target_normals'];albedo=s['effective']
    assert np.isfinite(p).all()
    nl=np.maximum(n@light,0)
    shadow=np.zeros(len(p),bool);seen=(n@camera)>0
    if s['blocker']:
        center,r=s['blocker'];shadow=sphere_hit(p,light,center,r);seen &= ~sphere_hit(p,camera,center,r)
    h=unit(light+camera)
    glossy=s['spec']*np.maximum(n@h,0)**24*(nl>0)*(~shadow)
    rad=albedo*(cfg['ambient']+cfg['diffuse']*nl*(~shadow))+glossy
    return rad,seen,shadow
def observations(cfg,s,seed,rep,arm):
    ls=calibrated_lights(cfg,s['kind']);cams=unit(cfg['camera_directions'])
    if arm=='moving_camera_fixed_light':ls=np.repeat(ls[:1],len(ls),axis=0)
    else:cams=np.repeat(cams[:1],len(ls),axis=0)
    actual=ls.copy()
    if s['kind']=='unreported_light_error':
        a=np.deg2rad(29);rot=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        actual=ls@rot.T
    rows=[];valid=[]
    noise=np.random.default_rng(np.random.SeedSequence([seed,rep,732])).uniform(-.0007,.0007,(len(ls),len(s['x'])))
    for i,(l,c) in enumerate(zip(actual,cams)):
        v,m,_=render(cfg,s,l,c);v=v+noise[i]
        if s['kind']=='registration_shift':
            # Deliberately unreported integer reference-coordinate shift.
            n=cfg['grid_size'];shift=[-2,0,2,-1,1,0][i]
            v=np.roll(v.reshape(n,n),shift,axis=1).ravel();m=np.roll(m.reshape(n,n),shift,axis=1)
            if shift>0:m[:,:shift]=False
            if shift<0:m[:,shift:]=False
            m=m.ravel()
        rows.append(v);valid.append(m)
    # Sparse, calibrated independent material reference (simulated sensor).
    # The corrupted-witness control intentionally claims false reflectance.
    wm=(np.arange(len(s['x']))+np.arange(len(s['x']))//cfg['grid_size'])%4==0
    w=s['effective'] if s['kind']=='false_material_witness' else s['albedo']
    return dict(normals=s['source_normals'],source_albedo=s['source_albedo'],lights=ls,radiance=np.array(rows),valid=np.array(valid),
                witness=np.where(wm,w,np.nan),witness_valid=wm,certified=np.array(s['kind']!='uncertified_lighting'))
def build(cfg,root,seed,reps):
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    order=[(r,k) for r in range(reps) for k in cfg['cases']]
    np.random.default_rng(seed+10).shuffle(order);key=[]
    for i,(r,k) in enumerate(order):
        name=f'case-{i:03d}';s=setup(cfg,seed,r,k);key.append(dict(case=name,rep=r,kind=k))
        for arm in cfg['arms']:np.savez_compressed(root/'inputs'/f'{name}-{arm}.npz',**observations(cfg,s,seed,r,arm))
    dump(root/'answer-key.json',dict(seed=seed,key=key));dump(root/'input-seal.json',manifest(root/'inputs'))
    dump(root/'protocol-seal.json',dict(protocol=cfg_hash(cfg),key=sha(root/'answer-key.json')))
def gates(cfg):return Gates(**{k:cfg[k] for k in Gates.__dataclass_fields__})
def predict(cfg,root):
    assert cfg_hash(cfg)==load(root/'protocol-seal.json')['protocol'],'changed protocol'
    assert manifest(root/'inputs')==load(root/'input-seal.json'),'changed inputs'
    out=root/'predictions';out.mkdir(exist_ok=False)
    for f in sorted((root/'inputs').glob('*.npz')):
        with np.load(f,allow_pickle=False) as data:
            p=classify(**{**dict(data),'certified':bool(data['certified'].item())},gates=gates(cfg))
        np.savez_compressed(out/f.name,**p)
    dump(root/'prediction-seal.json',manifest(out))
def metrics(cfg,s,p):
    source=s['source_albedo'];truth=s['albedo'];true=np.abs(truth-source)>=cfg['material_delta']
    cand=p['state']==DIFFUSE_CANDIDATE;confirmed=cand&(p['witness_state']==CORROBORATED);blocked=cand&(p['witness_state']==CONTRADICTED)
    naive=np.abs(p['naive_albedo']-source)>=cfg['material_delta']
    effective=np.where(np.isfinite(p['naive_albedo']),p['naive_albedo'],source)
    cols=[source,effective,p['preview_albedo'],p['corroborated_albedo']]
    sums=np.zeros(4);denom=0
    for l,c in zip(unit(cfg['holdout_lights']),unit(cfg['holdout_cameras'])):
        ref,m,_=render(cfg,s,l,c);q=cfg['ambient']+cfg['diffuse']*np.maximum(s['source_normals']@l,0)
        denom+=m.sum()
        sums += [np.abs(q[m]*a[m]-ref[m]).sum() for a in cols]
    return dict(true=int(true.sum()),naive_true=int((naive&true).sum()),naive_false=int((naive&~true).sum()),
                candidate_true=int((cand&true).sum()),candidate_false=int((cand&~true).sum()),
                corroborated_true=int((confirmed&true).sum()),corroborated_false=int((confirmed&~true).sum()),
                contradicted=int(blocked.sum()),state_counts={k:int((p['state']==i).sum()) for i,k in enumerate(NAMES)},
                novel_mae=[float(x/denom) for x in sums],novel_samples=int(denom))
def image_map(v,m,n):
    # Display-only gamma on analytical sample maps, missing values gray.
    gray=np.uint8(np.rint(255*np.clip(v,0,1)**(1/2.2))).reshape(n,n)
    rgb=np.repeat(gray[...,None],3,axis=-1);rgb[~m.reshape(n,n)]=[80,95,110]
    return Image.fromarray(rgb)
def score(cfg,root):
    assert load(root/'protocol-seal.json')==dict(protocol=cfg_hash(cfg),key=sha(root/'answer-key.json')),'changed protocol or answer key'
    assert manifest(root/'inputs')==load(root/'input-seal.json'),'changed inputs'
    assert manifest(root/'predictions')==load(root/'prediction-seal.json'),'changed predictions'
    key=load(root/'answer-key.json');seed=key['seed'];rows=[];twins=[];index={(e['rep'],e['kind']):e['case'] for e in key['key']}
    out=root/'images';out.mkdir(exist_ok=False)
    for e in key['key']:
        s=setup(cfg,seed,e['rep'],e['kind'])
        for arm in cfg['arms']:
            stem=e['case']+'-'+arm
            with np.load(root/'predictions'/f'{stem}.npz',allow_pickle=False) as z:p=dict(z)
            rows.append({**e,'arm':arm,**metrics(cfg,s,p)})
            if arm==cfg['arms'][1] and e['rep']==0:
                n=cfg['grid_size'];ls=calibrated_lights(cfg,e['kind']);cols=[]
                for l in [ls[0],ls[2],ls[4]]:
                    v,m,_=render(cfg,s,l,np.array([0.,0,1.]));cols.append(image_map(v,m,n))
                cols+= [image_map(s['albedo'],np.ones(n*n,bool),n),image_map(p['preview_albedo'],np.ones(n*n,bool),n)]
                palette=np.array([[105,122,137],[100,100,100],[204,209,210],[28,155,120],[54,99,167],[230,169,71],[164,94,151],[90,80,80]],np.uint8)
                rgb=palette[p['state']].copy();rgb[p['witness_state']==CONTRADICTED]=[218,67,68];rgb[p['witness_state']==CORROBORATED]=[54,224,145]
                cols += [Image.fromarray(rgb.reshape(n,n,3))]
                atlas=Image.new('RGB',(n*len(cols),n))
                for j,im in enumerate(cols):atlas.paste(im,(j*n,0))
                atlas.save(out/f"{e['kind']}.png")
    for rep in sorted(set(e['rep'] for e in key['key'])):
        for arm in cfg['arms']:
            a=index[(rep,'dark_paint')];b=index[(rep,'attenuation_twin')]
            with np.load(root/'inputs'/f'{a}-{arm}.npz') as x,np.load(root/'inputs'/f'{b}-{arm}.npz') as y:
                identical=all(np.array_equal(x[k],y[k],equal_nan=True) for k in x.files if k not in ['witness','witness_valid'])
            with np.load(root/'predictions'/f'{a}-{arm}.npz') as x,np.load(root/'predictions'/f'{b}-{arm}.npz') as y:
                same=np.array_equal(x['state'],y['state']) and np.array_equal(x['effective_albedo'],y['effective_albedo'],equal_nan=True)
            twins.append(dict(rep=rep,arm=arm,identical_optical_inputs=identical,identical_diffuse_decisions=same))
    groups=defaultdict(list)
    for r in rows:groups[(r['kind'],r['arm'])].append(r)
    summary=[]
    for (kind,arm),rs in sorted(groups.items()):
        f={k:sum(r[k] for r in rs) for k in ['true','naive_true','naive_false','candidate_true','candidate_false','corroborated_true','corroborated_false','contradicted','novel_samples']}
        f['state_counts']={k:sum(r['state_counts'][k] for r in rs) for k in NAMES}
        f['novel_mae']=[sum(r['novel_mae'][i]*r['novel_samples'] for r in rs)/f['novel_samples'] for i in range(4)]
        summary.append(dict(kind=kind,arm=arm,**f))
    dump(root/'measurements.json',dict(cases=len(key['key']),matched_arms=len(rows),grid_size=cfg['grid_size'],novel_mae_columns=['original','naive','diffuse_preview','witness_only'],twins=twins,summary=summary,cases_detail=rows))
def main():
    a=argparse.ArgumentParser();a.add_argument('--protocol',type=Path,required=True);a.add_argument('--root',type=Path,required=True);a.add_argument('--mode',choices=['build','predict','score','all'],required=True);a.add_argument('--development',action='store_true');v=a.parse_args();cfg=load(v.protocol);tag='development' if v.development else 'fresh'
    if v.mode in ('build','all'):build(cfg,v.root,cfg[tag+'_seed'],cfg[tag+'_reps'])
    if v.mode in ('predict','all'):predict(cfg,v.root)
    if v.mode in ('score','all'):score(cfg,v.root)
if __name__=='__main__':main()
