"""Frozen synthetic NS.30/31 -> NS.13 mesh brush experiment, separate oracle/scoring."""
from pathlib import Path
import argparse,hashlib,json
from collections import Counter
import numpy as np
from PIL import Image
from negative_space_ns11 import load,topology,sha
from negative_space_ns12 import digest,EPS
from negative_space_ns12_trial import slab,oracle
from negative_space_ns13_trial import glb
from negative_space_ns13 import SceneIndex,normals
from negative_space_ns31 import unit
from negative_space_ns32 import prepare,stage,holdout_request

def dump(p,x):Path(p).write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def manifest(p):return {f.relative_to(p).as_posix():sha(f.read_bytes()) for f in sorted(p.rglob('*')) if f.is_file()}
def cfg_hash(c):return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def compact(x,y,c,r,a):
    v=a*np.maximum(1-((x-c[0])**2+(y-c[1])**2)/r**2,0)**3
    return np.where(abs(v)>=.004,v,0.)
def fixture(cfg,seed,rep,kind):
    n=cfg['mesh_grid'];pn=cfg['patch_grid'];off=(n-pn)//2;step=cfg['spacing'];ax=(np.arange(n)-n//2)*step
    x,y=np.meshgrid(ax,ax);rng=np.random.default_rng(np.random.SeedSequence([seed,rep]))
    base=.04+rng.uniform(-.04,.04)*x+rng.uniform(-.025,.025)*y
    c=rng.uniform(-.025,.025,2);a=float(rng.uniform(.10,.125));w=float(rng.uniform(.47,.52))
    bump=compact(x,y,c,w,a);dent=-bump
    src=base.copy();true=base.copy();shading=base.copy();metric=base.copy()
    if kind in ['add_bump','painted_bump','missing_metric','uncertified_light','protected_halo','same_lineage','generated_range','missing_response','missing_holdout','registration_shift']:
        true+=bump;shading=true.copy();metric=true.copy()
    elif kind=='cut_dent':true+=dent;shading=true.copy();metric=true.copy()
    elif kind=='flatten_bump':src+=bump
    elif kind=='fill_dent':src+=dent
    elif kind=='mixed_relief':
        true+=compact(x,y,(-.26,0),.38,.065)+compact(x,y,(.26,0),.38,-.065);shading=true.copy();metric=true.copy()
    elif kind.startswith('normal_map'):
        shading+=bump
        if kind!='normal_map_honest':metric+=bump
    elif kind=='metric_offset':
        true+=bump+.065;shading=true.copy();metric=true.copy()
    elif kind=='outside_scope':
        true+=compact(x,y,(.69,.02),.40,.115);shading=true.copy();metric=true.copy()
    v,f,cells=slab(ax,ax,lambda x,y:src,-.48);nv=n*n
    tv=v.copy();tv[:nv,2]=true.ravel();sv=v.copy();sv[:nv,2]=shading.ravel();mv=v.copy();mv[:nv,2]=metric.ravel()
    theta=float(rng.uniform(-.35,.35));ang=float(rng.uniform(-.12,.12));ct,st=np.cos(theta),np.sin(theta);ca,sa=np.cos(ang),np.sin(ang)
    basis=np.array([[ct,-st,0],[st,ct,0],[0,0,1.]])@np.array([[1.,0,0],[0,ca,-sa],[0,sa,ca]])
    scale=[.5,1.,2.][rep%3];origin=rng.uniform(-.08,.08,3)*scale
    def world(v):return (v*scale@basis.T+origin).astype('<f4').astype(float)
    v,tv,sv,mv=map(world,(v,tv,sv,mv));raw=glb(v,f)
    grid=np.arange(n*n).reshape(n,n)[off:off+pn,off:off+pn];patch=sorted([k for i,j,a,b in cells if off<=i<off+pn-1 and off<=j<off+pn-1 for k in (a,b)])
    prot=[int(np.flatnonzero(np.isin(f,[n//2*n+n//2]).any(1))[0])] if kind=='protected_halo' else []
    reg={k:dict(lineage=k+'-synthetic',verified=True,modality='calibrated_optical' if k=='optical' else 'simulated_range') for k in ['optical','metric','range_b','range_c','holdout']}
    if kind=='same_lineage':reg['range_c']['lineage']=reg['range_b']['lineage']
    if kind=='generated_range':reg['metric']['modality']='generated_reference'
    meta=dict(schema='ns32-packet-v1',source_sha256=sha(raw),origin=origin.tolist(),basis=basis.tolist(),scale=scale,grid_ids=grid.ravel().tolist(),patch_faces=patch,protected_faces=prot,registry=reg)
    # Synthetic linear scalar photometry deliberately independent of the GLB's
    # carried RGB/UV/image payloads, which remain byte-exact as preservation controls.
    albedo=np.full((pn,pn),float(rng.uniform(.55,.64)));target_albedo=albedo.copy()
    if kind in ('painted_bump','paint_only'):
        xx,yy=x.ravel()[grid],y.ravel()[grid];target_albedo[(abs(xx-.07*np.sin(4*yy))<.09)&(abs(yy)<.65)]-=.25
    sn=(normals(sv,f)[grid]@basis);lights=unit(cfg['lights'])
    rad=target_albedo[None]*(cfg['ambient']+cfg['diffuse']*np.maximum(np.einsum('kc,ijc->kij',lights,sn),0))
    rad+=rng.uniform(-.00010,.00010,rad.shape)
    valid=np.ones_like(rad,bool)
    if kind=='registration_shift':
        for i,shift in enumerate([-2,1,2,-1,0,1,-1,0]):
            rad[i]=np.roll(rad[i],shift,axis=1);valid[i]=np.roll(valid[i],shift,axis=1)
            if shift>0:valid[i,:,:shift]=False
            if shift<0:valid[i,:,shift:]=False
    metric_z=((mv-origin)@basis/scale)[grid,2];metric_valid=np.ones_like(metric_z,bool)
    if kind=='missing_metric':metric_valid[pn//2,pn//2]=False
    mat_valid=np.indices((pn,pn)).sum(0)%5==0
    data=dict(lights=lights,radiance=rad,valid=valid,metric_z=np.where(metric_valid,metric_z,np.nan),metric_valid=metric_valid,
              source_albedo=albedo,material_witness=np.where(mat_valid,target_albedo,np.nan),material_valid=mat_valid,certified=np.array(kind!='uncertified_light'))
    return raw,meta,data,dict(positions=tv,faces=f,fake_positions=mv)

def build(cfg,root,seed,reps):
    root.mkdir(parents=True,exist_ok=False)
    for d in ('public','truth'):(root/d).mkdir()
    keys=[];order=[(r,k) for r in range(reps) for k in cfg['cases']];np.random.default_rng(seed+11).shuffle(order)
    for i,(rep,kind) in enumerate(order):
        name=f'case-{i:03d}';raw,meta,data,truth=fixture(cfg,seed,rep,kind)
        (root/'public'/f'{name}.glb').write_bytes(raw);dump(root/'public'/f'{name}.json',meta);np.savez_compressed(root/'public'/f'{name}.npz',**data)
        np.savez_compressed(root/'truth'/f'{name}.npz',**truth);keys.append(dict(case=name,kind=kind,rep=rep))
    dump(root/'answer-key.json',dict(seed=seed,key=keys));dump(root/'input-seal.json',dict(protocol=cfg_hash(cfg),public=manifest(root/'public'),truth=manifest(root/'truth'),key=sha((root/'answer-key.json').read_bytes())))
def verify_public(cfg,root):
    seal=read(root/'input-seal.json');require(seal['protocol']==cfg_hash(cfg) and seal['public']==manifest(root/'public'),'changed protocol/public packet')
def verify_truth(root):
    seal=read(root/'input-seal.json');require(seal['truth']==manifest(root/'truth') and seal['key']==sha((root/'answer-key.json').read_bytes()),'changed truth/key')
def propose(cfg,root):
    verify_public(cfg,root);out=root/'plans';out.mkdir(exist_ok=False)
    for path in sorted((root/'public').glob('*.glb')):
        name=path.stem;index=SceneIndex(load(path));meta=read(root/'public'/f'{name}.json')
        with np.load(root/'public'/f'{name}.npz',allow_pickle=False) as d:p=prepare(index,meta,dict(d),cfg)
        dump(out/f'{name}.json',p)
    dump(root/'plan-seal.json',manifest(out))
def ray_value(v,f,row,scale):
    a=oracle(v,f,np.asarray(row['point']),np.asarray(row['direction']))
    return float(a/scale) if a is not None else None
def responses(cfg,root):
    verify_public(cfg,root);verify_truth(root);require(read(root/'plan-seal.json')==manifest(root/'plans'),'changed plans')
    out=root/'responses';out.mkdir(exist_ok=False)
    for e in read(root/'answer-key.json')['key']:
        name=e['case'];p=read(root/'plans'/f'{name}.json')
        if p['status']!='requested':continue
        req=p['request'];h=p['holdout_request'];kind=e['kind'];scale=req['scale']
        with np.load(root/'truth'/f'{name}.npz') as t:
            v=t['positions'];f=t['faces'];fake=t['fake_positions'];rs=[]
            for i,row in enumerate(req['rows']):
                # independent oracle on truth. Deliberate false-channel stress:
                # one false family, shared false proposal ranges, then false holdout.
                false=(kind=='normal_map_one_false' and i%2==0) or kind in ('normal_map_shared_false','normal_map_all_false')
                z=ray_value(fake if false else v,f,row,scale)
                if kind=='missing_response' and i==0:z=None
                rs.append(dict(index=i,family=row['family'],range=z,uncertainty=EPS))
            hv=[ray_value(fake if kind=='normal_map_all_false' else v,f,r,h['scale']) for r in h['rows']]
            if kind=='missing_holdout':hv[0]=None
        dump(out/f'{name}.json',dict(response=dict(schema='ns13-response-v1',request_sha256=digest(req),rows=rs),holdout=dict(schema='ns32-holdout-response-v1',request_sha256=digest(h),lineage=h['lineage'],values=hv)))
    dump(root/'response-seal.json',manifest(out))
def previews(cfg,root):
    verify_public(cfg,root);require(read(root/'plan-seal.json')==manifest(root/'plans'),'changed plans');require(read(root/'response-seal.json')==manifest(root/'responses'),'changed responses')
    out=root/'previews';out.mkdir(exist_ok=False)
    for file in sorted((root/'plans').glob('*.json')):
        name=file.stem;p=read(file);idx=SceneIndex(load(root/'public'/f'{name}.glb'));meta=read(root/'public'/f'{name}.json')
        r=read(root/'responses'/f'{name}.json') if p['status']=='requested' else dict(response=None,holdout=None)
        with np.load(root/'public'/f'{name}.npz',allow_pickle=False) as d:rec,raw=stage(idx,meta,dict(d),cfg,p,r['response'],r['holdout'])
        dump(out/f'{name}.json',rec)
        if raw is not None:(out/f'{name}.conditional.glb').write_bytes(raw)
    dump(root/'preview-seal.json',manifest(out))
def verify_bytes(index,cand,rec):
    br=rec['brush_receipt'];m=np.array(br['changed_vertices']);ns=np.array(br['normal_vertices']);s=index.s
    require(np.array_equal(s.faces,cand.faces),'connectivity changed')
    require(topology(s.positions,s.faces)==topology(cand.positions,cand.faces),'topology changed')
    require(s.document['images']==cand.document['images'] and s.document['materials']==cand.document['materials'],'material metadata changed')
    diff=np.flatnonzero(np.frombuffer(s.binary,'u1')!=np.frombuffer(cand.binary,'u1'))
    allowed=np.r_[np.ravel(index.pos[0]+12*m[:,None]+np.arange(12)),np.ravel(index.norm[0]+12*ns[:,None]+np.arange(12))]
    require(np.isin(diff,allowed).all(),'out-of-scope vertex/attribute bytes changed')
    keep=np.setdiff1d(np.arange(len(s.positions)),m);require(np.array_equal(s.positions[keep],cand.positions[keep]),'out-of-scope positions changed')
    return len(m),len(ns),len(diff),len(keep)
def score(cfg,root):
    verify_public(cfg,root);verify_truth(root)
    for key in ['plan','response','preview']:
        require(read(root/f'{key}-seal.json')==manifest(root/(key+'s')),'changed '+key)
    rows=[]
    for e in read(root/'answer-key.json')['key']:
        name=e['case'];p=read(root/'plans'/f'{name}.json');rec=read(root/'previews'/f'{name}.json');idx=SceneIndex(load(root/'public'/f'{name}.glb'));meta=read(root/'public'/f'{name}.json')
        with np.load(root/'truth'/f'{name}.npz') as t:
            truth=t['positions'];scale=meta['scale'];old=float(np.max(np.linalg.norm(idx.v-truth,axis=1))/scale)
            row=dict(**e,scale=scale,plan_status=p['status'],status=rec['status'],reason=rec['reason'],diagnostics=p['diagnostics'],source_error=old,authorized=rec['authorized'],conditional=rec['conditional'],rollback_exact=rec['rollback_exact'])
            if rec['conditional']:
                cand=load(root/'previews'/f'{name}.conditional.glb')
                m,ns,b,keep=verify_bytes(idx,cand,rec);err=float(np.max(np.linalg.norm(cand.positions-truth,axis=1))/scale)
                row.update(moved_vertices=m,normal_vertices=ns,changed_binary_bytes=b,unchanged_vertices=keep,preview_error=err,correct=err<=5e-6 and old>5e-6,
                           request_samples=len(p['request']['rows']),holdout=rec['holdout'])
        rows.append(row)
    counts=Counter(r['status'] for r in rows);eligible=[r for r in rows if r['status']=='unapproved_preview']
    summary=dict(cases=len(rows),counts=dict(counts),requested=sum(r['plan_status']=='requested' for r in rows),conditional=sum(r['conditional'] for r in rows),
                 correct_previews=sum(r.get('correct',False) for r in eligible),wrong_previews=sum(not r.get('correct',False) for r in eligible),
                 correct_conditional=sum(r.get('correct',False) for r in rows if r['conditional']),wrong_conditional=sum(not r.get('correct',False) for r in rows if r['conditional']),
                 exact_rollbacks=sum(r['conditional'] and r['rollback_exact'] for r in rows),authorization=sum(r['authorized'] for r in rows))
    dump(root/'measurements.json',dict(summary=summary,rows=rows))
def main():
    a=argparse.ArgumentParser();a.add_argument('--protocol',type=Path,required=True);a.add_argument('--root',type=Path,required=True);a.add_argument('--mode',choices=['build','propose','respond','preview','score','all'],required=True);a.add_argument('--development',action='store_true');v=a.parse_args();cfg=read(v.protocol);tag='development' if v.development else 'fresh'
    if v.mode in ('build','all'):build(cfg,v.root,cfg[tag+'_seed'],cfg[tag+'_reps'])
    if v.mode in ('propose','all'):propose(cfg,v.root)
    if v.mode in ('respond','all'):responses(cfg,v.root)
    if v.mode in ('preview','all'):previews(cfg,v.root)
    if v.mode in ('score','all'):score(cfg,v.root)
if __name__=='__main__':main()
