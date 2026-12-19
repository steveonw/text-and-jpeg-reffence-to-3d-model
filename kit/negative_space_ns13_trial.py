"""Frozen synthetic test. Simulated geometry ranges, not real measurements."""
from pathlib import Path
import json,argparse,struct
import numpy as np
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest,EPS
from negative_space_ns12_trial import slab,glb as old_glb,oracle,write,read,freeze,check
from negative_space_ns13 import SceneIndex,request,preview,rollback,normals

FAMILIES=('add','cut','wrong','missing','protected_halo','thin_patch','custom_normal','obstacle','occluder','same_family','dense')
MODES={'wrong':('honest','one_false','shared_false'),'add':('honest','missing'),'missing':('missing',)}

def glb(v,f,custom=None):
    raw=bytearray(old_glb(v,f));js=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+js]);start=28+js+doc['bufferViews'][4]['byteOffset']
    n=normals(np.asarray(v,'<f4').astype(float),f).astype('<f4')
    if custom is not None:n[custom]=[1,0,0]
    raw[start:start+n.nbytes]=n.tobytes()
    return bytes(raw)

def fixture(family,seed=1302026):
    rng=np.random.default_rng(seed);n=370 if family=='dense' else 76
    x=(np.arange(n)-n//2)*.008;y=x.copy();center=n//2;scale=.04
    v,f,cells=slab(x,y,lambda x,y:.1*x-.07*y+.04*x*x-.03*y*y,-.06)
    target=center*n+center;delta=-.075 if family=='cut' else .075
    source=v.copy()
    if family!='wrong':source[target,2]-=delta*scale
    if family in ('obstacle','occluder'):
        # Detached box inside swept prism or above it (ray occlusion).
        bottom=-.002 if family=='obstacle' else .025
        ov,of,_=slab(np.array([-.012,.012]),np.array([-.012,.012]),lambda x,y:np.full_like(x,bottom+.003),bottom)
        if family=='occluder':ov[:,:2]+=[.009,.005]
        f=np.r_[f,of+len(v)];source=np.r_[source,ov];v=np.r_[v,ov]
    r=1 if family=='thin_patch' else 3
    patch=sorted([a for i,j,a,b in cells if center-r<=i<center+r and center-r<=j<center+r]+[b for i,j,a,b in cells if center-r<=i<center+r and center-r<=j<center+r])
    affected=np.flatnonzero(np.isin(f,[target]).any(1));halo=np.flatnonzero(np.isin(f,np.unique(f[affected])).any(1))
    z=rng.uniform(-.15,.15);c,s=np.cos(z),np.sin(z);basis=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    origin=np.array([.003,-.002,.001]);world=lambda a:(a@basis.T+origin).astype('<f4').astype(float)
    sv,tv=world(source),world(v)
    d=np.array([[.35,.18,1],[-.34,.22,1]]);d=(d/np.linalg.norm(d,axis=1)[:,None])@basis.T
    p=dict(origin=origin.tolist(),basis=basis.tolist(),scale=scale,patch_faces=patch,vertices=[target],protected_faces=[int(np.setdiff1d(halo,affected)[0])] if family=='protected_halo' else [],delta=[delta],max_displacement=.15,brush_center=[0.,0.],brush_radius=.55,directions=d.tolist(),families=['a','a' if family=='same_family' else 'b'])
    raw=glb(sv,f,target if family=='custom_normal' else None);p['source_sha256']=sha(raw)
    return raw,tv,f,p

def run(out,seed):
    out.mkdir(parents=True,exist_ok=False)
    for name in ('public','truth','requests','responses','previews'):(out/name).mkdir()
    pub,tr,rq,rp,pr=[out/n for n in ('public','truth','requests','responses','previews')]
    manifest=[]
    for i,family in enumerate(FAMILIES):
        raw,v,f,p=fixture(family,seed+i);(pub/f'{family}.glb').write_bytes(raw);write(pub/f'{family}.json',p)
        np.savez_compressed(tr/f'{family}.npz',positions=v,faces=f)
        manifest.append(dict(tag=family,faces=len(f),modes=list(MODES.get(family,('honest',)))))
    write(pub/'manifest.json',manifest);hashes={name:freeze(out/name,list((out/name).iterdir())) for name in ('public','truth')}
    for c in manifest:
        tag=c['tag'];idx=SceneIndex(load(pub/f'{tag}.glb'));p=read(pub/f'{tag}.json')
        try:r=request(idx,p);write(rq/f'{tag}.json',dict(status='request',request=r))
        except ValueError as e:write(rq/f'{tag}.json',dict(status='guard',reason=str(e)))
    hashes['requests']=freeze(rq,list(rq.iterdir()));assert check(pub)==hashes['public'] and check(rq)==hashes['requests']
    # Range simulator exclusively accesses held-out geometry after request freeze.
    for c in manifest:
        tag=c['tag'];r=read(rq/f'{tag}.json')
        if r['status']=='guard':continue
        q=r['request'];t=np.load(tr/f'{tag}.npz');v,f=t['positions'],t['faces']
        vals=[oracle(v,f,np.array(a['point']),np.array(a['direction'])) for a in q['rows']]
        for mode in c['modes']:
            rows=[]
            for i,(a,val) in enumerate(zip(q['rows'],vals)):
                val=None if val is None else val/q['scale']
                if mode=='missing' and i==0:val=None
                if mode=='shared_false' or (mode=='one_false' and i%2==0):val=a['prediction']
                rows.append(dict(index=i,family=a['family'],range=val,uncertainty=EPS))
            write(rp/f'{tag}-{mode}.json',dict(schema='ns13-response-v1',request_sha256=digest(q),rows=rows))
    hashes['responses']=freeze(rp,list(rp.iterdir()))
    for c in manifest:
        tag=c['tag'];r=read(rq/f'{tag}.json')
        if r['status']=='guard':continue
        idx=SceneIndex(load(pub/f'{tag}.glb'));p=read(pub/f'{tag}.json');q=r['request']
        for mode in c['modes']:
            key=f'{tag}-{mode}';res=read(rp/f'{key}.json');rec,b=preview(idx,p,q,res,digest(q),digest(res));write(pr/f'{key}.json',rec)
            if b is not None:(pr/f'{key}.glb').write_bytes(b)
    hashes['previews']=freeze(pr,list(pr.iterdir()))
    return score(out,hashes)

def score(out,hashes):
    for name,h in hashes.items():assert check(out/name)==h
    pub,tr,rq,rp,pr=[out/n for n in ('public','truth','requests','responses','previews')]
    rows=[]
    for c in read(pub/'manifest.json'):
        tag=c['tag'];s=load(pub/f'{tag}.glb');idx=SceneIndex(s);p=read(pub/f'{tag}.json');r=read(rq/f'{tag}.json')
        if r['status']=='guard':
            try:request(idx,p)
            except ValueError as e:assert str(e)==r['reason']
            else:raise AssertionError('guard changed')
            rows.append(dict(tag=tag,status='guard',reason=r['reason'],faces=c['faces'],authorized=False));continue
        q=r['request']
        for mode in c['modes']:
            key=f'{tag}-{mode}';res=read(rp/f'{key}.json');rec=read(pr/f'{key}.json');path=pr/f'{key}.glb';b=path.read_bytes() if path.exists() else None
            assert rollback(idx,p,q,res,digest(q),digest(res),rec,b)==s.raw
            row=dict(tag=tag,mode=mode,status=rec['status'],faces=c['faces'],samples=len(q['rows']),unresolved=len(rec['unresolved']),rollback_exact=True,authorized=False)
            if b is not None:
                a=load(path);m=np.array(rec['changed_vertices']);n=np.array(rec['normal_vertices'])
                assert np.array_equal(s.faces,a.faces)
                for k in s.parts[0].attrs:
                    keep=np.ones(len(s.positions),bool)
                    if k=='POSITION':keep[m]=False
                    if k=='NORMAL':keep[n]=False
                    assert np.array_equal(s.parts[0].attrs[k][keep],a.parts[0].attrs[k][keep])
                changed=np.flatnonzero(np.frombuffer(s.binary,'u1')!=np.frombuffer(a.binary,'u1'))
                allowed=np.r_[np.ravel(idx.pos[0]+12*m[:,None]+np.arange(12)),np.ravel(idx.norm[0]+12*n[:,None]+np.arange(12))]
                assert np.isin(changed,allowed).all()
                assert a.document['images']==s.document['images'] and a.document['materials']==s.document['materials']
                v=np.load(tr/f'{tag}.npz')['positions'];nt=normals(v,a.faces);na=a.parts[0].attrs['NORMAL'].astype(float);ns=s.parts[0].attrs['NORMAL'].astype(float)
                err=float(np.max(np.linalg.norm(a.positions[m]-v[m],axis=1)))
                angle=lambda x:float(np.max(np.degrees(np.arccos(np.clip((x[n]*nt[n]).sum(1)/np.linalg.norm(x[n],axis=1),-1,1)))))
                row.update(correct=err<2e-7,error_world=err,normal_error_before_deg=angle(ns),normal_error_after_deg=angle(na),moved=len(m),normals=len(n),affected_faces=len(rec['affected_faces']),normal_support_faces=len(rec['normal_support_faces']),outside_broad_phase_faces=rec['outside_broad_phase_faces'],changed_bin_bytes=len(changed),retained_faces=c['faces']-len(rec['affected_faces']))
            rows.append(row)
    return dict(schema='ns13-dense-trial-v1',hashes=hashes,rows=rows,counts=dict(sources=len(read(pub/'manifest.json')),journals=len(rows),guards=sum(r['status']=='guard' for r in rows),overlays=sum(r['status']=='overlay_only' for r in rows),previews=sum(r['status']=='unapproved_preview' for r in rows),correct_previews=sum(r.get('correct',False) for r in rows),false_previews=sum(r.get('correct') is False for r in rows),exact_rollbacks=sum(r.get('rollback_exact',False) for r in rows),authorized=0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=1302026);p.add_argument('--rescore',action='store_true');a=p.parse_args();out=Path(a.out)
    if a.rescore:
        saved=read(out/'scores.json');assert score(out,saved['hashes'])==saved;print('Frozen replay:',saved['counts'])
    else:
        result=run(out,a.seed);write(out/'scores.json',result);print(result['counts'])
if __name__=='__main__':main()
