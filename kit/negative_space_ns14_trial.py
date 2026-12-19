"""Paired synthetic region construction trial plus frozen NS.13 preview transfer.
Synthetic known geometry, scripted one-vertex proposals; no actual agent/sensor.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial import Delaunay
from negative_space_ns11 import load,sha
from negative_space_ns12 import EPS,digest
from negative_space_ns12_trial import slab,oracle,write,read,freeze,check
from negative_space_ns13_trial import glb
from negative_space_ns13 import SceneIndex,request,preview,rollback
from negative_space_ns14 import construct,baseline,verify,seed_vertex

FAMILIES=('regular','jitter_add','jitter_cut','delaunay_add','delaunay_cut','irregular_large','wrong','missing','protected','custom_normal','seam','fold','radius_budget','face_budget','obstacle','occluder','dense')
MODES={'wrong':('honest','one_false','shared_false'),'missing':('missing',),'jitter_add':('honest','missing')}

def surface(family,seed):
    rng=np.random.default_rng(seed);n=370 if family=='dense' else 21;mid=n//2
    x=(np.arange(n)-mid)*.008
    v,f,cells=slab(x,x,lambda x,y:np.zeros_like(x),-.06);top=n*n
    if family in ('regular','wrong','missing','protected','custom_normal','seam','obstacle','occluder'):
        # Uniform diagonal control; no jitter so each targeted guard is tested
        # independently of the adaptive search.
        tri=[]
        for row in range(n-1):
            for col in range(n-1):
                a=row*n+col;tri.extend([[a,a+1,a+n+1],[a,a+n+1,a+n]])
        tri=np.array(tri,np.int64);f=np.r_[tri,tri[:,[0,2,1]]+top,f[4*(n-1)**2:]]
    if family not in ('regular','dense','wrong','missing','protected','custom_normal','seam','obstacle','occluder'):
        # Perturb only an interior square; surrounding original edges remain
        # straight. Jittered triangles and Delaunay valences are distinct tests.
        j,i=np.meshgrid(np.arange(n),np.arange(n),indexing='ij')
        mask=((abs(i-mid)<(6 if family=='irregular_large' else 4))&(abs(j-mid)<(6 if family=='irregular_large' else 4))).ravel()
        shift=rng.uniform(-.24,.24,(top,2))*.008;shift[~mask]=0
        v[:top,:2]+=shift;v[top:,:2]+=shift
        if family.startswith('delaunay'):
            tri=Delaunay(v[:top,:2]).simplices.astype(np.int64)
            # CCW top faces, bottom reversed, original square wall triangles.
            t=v[tri,:2];cross=np.cross(np.c_[t[:,1]-t[:,0],np.zeros(len(t))],np.c_[t[:,2]-t[:,0],np.zeros(len(t))])[:,2]
            tri[cross<0]=tri[cross<0][:,[0,2,1]]
            f=np.r_[tri,tri[:,[0,2,1]]+top,f[4*(n-1)**2:]]
    # Seed face deterministic near center; vertex is fixed before truth/dent.
    topfaces=np.flatnonzero((f<top).all(1));cent=v[f[topfaces]].mean(1)
    face=int(topfaces[np.argmin(np.linalg.norm(cent[:,:2],axis=1))]);ff=f[face]
    # Freeze known hidden correction along world Z. Choose a stable corner
    # in the source after float32 quantization (fixture generation only).
    delta=-.0015 if family.endswith('cut') else .0015
    def choose(points):
        p=points[ff].astype('<f4').astype(float)
        return int(min(zip(np.linalg.norm(p-p.mean(0),axis=1),ff),key=lambda x:(x[0],x[1]))[1])
    target=None
    for k in sorted(ff.tolist()):
        sv=v.copy()
        if family!='wrong':sv[k,2]-=delta
        if choose(sv)==k:target=k;break
    if target is None:
        # Symmetric seed ties can switch under the scripted dent. Try only
        # neighboring original top faces, not a truth-dependent repair search.
        for alt in topfaces[np.argsort(np.linalg.norm(cent[:,:2],axis=1))[:12]]:
            ff=f[alt]
            for k in sorted(ff.tolist()):
                sv=v.copy()
                if family!='wrong':sv[k,2]-=delta
                if choose(sv)==k:target=k;face=int(alt);break
            if target is not None:break
    assert target is not None
    truth=v.copy()
    if family=='fold':
        # Deliberate fold around the seeded star; no degeneracy requirement
        # bypass. Truth is not used to construct a region.
        sv[target,:2]+=[.014,.010];truth=sv.copy()
    if family=='seam':
        p=sv[target];tet=np.array([p,p+[.001,0,.002],p+[0,.001,.002],p+[0,0,.004]])
        tf=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        f=np.r_[f,tf+len(v)];sv=np.r_[sv,tet];truth=np.r_[truth,tet]
    if family in ('obstacle','occluder'):
        p=sv[target];bottom=p[2]-.0003 if family=='obstacle' else .025
        xx=p[0]+np.array([-.010,.010]);yy=p[1]+np.array([-.010,.010])
        if family=='occluder':xx=p[0]+np.array([-.03,.03]);yy=p[1]+np.array([-.03,.03])
        ov,of,_=slab(xx,yy,lambda x,y:np.full_like(x,bottom+.002),bottom)
        f=np.r_[f,of+len(sv)];sv=np.r_[sv,ov];truth=np.r_[truth,ov]
    # Source/target coordinates quantize together; target chosen on actual
    # original face may differ after dent if its Voronoi tie changes. Regenerate
    # selector in the source packet and score that independently, never swap IDs.
    sv=sv.astype('<f4').astype(float);truth=truth.astype('<f4').astype(float)
    ff=f[face];chosen=int(min(zip(np.linalg.norm(sv[ff]-sv[ff].mean(0),axis=1),ff),key=lambda x:(x[0],x[1]))[1])
    # In normal positive controls the centroid choice should be stable. A
    # deliberately folded source may change which corner is selected.
    if family!='fold':assert chosen==target,(family,chosen,target)
    affected=np.flatnonzero(np.isin(f,[chosen]).any(1));halo=np.flatnonzero(np.isin(f,np.unique(f[affected])).any(1))
    protected=[int(np.setdiff1d(halo,affected)[0])] if family=='protected' else []
    raw=glb(sv,f,chosen if family=='custom_normal' else None)
    config=dict(source_sha256=sha(raw),seed_face=face,protected_faces=protected,max_faces=12 if family=='face_budget' else 512,max_states=96,max_radius=1.0 if family=='radius_budget' else 3.0,script_delta_world=delta)
    return raw,truth,f,config

def decision(index,c):
    assert c['source_sha256']==index.s.source_sha256
    b=baseline(index,c['seed_face'],c['protected_faces'])
    r=construct(index,c['seed_face'],c['protected_faces'],max_faces=c['max_faces'],max_states=c['max_states'],max_radius=c['max_radius'])
    out=dict(baseline=b,region=r,status='guard' if r['status']=='guard' else 'eligible')
    if r['status']!='eligible':return out
    p=dict(r['patch']);scale=p['scale'];basis=np.array(p['basis']);d=np.array([[.35,.18,1],[-.34,.22,1.]])
    p.update(delta=[c['script_delta_world']/scale],max_displacement=.15,brush_center=[0.,0.],brush_radius=.6,directions=((d/np.linalg.norm(d,axis=1)[:,None])@basis.T).tolist(),families=['a','b'])
    try:q=request(index,p);return out|dict(status='request',proposal=p,request=q)
    except ValueError as e:return out|dict(status='downstream_guard',reason=str(e))

def run(out,seed,count):
    out.mkdir(parents=True,exist_ok=False)
    for name in ('public','truth','decisions','responses','previews'):(out/name).mkdir()
    pub,tr,de,rp,pr=[out/n for n in ('public','truth','decisions','responses','previews')]
    manifest=[]
    for j in range(count):
        for i,family in enumerate(FAMILIES):
            if j and family=='dense':continue
            tag=f'{family}-{j:02}';raw,v,f,c=surface(family,seed+j*100+i);(pub/f'{tag}.glb').write_bytes(raw);write(pub/f'{tag}.json',c);np.savez_compressed(tr/f'{tag}.npz',positions=v,faces=f)
            manifest.append(dict(tag=tag,family=family,faces=len(f),modes=list(MODES.get(family,('honest',)))))
    write(pub/'manifest.json',manifest);hashes={n:freeze(out/n,list((out/n).iterdir())) for n in ('public','truth')}
    for c in manifest:
        tag=c['tag'];idx=SceneIndex(load(pub/f'{tag}.glb'));r=decision(idx,read(pub/f'{tag}.json'));write(de/f'{tag}.json',r)
        print(tag,r['region']['status'],r['region'].get('patch_faces_count'),r['status'],flush=True)
    hashes['decisions']=freeze(de,list(de.iterdir()));assert check(de)==hashes['decisions'] and check(pub)==hashes['public']
    # Only simulator consults truth after proposals/requests are frozen.
    for c in manifest:
        tag=c['tag'];r=read(de/f'{tag}.json')
        if r['status']!='request':continue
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
        tag=c['tag'];r=read(de/f'{tag}.json')
        if r['status']!='request':continue
        idx=SceneIndex(load(pub/f'{tag}.glb'));q=r['request'];p=r['proposal']
        for mode in c['modes']:
            key=f'{tag}-{mode}';res=read(rp/f'{key}.json');rec,b=preview(idx,p,q,res,digest(q),digest(res));write(pr/f'{key}.json',rec)
            if b is not None:(pr/f'{key}.glb').write_bytes(b)
    hashes['previews']=freeze(pr,list(pr.iterdir()))
    return score(out,hashes)

def score(out,hashes):
    for name,h in hashes.items():assert check(out/name)==h
    pub,tr,de,rp,pr=[out/n for n in ('public','truth','decisions','responses','previews')]
    regions=[];journals=[]
    for c in read(pub/'manifest.json'):
        tag=c['tag'];s=load(pub/f'{tag}.glb');idx=SceneIndex(s);r=read(de/f'{tag}.json');config=read(pub/f'{tag}.json')
        assert decision(idx,config)==r
        rec=r['region'];region=dict(tag=tag,family=c['family'],faces=c['faces'],baseline_eligible=any(x['status']=='eligible' for x in r['baseline']),adaptive_eligible=rec['status']=='eligible',reason=rec['reason'],patch_faces=rec.get('patch_faces_count'),added_faces=rec.get('added_faces'),required_halo_faces=len(rec['required_halo_faces']),states=sum(x['states'] for x in rec['frames']),downstream=r['status'],downstream_reason=r.get('reason'),authorized=False);regions.append(region)
        if r['status']!='request':continue
        p,q=r['proposal'],r['request']
        for mode in c['modes']:
            key=f'{tag}-{mode}';res=read(rp/f'{key}.json');rec=read(pr/f'{key}.json');path=pr/f'{key}.glb';b=path.read_bytes() if path.exists() else None
            assert rollback(idx,p,q,res,digest(q),digest(res),rec,b)==s.raw
            row=dict(tag=tag,mode=mode,status=rec['status'],authorized=False,rollback_exact=True,samples=len(q['rows']),unresolved=len(rec['unresolved']))
            if b is not None:
                a=load(path);m=np.array(rec['changed_vertices']);n=np.array(rec['normal_vertices'])
                assert np.array_equal(s.faces,a.faces)
                for k in s.parts[0].attrs:
                    keep=np.ones(len(s.positions),bool)
                    if k=='POSITION':keep[m]=False
                    if k=='NORMAL':keep[n]=False
                    assert np.array_equal(s.parts[0].attrs[k][keep],a.parts[0].attrs[k][keep])
                diff=np.flatnonzero(np.frombuffer(s.binary,'u1')!=np.frombuffer(a.binary,'u1'))
                allowed=np.r_[np.ravel(idx.pos[0]+12*m[:,None]+np.arange(12)),np.ravel(idx.norm[0]+12*n[:,None]+np.arange(12))]
                assert np.isin(diff,allowed).all()
                assert a.document['images']==s.document['images'] and a.document['materials']==s.document['materials']
                v=np.load(tr/f'{tag}.npz')['positions'];err=float(np.linalg.norm(a.positions[m]-v[m],axis=1).max())
                row.update(correct=err<2e-7,error_world=err,moved=len(m),normals=len(n),changed_bin_bytes=len(diff))
            journals.append(row)
    return dict(schema='ns14-adaptive-trial-v1',hashes=hashes,regions=regions,journals=journals,counts=dict(sources=len(regions),baseline_eligible=sum(r['baseline_eligible'] for r in regions),adaptive_eligible=sum(r['adaptive_eligible'] for r in regions),rescued=sum(r['adaptive_eligible'] and not r['baseline_eligible'] for r in regions),regressions=sum(r['baseline_eligible'] and not r['adaptive_eligible'] for r in regions),requests=sum(r['downstream']=='request' for r in regions),downstream_guards=sum(r['downstream']=='downstream_guard' for r in regions),journals=len(journals),correct_previews=sum(r.get('correct',False) for r in journals),false_previews=sum(r.get('correct') is False for r in journals),overlays=sum(r['status']=='overlay_only' for r in journals),rollbacks=len(journals),authorized=0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=1402026);p.add_argument('--count',type=int,default=2);p.add_argument('--rescore',action='store_true');a=p.parse_args();out=Path(a.out)
    if a.rescore:
        saved=read(out/'scores.json');assert score(out,saved['hashes'])==saved;print('Frozen replay:',saved['counts'])
    else:
        r=run(out,a.seed,a.count);write(out/'scores.json',r);print(r['counts'])
if __name__=='__main__':main()
