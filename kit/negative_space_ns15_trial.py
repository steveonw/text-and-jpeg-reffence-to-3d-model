"""NS.15 frozen synthetic smoothing trial; source-only hypotheses vs ordinary
one-ring smoothing; authentic range is not simulated or claimed as real."""
from pathlib import Path
import argparse
import numpy as np
from negative_space_ns11 import load,sha
from negative_space_ns12 import EPS,digest
from negative_space_ns12_trial import slab,oracle,write,read,freeze,check
from negative_space_ns13_trial import glb
from negative_space_ns13 import SceneIndex
from negative_space_ns14 import construct
from negative_space_ns15 import analyze,prepare,transfer,restore

FAMILIES=('dent','bump','curved_dent','tilted_dent','jitter_dent','clean_plane','clean_curve','ridge','groove','sole_edge','wave_detail','intended_nub','intended_pit','thin_wall','near_sheet','protected','custom_normal','occluder','wrong_direction','dense')
MODES={'dent':('honest','missing'),'intended_nub':('honest','one_false','shared_false'),'intended_pit':('honest','one_false'),'wrong_direction':('honest',)}
DEFECTS={'dent','bump','curved_dent','tilted_dent','jitter_dent','thin_wall','near_sheet','protected','custom_normal','occluder','wrong_direction','dense'}

def fixture(family,seed):
    original=family;family={'intended_nub':'bump','intended_pit':'dent'}.get(family,family)
    rng=np.random.default_rng(seed);n=370 if family=='dense' else 21;mid=n//2;spacing=.008
    x=(np.arange(n)-mid)*spacing;top=n*n;depth=-.0019 if family=='thin_wall' else -.06
    v,f,_=slab(x,x,lambda x,y:np.zeros_like(x),depth)
    tri=[]
    for row in range(n-1):
        for col in range(n-1):
            a=row*n+col;tri.extend([[a,a+1,a+n+1],[a,a+n+1,a+n]])
    tri=np.asarray(tri,np.int64);f=np.r_[tri,tri[:,[0,2,1]]+top,f[4*(n-1)**2:]]
    if family=='jitter_dent':
        j,i=np.meshgrid(np.arange(n),np.arange(n),indexing='ij');mask=((abs(i-mid)<4)&(abs(j-mid)<4)).ravel();shift=rng.uniform(-.18,.18,(top,2))*spacing;shift[~mask]=0;shift[mid*n+mid]=0
        v[:top,:2]+=shift;v[top:,:2]+=shift
    px,py=v[:top,:2].T
    slope=np.array([.16,-.10]) if family in ('tilted_dent','wrong_direction') else np.zeros(2)
    if family in ('curved_dent','clean_curve'):v[:top,2]=2.8*(px*px+py*py)
    elif family=='ridge':v[:top,2]=-.6*abs(px)
    elif family=='groove':v[:top,2]=.6*abs(px)
    elif family=='sole_edge':v[:top,2]=.007*(px>.004)
    elif family=='wave_detail':v[:top,2]=.002*np.cos(px*2*np.pi/.024)*np.cos(py*2*np.pi/.024)
    else:v[:top,2]=px*slope[0]+py*slope[1]
    # Keep bottom below every top vertex even for piecewise ridge.
    if family!='thin_wall':v[top:,2]=min(depth,float(v[:top,2].min())-.02)
    target=mid*n+mid;normal=np.array([-slope[0],-slope[1],1.]);normal/=np.linalg.norm(normal)
    delta=(-1 if family=='bump' else 1)*float(rng.uniform(.0011,.0015))
    sv=v.copy();truth=v.copy()
    if family in DEFECTS:sv[target]-=delta*normal
    if original.startswith('intended_'):truth=sv.copy()
    if family=='wrong_direction':truth[target]=sv[target]+np.array([0.,0.,delta])
    if family in ('near_sheet','occluder'):
        bottom=.00035 if family=='near_sheet' else .025;span=.035 if family=='occluder' else .012
        ov,of,_=slab(np.array([-span,span]),np.array([-span,span]),lambda x,y:np.full_like(x,bottom+.0015),bottom)
        f=np.r_[f,of+len(sv)];sv=np.r_[sv,ov];truth=np.r_[truth,ov]
    sv=sv.astype('<f4').astype(float);truth=truth.astype('<f4').astype(float)
    incident=np.flatnonzero(np.isin(f,[target]).any(1));face=None
    for z in incident:
        ff=f[z];p=sv[ff];i=int(min(zip(np.linalg.norm(p-p.mean(0),axis=1),ff),key=lambda x:(x[0],x[1]))[1])
        if i==target:face=int(z);break
    assert face is not None,(family,target)
    halo=np.flatnonzero(np.isin(f,np.unique(f[incident])).any(1))
    protected=[int(np.setdiff1d(halo,incident)[0])] if family=='protected' else []
    raw=glb(sv,f,target if family=='custom_normal' else None)
    d=np.array([[.35,.18,1],[-.34,.22,1]]);d/=np.linalg.norm(d,axis=1)[:,None]
    config=dict(source_sha256=sha(raw),seed_face=face,protected_faces=protected,directions=d.tolist(),families=['a','b'])
    return raw,truth,f,config

def decision(index,c):
    assert c['source_sha256']==index.s.source_sha256
    r=construct(index,c['seed_face'],c['protected_faces']);a=analyze(index,r,digest(r))
    out=dict(region=r,analysis=a,status=a['status'])
    if a['status']!='hypothesis':return out
    try:
        p=prepare(index,r,a,digest(r),digest(a),c['directions'],c['families'])
        return out|dict(status='request',packet=p)
    except ValueError as e:return out|dict(status='downstream_guard',reason=str(e))

def run(out,seed,count):
    out.mkdir(parents=True,exist_ok=False)
    for name in ('public','truth','decisions','responses','previews'):(out/name).mkdir()
    pub,tr,de,rp,pr=[out/n for n in ('public','truth','decisions','responses','previews')]
    manifest=[]
    for j in range(count):
        for i,family in enumerate(FAMILIES):
            if j and family=='dense':continue
            tag=f'{family}-{j:02}';seedfamily={'intended_pit':'dent','intended_nub':'bump'}.get(family,family)
            raw,v,f,c=fixture(family,seed+j*100+FAMILIES.index(seedfamily))
            (pub/f'{tag}.glb').write_bytes(raw);write(pub/f'{tag}.json',c);np.savez_compressed(tr/f'{tag}.npz',positions=v,faces=f)
            manifest.append(dict(tag=tag,family=family,faces=len(f),modes=list(MODES.get(family,('honest',)))))
    write(pub/'manifest.json',manifest);hashes={n:freeze(out/n,list((out/n).iterdir())) for n in ('public','truth')}
    for c in manifest:
        tag=c['tag'];idx=SceneIndex(load(pub/f'{tag}.glb'));r=decision(idx,read(pub/f'{tag}.json'));write(de/f'{tag}.json',r)
        print(tag,r['analysis']['status'],r['analysis']['reason'],r['status'],r.get('reason',''),flush=True)
    # Same input => same decision byte-for-byte, even if intended feature label differs.
    for j in range(count):
        for a,b in [('dent','intended_pit'),('bump','intended_nub')]:
            x,y=f'{a}-{j:02}',f'{b}-{j:02}'
            assert (pub/f'{x}.glb').read_bytes()==(pub/f'{y}.glb').read_bytes()
            assert read(pub/f'{x}.json')==read(pub/f'{y}.json') and read(de/f'{x}.json')==read(de/f'{y}.json')
    hashes['decisions']=freeze(de,list(de.iterdir()));assert check(de)==hashes['decisions'] and check(pub)==hashes['public']
    # Only simulator touches hidden geometry after all proposals/requests freeze.
    for c in manifest:
        tag=c['tag'];r=read(de/f'{tag}.json')
        if r['status']!='request':continue
        packet=r['packet'];q=packet['request'];t=np.load(tr/f'{tag}.npz');v,f=t['positions'],t['faces']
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
        idx=SceneIndex(load(pub/f'{tag}.glb'));reg,a,p=r['region'],r['analysis'],r['packet']
        for mode in c['modes']:
            key=f'{tag}-{mode}';res=read(rp/f'{key}.json');rec,b=transfer(idx,reg,a,p,res,digest(reg),digest(a),digest(p),digest(res));write(pr/f'{key}.json',rec)
            if b is not None:(pr/f'{key}.glb').write_bytes(b)
    hashes['previews']=freeze(pr,list(pr.iterdir()))
    return score(out,hashes)

def score(out,hashes):
    for name,h in hashes.items():assert check(out/name)==h
    pub,tr,de,rp,pr=[out/n for n in ('public','truth','decisions','responses','previews')]
    cases=[];journals=[]
    for c in read(pub/'manifest.json'):
        tag=c['tag'];s=load(pub/f'{tag}.glb');idx=SceneIndex(s);r=read(de/f'{tag}.json');config=read(pub/f'{tag}.json')
        assert decision(idx,config)==r
        reg,a=r['region'],r['analysis'];i=a['seed_vertex'];v=np.load(tr/f'{tag}.npz')['positions'];old=float(np.linalg.norm(s.positions[i]-v[i]));n=a['ordinary']
        naive_err=float(np.linalg.norm(np.array(n['point_world'])-v[i])) if n['suggested'] else old
        hyp=a['status']=='hypothesis';hyp_err=float(np.linalg.norm(np.array(a['diagnostics']['proposal_point_world'])-v[i])) if hyp else old
        case=dict(tag=tag,family=c['family'],faces=c['faces'],defect=old>2e-7,baseline_error_world=old,ordinary_suggested=n['suggested'],ordinary_error_world=naive_err,ordinary_improved=naive_err<old-2e-7,ordinary_harmed=naive_err>old+2e-7,analysis_status=a['status'],analysis_reason=a['reason'],hypothesis_error_world=hyp_err,hypothesis_improved=hyp_err<old-2e-7,hypothesis_harmed=hyp_err>old+2e-7,region_status=reg['status'],downstream=r['status'],downstream_reason=r.get('reason'),direction_turn_deg=a['diagnostics'].get('direction_turn_deg'),authorized=False);cases.append(case)
        if r['status']!='request':continue
        p=r['packet'];q=p['request']
        for mode in c['modes']:
            key=f'{tag}-{mode}';res=read(rp/f'{key}.json');rec=read(pr/f'{key}.json');path=pr/f'{key}.glb';b=path.read_bytes() if path.exists() else None
            assert restore(idx,reg,a,p,res,digest(reg),digest(a),digest(p),digest(res),rec,b)==s.raw
            row=dict(tag=tag,mode=mode,status=rec['status'],authorized=False,rollback_exact=True,samples=len(q['rows']),unresolved=len(rec['unresolved']))
            if b is not None:
                x=load(path);m=np.array(rec['changed_vertices']);nids=np.array(rec['normal_vertices'])
                assert np.array_equal(x.faces,s.faces)
                for k in s.parts[0].attrs:
                    keep=np.ones(len(s.positions),bool)
                    if k=='POSITION':keep[m]=False
                    if k=='NORMAL':keep[nids]=False
                    assert np.array_equal(s.parts[0].attrs[k][keep],x.parts[0].attrs[k][keep])
                diff=np.flatnonzero(np.frombuffer(s.binary,'u1')!=np.frombuffer(x.binary,'u1'))
                allowed=np.r_[np.ravel(idx.pos[0]+12*m[:,None]+np.arange(12)),np.ravel(idx.norm[0]+12*nids[:,None]+np.arange(12))]
                assert np.isin(diff,allowed).all()
                assert x.document['images']==s.document['images'] and x.document['materials']==s.document['materials']
                err=float(np.linalg.norm(x.positions[m]-v[m],axis=1).max())
                row.update(correct=err<2e-7,error_world=err,changed_bin_bytes=len(diff),normal_rows=len(nids))
            journals.append(row)
    return dict(schema='ns15-smoothing-trial-v1',hashes=hashes,cases=cases,journals=journals,counts=dict(sources=len(cases),defect_cases=sum(r['defect'] for r in cases),clean_cases=sum(not r['defect'] for r in cases),ordinary_suggestions=sum(r['ordinary_suggested'] for r in cases),ordinary_improved=sum(r['ordinary_improved'] for r in cases),ordinary_harmed=sum(r['ordinary_harmed'] for r in cases),protected_hypotheses=sum(r['analysis_status']=='hypothesis' for r in cases),protected_improved=sum(r['hypothesis_improved'] for r in cases),protected_harmed=sum(r['hypothesis_harmed'] for r in cases),no_change=sum(r['analysis_status']=='no_change' for r in cases),guards=sum(r['analysis_status']=='guard' for r in cases),requests=sum(r['downstream']=='request' for r in cases),downstream_guards=sum(r['downstream']=='downstream_guard' for r in cases),journals=len(journals),correct_previews=sum(r.get('correct',False) for r in journals),false_previews=sum(r.get('correct') is False for r in journals),overlays=sum(r['status']=='overlay_only' for r in journals),rollbacks=len(journals),authorized=0))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=1503026);p.add_argument('--count',type=int,default=2);p.add_argument('--rescore',action='store_true');a=p.parse_args();out=Path(a.out)
    if a.rescore:
        saved=read(out/'scores.json');assert score(out,saved['hashes'])==saved;print('Frozen replay:',saved['counts'])
    else:
        r=run(out,a.seed,a.count);write(out/'scores.json',r);print(r['counts'])
if __name__=='__main__':main()
