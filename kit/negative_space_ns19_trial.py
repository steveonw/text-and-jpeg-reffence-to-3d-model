"""Synthetic dense trim/stitch trial, independent analytic ranges and normals.
Frozen targets, separate acquisition, no real sensor or authorized edit."""
import argparse,json,struct,math
from pathlib import Path
import numpy as np
from negative_space_ns11 import load,sha
from negative_space_ns12 import need,canonical,digest,EPS
from negative_space_ns16_trial import paths,freeze,checkfreeze
from negative_space_ns18_trial import (fixture as old_fixture,Oracle as ParentOracle,read,write,signed_volume,PAIRED,MODES)
from negative_space_ns19 import build,request,preview,verify
from negative_space_ns18 import TOL

FAMILIES=('add_round','cut_round','slanted_add','square_exact','square_zero_face','intended_add','intended_cut','hidden_cavity','protected','scope_boundary','near_threshold','thin_wall','obstacle','occluder','split_seam','open_mesh','authored_normal','alias','parallel','folded','far_component','dense','authored_far','halo_boundary','normal_map','no_normal')

def independent_normals(v,f,ids):
    # Independent face incidence and scalar fsum, rather than the solver's
    # add.at accumulation or its normal receipt.
    ids=np.asarray(ids,dtype=int);mask=np.zeros(len(v),bool);mask[ids]=1
    faces=f[mask[f].any(1)];t=v[faces]
    e=t[:,1]-t[:,0];g=t[:,2]-t[:,0]
    cross=np.c_[e[:,1]*g[:,2]-e[:,2]*g[:,1],e[:,2]*g[:,0]-e[:,0]*g[:,2],e[:,0]*g[:,1]-e[:,1]*g[:,0]]
    groups={int(i):[] for i in ids}
    for tri,n in zip(faces,cross):
        for i in tri:
            if int(i) in groups:groups[int(i)].append(n)
    a=np.array([[math.fsum(row[k] for row in groups[int(i)]) for k in range(3)] for i in ids])
    return unit(a)

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1)[...,None],1e-30)

def fixture(family,seed,*,dense_n=370):
    extra={'authored_far':'add_round','halo_boundary':'add_round','normal_map':'add_round','no_normal':'add_round','authored_normal':'add_round'}
    raw,p,t=old_fixture(extra.get(family,family),seed,dense_n=dense_n,dense_curve=True)
    if family=='no_normal':return raw,p,t
    n=struct.unpack_from('<I',raw,12)[0];d=json.loads(raw[20:20+n]);data=bytearray(raw[28+n:])
    def array(i,dt,cols):
        a=d['accessors'][i];view=d['bufferViews'][a['bufferView']]
        return np.frombuffer(data,dtype=dt,offset=view.get('byteOffset',0),count=a['count']*cols).reshape(-1,cols)
    v=array(0,'<f4',3).astype(float);f=array(1,'<u4',1).reshape(-1,3).astype(int)
    # Fixture creation, not the independent scorer: geometric source normals.
    tri=v[f];a=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    sums=np.stack([np.bincount(f.ravel(),np.repeat(a[:,k],3),minlength=len(v)) for k in range(3)],axis=1)
    vals=unit(sums).astype('<f4')
    q=(v-p['origin'])@np.array(p['basis'])/p['scale']
    if family=='authored_normal':vals[np.argmin(np.linalg.norm(q[:,:2],axis=1)+10*(q[:,2]<0))]*=-1
    if family=='authored_far':vals[np.argmax(np.linalg.norm(q,axis=1))]*=-1
    if family=='halo_boundary':p['radius']=1.30
    if family=='normal_map':d['materials'][0]['normalTexture']={'index':0}
    ni=d['accessors'][4];view=d['bufferViews'][ni['bufferView']];off=view['byteOffset'];data[off:off+vals.nbytes]=vals.tobytes()
    d['meshes'][0]['primitives'][0]['attributes']['NORMAL']=4
    j=canonical(d);j+=b' '*((-len(j))%4)
    raw=struct.pack('<4sII',b'glTF',2,28+len(j)+len(data))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(data),b'BIN\0')+data
    p['source_sha256']=sha(raw);return raw,p,t

class Oracle(ParentOracle):
    """Same analytic target, independent projected box acceleration."""
    def __init__(self,s,p,t):
        super().__init__(s,p,t);self.cache={}
    def hit(self,point,d):
        key=tuple(np.round(d,12))
        if key not in self.cache:
            u=unit(np.cross(d,np.eye(3)[np.argmin(abs(d))]));w=np.cross(d,u)
            xy=np.stack([self.t@u,self.t@w],axis=2)
            self.cache[key]=(u,w,xy.min(1)-1e-7,xy.max(1)+1e-7)
        u,w,lo,hi=self.cache[key];xy=np.array([point@u,point@w]);ids=np.flatnonzero(((lo<=xy)&(hi>=xy)).all(1))
        t=self.t[ids];vf=self.vf[ids];rule=self.mask_rule[ids]
        e=t[:,1]-t[:,0];g=t[:,2]-t[:,0];h=np.cross(d,g);det=(e*h).sum(1);ok=abs(det)>1e-12;safe=np.where(ok,det,1.)
        w=point-t[:,0];u=(w*h).sum(1)/safe;c=np.cross(w,e);v=(c*d).sum(1)/safe;dist=(c*g).sum(1)/safe
        val=vf[:,0]+u*(vf[:,1]-vf[:,0])+v*(vf[:,2]-vf[:,0])
        hit=ok&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&((rule==0)|(val*rule>=-1e-9))
        return float(dist[hit].max()) if hit.any() else None

def angle(a,b):
    a=unit(a.astype(float));b=unit(b.astype(float))
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.sum(a*b,axis=-1)))

def normal_score(s,a,p,cert):
    n=s.parts[0].attrs['NORMAL'];nv=len(n);an=a.parts[0].attrs['NORMAL'];na=cert['normal_audit']
    changed=np.flatnonzero(np.any(an[:nv]!=n,axis=1))
    need(changed.tolist()==na['refreshed_original_vertices'],'normal change inventory')
    touched=np.unique(s.faces[cert['touched_faces']]);active=np.bincount(a.faces.ravel(),minlength=len(an))>0
    ids=np.r_[touched[active[touched]],np.arange(nv,len(an))]
    need(na['new_normal_vertices']==list(range(nv,len(an))),'normal append inventory')
    support=np.flatnonzero(np.isin(s.faces,changed).any(1))
    need(support.tolist()==na['original_support_faces'] and np.isin(support,p['patch_faces']).all(),'source normal support')
    need(not np.isin(support,p['protected_faces']).any() and not np.isin(changed,cert['fixed_outer_loop']).any(),'protected normal support')
    truth=independent_normals(a.positions,a.faces,ids)
    err=angle(an[ids],truth);need(float(err.max())<.001,'independent refreshed normal mismatch')
    stale=np.r_[n,np.zeros((len(an)-nv,3),np.float32)]
    for r in cert['new_vertices']:stale[r['index']]=unit(np.array(r['weights'])@n[r['source_vertices']].astype(float))
    baseline=angle(stale[ids],truth)
    lights=unit(np.array([[0,0,1],[1,.3,1],[-1,.2,1],[0,1,1],[.3,-1,1]],float))@np.array(p['basis']).T
    ref=np.maximum(truth@lights.T,0)
    errshade=np.abs(np.maximum(unit(an[ids].astype(float))@lights.T,0)-ref)
    staleerr=np.abs(np.maximum(unit(stale[ids].astype(float))@lights.T,0)-ref)
    # Independent edge incidence and interpolation on both actual adjacent
    # triangles: C0 shared-vertex shading, not C1 smoothness.
    loop=cert['interface_loop'];seam=0.
    for u,v in zip(loop,loop[1:]+loop[:1]):
        both=np.flatnonzero((a.faces==u).any(1)&(a.faces==v).any(1));need(len(both)==2,'interface ownership')
        for alpha in (.25,.5,.75):
            ss=[]
            for face in a.faces[both]:
                weights=np.where(face==u,1-alpha,np.where(face==v,alpha,0.))
                ss.append(unit(weights@an[face].astype(float))@lights.T)
            seam=max(seam,float(np.max(abs(ss[0]-ss[1]))))
    need(seam<1e-12,'shared edge shading discontinuity')
    outside=np.setdiff1d(np.arange(len(s.faces)),p['patch_faces'])
    need(np.array_equal(an[s.faces[outside]],n[s.faces[outside]]),'outside face shading changed')
    return dict(normal_vertices=len(ids),refreshed_original_normals=len(changed),unchanged_original_normals=nv-len(changed),
                outside_faces_normal_exact=len(outside),normal_support_faces=len(support),max_normal_error_deg=float(err.max()),
                stale_max_normal_error_deg=float(baseline.max()),mean_normal_error_deg=float(err.mean()),stale_mean_normal_error_deg=float(baseline.mean()),
                shade_mae=float(errshade.mean()),stale_shade_mae=float(staleerr.mean()),max_interface_shade_jump=seam)

def acquisition(s,p,q,truth,mode):
    oracle=Oracle(s,p,truth);b=np.array(p['basis']);o=np.array(p['origin'])
    rows=[]
    for a in q['rows']:
        point=(np.array(a['point'])-o)@b/p['scale'];d=np.array(a['direction'])@b
        value=oracle.hit(point,d)
        if mode=='shared_false' or mode=='one_false' and a['family']=='B':value=a['prediction']
        if mode=='missing_B' and a['family']=='B' or mode=='missing_C' and a['family']=='C':value=None
        rows.append(dict(index=a['index'],family=a['family'],range=value,uncertainty=EPS/8))
    return dict(schema='ns19-range-response-v1',request_sha256=digest(q),rows=rows)

def run(root,seed,count):
    root.mkdir(parents=True,exist_ok=False)
    for k in ('public','private','requests','responses','previews'):(root/k).mkdir()
    cases=[]
    for j in range(count):
        for family in FAMILIES:
            core=PAIRED.get(family,family);tag=digest([seed,j,family,'ns19'])[:16]
            raw,p,t=fixture(family,seed+j*1000+FAMILIES.index(core)*17)
            (root/'public'/f'{tag}.glb').write_bytes(raw);write(root/'public'/f'{tag}.json',p)
            write(root/'private'/f'{tag}.json',t)
            cases.append(dict(id=tag,family=family,replica=j,modes=list(MODES.get(family,('honest',)))))
    write(root/'public'/'manifest.json',[c['id'] for c in cases]);write(root/'private'/'key.json',cases)
    pins={k:freeze(root,paths(root,k),k+'-freeze.json') for k in ('public','private')}
    for tag in read(root/'public'/'manifest.json'):
        s=load(root/'public'/f'{tag}.glb');p=read(root/'public'/f'{tag}.json')
        try:q=request(s,p);rec=dict(status='request',request=q)
        except ValueError as e:rec=dict(status='guard',reason=str(e))
        write(root/'requests'/f'{tag}.json',rec);print(tag,rec['status'],rec.get('reason',len(rec.get('request',{}).get('rows',[]))),flush=True)
    pins['requests']=freeze(root,paths(root,'requests'),'requests-freeze.json')
    for k in ('public','private','requests'):checkfreeze(root,k+'-freeze.json',pins[k])
    for c in read(root/'private'/'key.json'):
        tag=c['id'];r=read(root/'requests'/f'{tag}.json')
        if r['status']=='guard':continue
        s=load(root/'public'/f'{tag}.glb');p=read(root/'public'/f'{tag}.json');t=read(root/'private'/f'{tag}.json')
        for mode in c['modes']:write(root/'responses'/f'{tag}-{mode}.json',acquisition(s,p,r['request'],t,mode))
    pins['responses']=freeze(root,paths(root,'responses'),'responses-freeze.json')
    for path in sorted((root/'responses').glob('*.json')):
        tag=path.stem.split('-')[0];s=load(root/'public'/f'{tag}.glb');p=read(root/'public'/f'{tag}.json');q=read(root/'requests'/f'{tag}.json')['request'];res=read(path)
        r,raw=preview(s,p,q,res,digest(q),digest(res));write(root/'previews'/path.name,r)
        if raw is not None:(root/'previews'/f'{path.stem}.glb').write_bytes(raw)
    pins['previews']=freeze(root,paths(root,'previews'),'previews-freeze.json');write(root/'pins.json',pins)
    result=score(root,pins);write(root/'scores.json',result);return result

def score(root,pins):
    need(set(pins)=={'public','private','requests','responses','previews'},'freeze inventory')
    for k,v in pins.items():checkfreeze(root,k+'-freeze.json',v)
    rows=[];manifest=read(root/'private'/'key.json')
    for c in manifest:
        tag=c['id'];s=load(root/'public'/f'{tag}.glb');p=read(root/'public'/f'{tag}.json');r=read(root/'requests'/f'{tag}.json')
        if r['status']=='guard':
            try:request(s,p)
            except ValueError as e:need(str(e)==r['reason'],'guard replay')
            else:raise ValueError('guard changed')
            rows.append(c|dict(status='guard',reason=r['reason'],source_faces=len(s.faces),authorized=False));continue
        q=r['request'];truth=read(root/'private'/f'{tag}.json');oracle=Oracle(s,p,truth)
        for mode in c['modes']:
            key=f'{tag}-{mode}';res=read(root/'responses'/f'{key}.json');rec=read(root/'previews'/f'{key}.json');path=root/'previews'/f'{key}.glb';raw=path.read_bytes() if path.exists() else None
            need(verify(s,p,q,res,digest(q),digest(res),rec,raw,rec['sha256'])==s.raw,'rollback mismatch')
            need(acquisition(s,p,q,truth,mode)==res,'target response replay')
            cert=rec['certificate'];row=c|dict(mode=mode,status=rec['status'],source_faces=len(s.faces),samples=len(q['rows']),unresolved=len(rec['unresolved']),rollback_exact=True,authorized=False)
            if raw is not None:
                a=load(path);nv=len(s.positions);kept=cert['retained_faces'];need(a.binary[:len(s.binary)]==s.binary,'source binary prefix')
                need(np.array_equal(a.faces[:len(kept)],s.faces[kept]),'retained faces')
                need(a.document['images']==s.document['images'] and a.document['materials']==s.document['materials'] and a.document['textures']==s.document['textures'],'material preservation')
                for k,x in s.parts[0].attrs.items():
                    if k!='NORMAL':need(np.array_equal(a.parts[0].attrs[k][:nv],x),'attribute prefix')
                row.update(normal_score(s,a,p,cert))
                # Independent interpolation check of every new vertex/attribute;
                # original edge point on source, moving clone displaced only normal.
                b=np.array(p['basis']);o=np.array(p['origin']);scale=p['scale'];vv=(a.positions-o)@b/scale
                max_attr=0.
                for n in cert['new_vertices']:
                    src=n['source_vertices'];w=np.array(n['weights']);i=n['index'];need(abs(w.sum()-1)<1e-10 and (w>=0).all(),'weights')
                    expect=w@oracle.q[src]+[0,0,n['delta_local']]
                    need(np.max(abs(vv[i]-expect))<EPS/4,'new source correspondence')
                    for k,x in s.parts[0].attrs.items():
                        if k in ('POSITION','NORMAL'):continue
                        err=np.max(abs(a.parts[0].attrs[k][i].astype(float)-w@x[src].astype(float)))
                        need(err<=(.500001 if x.dtype.kind=='u' else EPS),'attribute interpolation')
                        max_attr=max(max_attr,float(err))
                # Independent 17x17 off-grid vertical range samples, same world ROI.
                from negative_space_ns13 import RayIndex
                target=RayIndex(vv,a.faces,np.array([0.,0.,1.]))
                xy=np.linspace(-1.27,1.29,9 if len(s.faces)>100000 else 17);errs=[]
                for x,y in np.array(np.meshgrid(xy,xy)).reshape(2,-1).T:
                    pt=np.array([x,y,0.]);t=oracle.hit(pt,np.array([0.,0.,1.]));pred=target.hit(pt)
                    need(t is not None and pred is not None,'probe unexpectedly unavailable');errs.append(abs(t-pred))
                dv=signed_volume(a.positions,a.faces)-signed_volume(s.positions,s.faces);true=oracle.volume()
                correct=bool(max(errs)<TOL and abs(dv-true)<max(1e-6,abs(true)*1e-4))
                row.update(correct=correct,volume_change=dv,expected_volume=true,max_probe_error=max(errs),probes=len(errs),max_attribute_error_raw=max_attr,
                    original_vertices=nv,retained_faces=len(kept),touched_faces=len(cert['touched_faces']),outside_fragments=len(cert['outside_parent_faces']),
                    cap_faces=len(cert['cap_parent_faces']),cut_vertices=sum(n['kind']=='edge_cut' for n in cert['new_vertices']),clones=sum(n['kind']=='positive_clone' for n in cert['new_vertices']),
                    interface_edges=cert['interface_edges'],exact_zero_edges=cert['exact_original_zero_edges'],zero_faces=len(cert['zero_faces_stationary']),
                    euler=cert['audit_after']['euler'],components=cert['audit_after']['components'])
            rows.append(row)
    for j in {c['replica'] for c in manifest}:
        for a,b in PAIRED.items():
            ta,tb=[next(c['id'] for c in manifest if c['family']==f and c['replica']==j) for f in (a,b)]
            for suffix in ('glb','json'):need((root/'public'/f'{ta}.{suffix}').read_bytes()==(root/'public'/f'{tb}.{suffix}').read_bytes(),'same-source pair changed')
            need(read(root/'requests'/f'{ta}.json')==read(root/'requests'/f'{tb}.json'),'same-source request differs')
            if a=='hidden_cavity':
                tc=next(c['id'] for c in manifest if c['family']=='intended_add' and c['replica']==j)
                need(read(root/'responses'/f'{ta}-honest.json')==read(root/'responses'/f'{tc}-honest.json'),'hidden cavity changed visible ranges')
    counts=dict(sources=len(manifest),journals=len(rows),guards=sum(r['status']=='guard' for r in rows),overlays=sum(r['status']=='overlay_only' for r in rows),
        previews=sum(r['status']=='unapproved_preview' for r in rows),honest_correct=sum(r.get('correct') is True and r.get('mode')=='honest' for r in rows),
        honest_wrong=sum(r.get('correct') is False and r.get('mode')=='honest' for r in rows),shared_false_wrong=sum(r.get('correct') is False and r.get('mode')=='shared_false' for r in rows),
        rollback_exact=sum(r.get('rollback_exact',False) for r in rows),authorized=0)
    return dict(schema='ns19-score-v1',pins=pins,rows=rows,counts=counts)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=1903026);ap.add_argument('--count',type=int,default=2);ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path)
    x=ap.parse_args()
    if x.rescore:
        need(x.expected_pins is not None,'external freeze pins required');r=score(x.out,read(x.expected_pins));need(canonical(r)==canonical(read(x.out/'scores.json')),'score mismatch')
    else:r=run(x.out,x.seed,x.count)
    print(r['counts'],flush=True)
if __name__=='__main__':main()
