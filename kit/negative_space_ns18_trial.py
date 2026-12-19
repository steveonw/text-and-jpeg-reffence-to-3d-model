"""Synthetic held-out piecewise-linear surface oracle. Two synthetic declared
lineages; no real sensor, AI operator or global geometry certificate."""
import argparse,struct,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from negative_space_ns11 import load,sha,topology
from negative_space_ns12 import need,canonical,digest,EPS
from negative_space_ns12_trial import slab,glb
from negative_space_ns16_trial import paths,freeze,checkfreeze
from negative_space_ns18 import request,preview,verify,build,TOL

PAIRED={'intended_add':'add_round','intended_cut':'cut_round','hidden_cavity':'add_round'}
FAMILIES=('add_round','cut_round','slanted_add','square_exact','square_zero_face','intended_add','intended_cut','hidden_cavity','protected','scope_boundary','near_threshold','thin_wall','obstacle','occluder','split_seam','open_mesh','authored_normal','alias','parallel','folded','far_component','dense')
MODES={'add_round':('honest','missing_B','missing_C'),'cut_round':('honest','missing_C'),'intended_add':('honest','one_false','shared_false'),'intended_cut':('honest','one_false','shared_false')}
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):
    with Path(p).open('xb') as f:f.write(canonical(x)+b'\n')
def mesh_glb(v,f,normal=False):
    raw=glb(v,f)
    if normal:return raw
    n=struct.unpack_from('<I',raw,12)[0];d=json.loads(raw[20:20+n]);binary=raw[28+n:]
    del d['meshes'][0]['primitives'][0]['attributes']['NORMAL']
    j=canonical(d);j+=b' '*((-len(j))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(binary))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(binary),b'BIN\0')+binary

def fixture(family,seed,*,dense_n=101,dense_curve=False):
    core=PAIRED.get(family,family);rng=np.random.default_rng(seed);aligned=core in ('square_exact','square_zero_face','near_threshold')
    n=dense_n if core=='dense' else 9;middle=n//2
    x=(np.arange(n)-middle)*.5;y=x.copy()
    if not aligned:
        x+=rng.uniform(-.035,.035,n);y+=rng.uniform(-.035,.035,n)
    slope=np.array([.35,-.22]) if core=='slanted_add' else rng.uniform(-.08,.08,2)
    if aligned:slope=np.array([.125,-.0625])
    # Dense source is wider but retains a fixed local brush window.
    z=lambda x,y:.125+slope[0]*x+slope[1]*y+(.025*x*x-.018*y*y if not aligned and n<100 else 0)
    if core=='dense' and dense_curve:z=lambda x,y:.125+slope[0]*x+slope[1]*y+.025*x*x/(1+x*x)-.018*y*y/(1+y*y)
    depth=.06 if core=='thin_wall' else (-4. if n>=100 else -.8)
    if core=='thin_wall':z=lambda x,y:np.full_like(x,.125)
    v,f,cells=slab(x,y,z,depth)
    patch=sorted(a for i,j,u,w in cells if middle-3<=i<middle+3 and middle-3<=j<middle+3 for a in (u,w))
    if core=='square_zero_face':
        # Flip one corner cell's diagonal to guarantee an entire zero triangle.
        for i,j,u,w in cells:
            if (i,j)==(middle+1,middle+1):
                a=j*n+i;b=a+1;c=a+n+1;d=a+n
                f[u:w+1]=[[a,b,d],[b,c,d]]
                nt=2*(n-1)**2;f[nt+u:nt+w+1]=f[u:w+1][:,[0,2,1]]+n*n
    if core in ('obstacle','occluder','far_component'):
        cx=0 if core!='far_component' else 3.3;lo=.19 if core=='obstacle' else .85
        w,g,_=slab(np.array([-.16,.16])+cx,np.array([-.17,.17]),lambda x,y:np.full_like(x,lo+.12),lo);f=np.r_[f,g+len(v)];v=np.r_[v,w]
    if core=='split_seam':
        k=f[patch[20],0];v=np.r_[v,v[k:k+1]];f[patch[20],0]=len(v)-1
    if core=='open_mesh':
        f=f[:-1]
    if core=='folded':
        k=middle*n+middle;v[k,:2]=v[k+2,:2]+[.03,.02]
    # Original ordering scrambled; top/bottom and patch IDs mapped explicitly.
    perm=rng.permutation(len(v));inverse=np.argsort(perm);order=rng.permutation(len(f));invf=np.argsort(order)
    v=v[perm];f=inverse[f[order]];patch=sorted(invf[patch].tolist())
    basis=np.eye(3) if aligned else Rotation.from_euler('xyz',rng.uniform(-.25,.25,3)).as_matrix()
    o=np.zeros(3) if aligned else rng.uniform(-.2,.2,3);scale=1. if aligned else float(rng.choice([.5,1.,1.5]))
    v=(v*scale@basis.T+o).astype('<f4').astype(float)
    d=np.array([[.40,.15,1.],[-.38,.20,1.]])
    d=(d/np.linalg.norm(d,axis=1)[:,None])@basis.T
    if core=='parallel':d[1]=d[0]
    radius=1. if aligned else .88
    if core=='scope_boundary':radius=1.8
    if core=='near_threshold':radius=1.+1e-7
    delta=-.18 if core in ('cut_round','thin_wall') else .18
    protected=[]
    if core=='protected':
        # Pick a top face incident to center, deterministically.
        k=inverse[middle*n+middle];protected=[int(next(i for i in patch if k in f[i]))]
    raw=mesh_glb(v,f,core=='authored_normal')
    p=dict(source_sha256=sha(raw),origin=o.tolist(),basis=basis.tolist(),scale=scale,patch_faces=patch,protected_faces=protected,
           center=[0.,0.],radius=radius,shape='square' if aligned else 'round',delta=delta,directions=d.tolist(),families=['B','B' if core=='alias' else 'C'])
    truth=dict(delta=0. if family in PAIRED else delta,hidden_cavity=family=='hidden_cavity')
    return raw,p,truth

class Oracle:
    """Independent analytic target defined on original triangles.
    A ray meets two untrimmed affine planes per affected parent; barycentric
    sign selects the appropriate half. No candidate clipping/triangulation.
    """
    def __init__(self,s,p,truth):
        self.p=p;self.delta=truth['delta'];self.q=(s.positions-np.array(p['origin']))@np.array(p['basis'])/p['scale']
        u=self.q[:,:2]-p['center'];a=np.sqrt((u*u).sum(1)) if p['shape']=='round' else np.max(abs(u),axis=1);self.val=p['radius']-a
        self.f=s.faces;mask=np.zeros(len(self.f),bool);mask[p['patch_faces']]=True;self.mask=mask
        t=self.q[self.f];vf=self.val[self.f]
        t2=t[mask].copy();t2[:,:,2]+=truth['delta']*vf[mask]/p['radius']
        if truth['delta']==0:
            self.t=t;self.mask_rule=np.zeros(len(t),int);self.vf=vf
        else:
            self.t=np.r_[t,t2];self.mask_rule=np.r_[-mask.astype(int),np.ones(len(t2),int)];self.vf=np.r_[vf,vf[mask]]
        if truth['hidden_cavity']:
            # Internal closed cavity invisible to exterior first hits (inside slab).
            v,f,_=slab(np.array([-.15,.15]),np.array([-.15,.15]),lambda x,y:np.full_like(x,-.2),-.4)
            self.t=np.r_[self.t,v[f[:,[0,2,1]]]];self.mask_rule=np.r_[self.mask_rule,np.zeros(len(f),int)];self.vf=np.r_[self.vf,np.zeros((len(f),3))]
    def hit(self,point,d):
        t=self.t;uv=[i for i in range(3) if i!=np.argmax(abs(d))]
        # Moller-Trumbore on the two infinite triangle planes, then enforce sign.
        e=t[:,1]-t[:,0];g=t[:,2]-t[:,0];h=np.cross(d,g);det=(e*h).sum(1);ok=abs(det)>1e-12;safe=np.where(ok,det,1.)
        w=point-t[:,0];u=(w*h).sum(1)/safe;c=np.cross(w,e);v=(c*d).sum(1)/safe;dist=(c*g).sum(1)/safe
        val=self.vf[:,0]+u*(self.vf[:,1]-self.vf[:,0])+v*(self.vf[:,2]-self.vf[:,0])
        hit=ok&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&((self.mask_rule==0)|(val*self.mask_rule>=-1e-9))
        return float(dist[hit].max()) if hit.any() else None
    def volume(self):
        total=0.
        for f in self.f[self.mask]:
            t=self.q[f];w=self.val[f];area=abs(np.cross(t[1]-t[0],t[2]-t[0])[2])/2;pos=w[w>0];neg=w[w<=0]
            if len(pos)==0:continue
            if len(pos)==3:i=w.mean()
            elif len(pos)==1:
                a=pos[0];i=a/3*np.prod(a/(a-neg))
            else:
                a=neg[0];i=w.mean()-a/3*np.prod(a/(a-pos))
            total+=area*i
        return total*self.delta/self.p['radius']*self.p['scale']**3

def signed_volume(v,f):
    t=v[f];return float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
def acquisition(s,p,q,truth,mode):
    oracle=Oracle(s,p,truth);b=np.array(p['basis']);o=np.array(p['origin'])
    rows=[]
    for a in q['rows']:
        point=(np.array(a['point'])-o)@b/p['scale'];d=np.array(a['direction'])@b
        value=oracle.hit(point,d)
        if mode=='shared_false' or mode=='one_false' and a['family']=='B':value=a['prediction']
        if mode=='missing_B' and a['family']=='B' or mode=='missing_C' and a['family']=='C':value=None
        rows.append(dict(index=a['index'],family=a['family'],range=value,uncertainty=EPS/8))
    return dict(schema='ns18-range-response-v1',request_sha256=digest(q),rows=rows)

def run(root,seed,count):
    root.mkdir(parents=True,exist_ok=False)
    for k in ('public','private','requests','responses','previews'):(root/k).mkdir()
    cases=[]
    for j in range(count):
        for family in FAMILIES:
            core=PAIRED.get(family,family);tag=digest([seed,j,family,'ns18'])[:16]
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
                for k,x in s.parts[0].attrs.items():need(np.array_equal(a.parts[0].attrs[k][:nv],x),'attribute prefix')
                # Independent interpolation check of every new vertex/attribute;
                # original edge point on source, moving clone displaced only normal.
                b=np.array(p['basis']);o=np.array(p['origin']);scale=p['scale'];vv=(a.positions-o)@b/scale
                max_attr=0.
                for n in cert['new_vertices']:
                    src=n['source_vertices'];w=np.array(n['weights']);i=n['index'];need(abs(w.sum()-1)<1e-10 and (w>=0).all(),'weights')
                    expect=w@oracle.q[src]+[0,0,n['delta_local']]
                    need(np.max(abs(vv[i]-expect))<EPS/4,'new source correspondence')
                    for k,x in s.parts[0].attrs.items():
                        if k=='POSITION':continue
                        err=np.max(abs(a.parts[0].attrs[k][i].astype(float)-w@x[src].astype(float)))
                        need(err<=(.500001 if x.dtype.kind=='u' else EPS),'attribute interpolation')
                        max_attr=max(max_attr,float(err))
                # Independent 17x17 off-grid vertical range samples, same world ROI.
                from negative_space_ns13 import RayIndex
                target=RayIndex(vv,a.faces,np.array([0.,0.,1.]))
                xy=np.linspace(-1.27,1.29,17);errs=[]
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
    return dict(schema='ns18-score-v1',pins=pins,rows=rows,counts=counts)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=1803026);ap.add_argument('--count',type=int,default=2);ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path)
    x=ap.parse_args()
    if x.rescore:
        need(x.expected_pins is not None,'external freeze pins required');r=score(x.out,read(x.expected_pins));need(canonical(r)==canonical(read(x.out/'scores.json')),'score mismatch')
    else:r=run(x.out,x.seed,x.count)
    print(r['counts'],flush=True)
if __name__=='__main__':main()
