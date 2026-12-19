"""Frozen paired-interface synthetic experiment with independent analytic
target intersections. Explicit clear vs unavailable; no physical sensor."""
import argparse,json,struct,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest,need,EPS,cross2
from negative_space_ns12_trial import slab,glb
from negative_space_ns16_trial import paths,freeze,checkfreeze
from negative_space_ns19_trial import unit,angle,independent_normals,signed_volume
from negative_space_ns20 import build,request,preview,verify,HYPOTHESES,TOL

FAMILIES=('through','pocket','solid','hidden_cavity','wrong_depth','double_pocket','oval_through','oval_pocket','dense_through','protected','protected_halo','scope','mismatch','obstacle','blocked_background','thin','split','open','authored','alias','parallel','normal_map','no_normal')
CORE={f:'through' for f in ('pocket','solid','hidden_cavity','wrong_depth','double_pocket')}
CORE['oval_pocket']='oval_through'
MODES={'through':('honest','missing','mask_only','one_false','shared_false'),'pocket':('honest','missing','one_false','shared_false'),'solid':('honest','shared_false'),'hidden_cavity':('honest',),'double_pocket':('honest','shared_false')}
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):
    with Path(p).open('xb') as f:f.write(canonical(x)+b'\n')

def mesh_glb(v,f,normal_mode='geometric',authored_id=None):
    raw=glb(v,f)
    n=struct.unpack_from('<I',raw,12)[0];d=json.loads(raw[20:20+n]);data=bytearray(raw[28+n:])
    t=v.astype('<f4').astype(float)[f];a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);sums=np.stack([np.bincount(f.ravel(),np.repeat(a[:,k],3),minlength=len(v)) for k in range(3)],axis=1);norm=unit(sums).astype('<f4')
    if authored_id is not None:norm[authored_id]*=-1
    ni=d['accessors'][4];view=d['bufferViews'][ni['bufferView']];off=view['byteOffset'];data[off:off+norm.nbytes]=norm.tobytes()
    if normal_mode=='normal_map':d['materials'][0]['normalTexture']={'index':0}
    if normal_mode=='no_normal':del d['meshes'][0]['primitives'][0]['attributes']['NORMAL']
    j=canonical(d);j+=b' '*((-len(j))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(data))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(data),b'BIN\0')+data

def ring(rng,n=14):
    # Common matched ellipse with convex rim, outer rings and disk fan.
    th=np.arange(n)*2*np.pi/n+.13;xy=np.c_[.92*np.cos(th),.70*np.sin(th)]
    rings=np.r_[np.zeros((1,2)),xy,xy*1.65,xy*2.25]
    slope=rng.uniform(-.09,.09,2);z=.48+rings@slope+.025*rings[:,0]**2-.02*rings[:,1]**2
    top=np.c_[rings,z];bottom=np.c_[rings,-.48+.035*rings[:,0]-.02*rings[:,1]];v=np.r_[top,bottom]
    f=[];N=len(top)
    for i in range(n):f.append([0,1+i,1+(i+1)%n])
    up=list(range(n))
    for r in (1,1+n):
        for i in range(n):
            j=(i+1)%n;a=r+i;b=r+j;c=r+n+j;d=r+n+i
            f.extend([[a,d,c],[a,c,b]])
    nt=len(f);f.extend([[a+N,c+N,b+N] for a,b,c in f.copy()]);dn=[i+nt for i in up]
    r=1+2*n
    for i in range(n):
        j=(i+1)%n;a=r+i;b=r+j
        f.extend([[b,a,a+N],[b,a+N,b+N]])
    return v,np.array(f,int),up,dn,np.arange(1,1+n),np.arange(1,1+n)+N

def fixture(family,seed,dense_n=175):
    core=CORE.get(family,family);rng=np.random.default_rng(seed)
    if core=='dense_through':
        n=dense_n;m=n//2;x=(np.arange(n)-m)*.45;r=rng.uniform(-.025,.025,n);x+=r;y=x.copy()
        v,f,cells=slab(x,y,lambda x,y:.48+.03*x/(1+abs(x))+.02*y*y/(1+y*y),-.48)
        up=[a for i,j,u,w in cells if m-2<=i<m+2 and m-2<=j<m+2 for a in (u,w)];nt=2*(n-1)**2;dn=[a+nt for a in up]
        # Independent known boundary perimeter, positive XY winding.
        ul=np.array([j*n+i for i,j in [(i,m-2) for i in range(m-2,m+2)]+[(m+2,j) for j in range(m-2,m+2)]+[(i,m+2) for i in range(m+2,m-2,-1)]+[(m-2,j) for j in range(m+2,m-2,-1)]])
        ll=ul+n*n
    elif core=='oval_through':v,f,up,dn,ul,ll=ring(rng)
    else:
        x=np.linspace(-1.65,1.65,9)+rng.uniform(-.025,.025,9);y=x.copy();n=len(x)
        v,f,cells=slab(x,y,lambda x,y:.48+.05*x-.035*y+.035*x*x-.024*y*y,-.48)
        up=[a for i,j,u,w in cells if 2<=i<6 and 2<=j<6 for a in (u,w)];nt=2*(n-1)**2;dn=[a+nt for a in up]
        ul=np.array([j*n+i for i,j in [(i,2) for i in range(2,6)]+[(6,j) for j in range(2,6)]+[(i,6) for i in range(6,2,-1)]+[(2,j) for j in range(6,2,-1)]])
        ll=ul+n*n
    if core=='mismatch':v[ll,0]+=.045
    if core in ('obstacle','blocked_background'):
        z=-.18 if core=='obstacle' else 1.3;half=.16 if core=='obstacle' else 1.45
        ov,of,_=slab(np.array([-half,half]),np.array([-half,half]),lambda x,y:np.full_like(x,z+.13),z);f=np.r_[f,of+len(v)];v=np.r_[v,ov]
    if core=='split':
        k=f[up[0],0];v=np.r_[v,v[k:k+1]];f[up[0],0]=len(v)-1
    if core=='open':f=f[:-1]
    perm=rng.permutation(len(v));inv=np.argsort(perm);order=rng.permutation(len(f));fi=np.argsort(order)
    v=v[perm];f=inv[f[order]];up=np.sort(fi[up]);dn=np.sort(fi[dn]);ul=inv[ul];ll=inv[ll]
    scope=np.flatnonzero(np.isin(f,np.r_[ul,ll]).any(1));scope=np.union1d(scope,np.r_[up,dn])
    protected=[]
    if core=='protected':protected=[int(up[0])]
    if core=='protected_halo':protected=[int(np.setdiff1d(scope,np.r_[up,dn])[0])]
    if core=='scope':scope=np.r_[up,dn]
    b=Rotation.from_euler('xyz',rng.uniform(-.2,.2,3)).as_matrix();o=rng.uniform(-.1,.1,3);scale=float(rng.choice([.5,1.,1.5]))
    world=(v*scale@b.T+o).astype('<f4').astype(float)
    d=unit(np.array([[.42,.12,1.],[-.43,.17,1.]]))@b.T
    if core=='parallel':d[1]=d[0]
    raw=mesh_glb(world,f,core,int(ul[0]) if core=='authored' else None)
    p=dict(source_sha256=sha(raw),origin=o.tolist(),basis=b.tolist(),scale=scale,upper_faces=up.tolist(),lower_faces=dn.tolist(),normal_scope=sorted(map(int,scope)),protected_faces=protected,floor_z=-.09 if core!='thin' else -.6,directions=d.tolist(),families=['B','B' if core=='alias' else 'C'])
    truth_mode={'pocket':'pocket','oval_pocket':'pocket','solid':'unchanged','hidden_cavity':'unchanged','wrong_depth':'pocket','double_pocket':'double_pocket'}.get(family,'through')
    truth=dict(mode=truth_mode,upper_loop=ul.tolist(),lower_loop=ll.tolist(),floor_z=.10 if family=='wrong_depth' else p['floor_z'],hidden_cavity=family=='hidden_cavity')
    return raw,p,truth

class Oracle:
    """Independent target: retained source triangles + analytic vertical
    edge planes and horizontal floor(s). Does not use candidate triangulation."""
    def __init__(self,s,p,t):
        self.p=p;self.t=t;self.q=(s.positions-p['origin'])@np.array(p['basis'])/p['scale']
        self.top=self.q[t['upper_loop']];self.bot=self.q[t['lower_loop']];mode=t['mode']
        removed=[] if mode=='unchanged' else p['upper_faces'] if mode=='pocket' else p['upper_faces']+p['lower_faces']
        self.f=s.faces[np.setdiff1d(np.arange(len(s.faces)),removed)];self.tris=self.q[self.f]
        # Hidden closed internal void: exterior first-hit cannot identify it.
        if t['hidden_cavity']:
            v,f,_=slab(np.array([-.16,.16]),np.array([-.16,.16]),lambda x,y:np.full_like(x,.12),-.14)
            self.tris=np.r_[self.tris,v[f[:,[0,2,1]]]]
        self.cache={}
    def hit(self,pt,d):
        key=tuple(np.round(d,12))
        if key not in self.cache:
            u=unit(np.cross(d,np.eye(3)[np.argmin(abs(d))]));w=np.cross(d,u);xy=np.stack([self.tris@u,self.tris@w],axis=2)
            self.cache[key]=(u,w,xy.min(1)-1e-7,xy.max(1)+1e-7)
        u,w,lo,hi=self.cache[key];xy=np.array([pt@u,pt@w]);ids=np.flatnonzero(((lo<=xy)&(hi>=xy)).all(1))
        tri=self.tris[ids];e=tri[:,1]-tri[:,0];g=tri[:,2]-tri[:,0];h=np.cross(d,g);det=(e*h).sum(1);ok=abs(det)>1e-12;safe=np.where(ok,det,1.)
        a=pt-tri[:,0];x=(a*h).sum(1)/safe;c=np.cross(a,e);y=(c*d).sum(1)/safe;dist=(c*g).sum(1)/safe
        hits=dist[ok&(x>=-1e-9)&(y>=-1e-9)&(x+y<=1+1e-9)].tolist()
        mode=self.t['mode']
        if mode!='unchanged':
            top=self.top;bot=self.bot;dv=np.roll(top,-1,axis=0)-top
            # Intersect each swept edge plane. Accept edge fraction and
            # analytically interpolated wall top and bottom height.
            den=cross2(dv[:,:2],d[:2]);safe=np.where(abs(den)>1e-12,den,1.)
            r=cross2(dv[:,:2],top[:,:2]-pt[:2])/safe
            x=pt+r[:,None]*d;alpha=((x[:,:2]-top[:,:2])*dv[:,:2]).sum(1)/(dv[:,:2]**2).sum(1)
            ztop=top[:,2]+alpha*(np.roll(top[:,2],-1)-top[:,2]);zbot=bot[:,2]+alpha*(np.roll(bot[:,2],-1)-bot[:,2])
            if mode=='through':okz=(x[:,2]>=zbot-1e-7)&(x[:,2]<=ztop+1e-7);floors=[]
            elif mode=='pocket':floors=[self.t['floor_z']];okz=(x[:,2]>=floors[0]-1e-7)&(x[:,2]<=ztop+1e-7)
            else:floors=[.065,-.065];okz=((x[:,2]>=floors[0]-1e-7)&(x[:,2]<=ztop+1e-7))|((x[:,2]>=zbot-1e-7)&(x[:,2]<=floors[1]+1e-7))
            hits+=r[(abs(den)>1e-12)&(alpha>=-1e-8)&(alpha<=1+1e-8)&okz].tolist()
            for z in floors:
                if abs(d[2])<1e-12:continue
                r=(z-pt[2])/d[2];x=pt+r*d
                if (cross2(dv[:,:2],x[:2]-top[:,:2])>=-1e-8).all():hits.append(float(r))
        return dict(state='hit',value=max(hits)) if hits else dict(state='clear',value=None)

def acquisition(s,p,q,t,mode,oracle=None):
    oracle=Oracle(s,p,t) if oracle is None else oracle;b=np.array(p['basis']);o=np.array(p['origin'])
    rows=[]
    for a in q['rows']:
        point=(np.array(a['point'])-o)@b/p['scale'];d=np.array(a['direction'])@b
        result=oracle.hit(point,d)
        if mode in ('shared_false','one_false') and (mode=='shared_false' or a['family']=='B'):
            wrong='pocket' if t['mode']=='through' else 'through';result=a['predictions'][wrong].copy()
        if mode=='missing' and a['family']=='C' or mode=='mask_only' and result['state']=='hit':result=dict(state='unavailable',value=None)
        rows.append(dict(index=a['index'],family=a['family'],**result,uncertainty=EPS/8 if result['state']=='hit' else None))
    return dict(schema='ns20-response-v1',request_sha256=digest(q),rows=rows)

def audit_candidate(s,a,p,cert,t):
    nv=len(s.positions);n=s.parts[0].attrs['NORMAL'];an=a.parts[0].attrs['NORMAL'];kept=cert['retained_faces']
    need(a.binary[:len(s.binary)]==s.binary and np.array_equal(a.faces[:len(kept)],s.faces[kept]),'source binary or retained face mismatch')
    for k,x in s.parts[0].attrs.items():
        if k!='NORMAL':need(np.array_equal(a.parts[0].attrs[k][:nv],x),'original attribute prefix')
    for k in ('materials','images','textures'):need(a.document[k]==s.document[k],'material/image change')
    need(a.document['accessors'][:len(s.document['accessors'])]==s.document['accessors'],'original accessor change')
    changed=np.flatnonzero((an[:nv]!=n).any(1));na=cert['normal_audit']
    need(changed.tolist()==na['refreshed_original_vertices'],'normal change inventory mismatch')
    scope=np.flatnonzero(np.isin(s.faces,changed).any(1))
    need(scope.tolist()==na['original_support_faces'] and np.isin(scope,p['normal_scope']).all() and not np.isin(scope,p['protected_faces']).any(),'normal scope mismatch')
    outside=np.setdiff1d(np.arange(len(s.faces)),p['normal_scope'])
    need(np.array_equal(an[s.faces[outside]],n[s.faces[outside]]),'outside normal bytes changed')
    touched=np.unique(s.faces[cert['removed_faces']]);active=np.bincount(a.faces.ravel(),minlength=len(an))>0
    ids=np.r_[touched[active[touched]],np.arange(nv,len(an))]
    geom=independent_normals(a.positions,a.faces,ids);err=angle(an[ids],geom)
    need(err.max()<.001,'independent normal mismatch')
    q=(a.positions-p['origin'])@np.array(p['basis'])/p['scale']
    top=cert['upper_loop'];bot=cert['wall_lower_loop'];walls=a.faces[cert['wall_face_start']:cert['wall_face_start']+cert['wall_count']]
    need(len(walls)==2*len(top),'wall triangle inventory')
    xyerr=float(np.max(np.linalg.norm(q[top,:2]-q[bot,:2],axis=1)));need(xyerr<EPS/4,'wall nonvertical')
    # Pair each actual wall triangle to its rim edge. Projected vertical
    # planes have no cross-over; expected areas from analytic trapezoids.
    actual_area=0.;expected_area=0.
    for j,(u,v,x,y) in enumerate(zip(top,top[1:]+top[:1],bot,bot[1:]+bot[:1])):
        need(set(walls[2*j])=={u,v,y} and set(walls[2*j+1])=={u,x,y},'wall bridge mismatch')
        t0=q[walls[2*j:2*j+2]];actual_area+=float(np.linalg.norm(np.cross(t0[:,1]-t0[:,0],t0[:,2]-t0[:,0]),axis=1).sum()/2)
        expected_area+=float(np.linalg.norm(q[v,:2]-q[u,:2])*(q[u,2]-q[x,2]+q[v,2]-q[y,2])/2)
    need(abs(actual_area-expected_area)<1e-5,'wall area mismatch')
    if cert['mode']=='pocket':
        for r in cert['new_vertices']:
            i=r['index'];j=r['source_vertex']
            need(abs(q[i,2]-p['floor_z'])<EPS/4 and np.max(abs(q[i,:2]-q[j,:2]))<EPS/4,'floor correspondence')
            for k,x in s.parts[0].attrs.items():
                if k not in ('POSITION','NORMAL'):need(np.array_equal(a.parts[0].attrs[k][i],x[j]),'floor attribute correspondence')
        floor=a.faces[-cert['floor_count']:];mapping={r['index']:r['source_vertex'] for r in cert['new_vertices']}
        need(np.array_equal(np.array([[mapping[i] for i in f] for f in floor]),s.faces[p['upper_faces']]),'floor source face correspondence')
    else:need(len(a.positions)==nv and cert['floor_count']==0,'unexpected through floor')
    return dict(wall_pairs=len(top),wall_area_error=abs(actual_area-expected_area),max_wall_alignment_error=xyerr,refreshed_original_normals=len(changed),unchanged_original_normals=nv-len(changed),outside_faces_normal_exact=len(outside),normal_vertices=len(ids),max_normal_error_deg=float(err.max()),euler_delta=cert['audit_after']['euler']-cert['audit_before']['euler'])

def truth_volume(s,p,t):
    # Removed volume is integral of source height graph minus floor or lower
    # graph. Hidden cavity is independent (not the candidate hypothesis).
    q=(s.positions-p['origin'])@np.array(p['basis'])/p['scale']
    def integral(idx):
        tri=q[s.faces[idx]];area=abs(cross2(tri[:,1,:2]-tri[:,0,:2],tri[:,2,:2]-tri[:,0,:2]))/2
        return float((area*tri[:,:,2].mean(1)).sum()),float(area.sum())
    a,A=integral(p['upper_faces']);b,B=integral(p['lower_faces'])
    if t['mode']=='through':vol=a-b
    elif t['mode']=='pocket':vol=a-A*t['floor_z']
    elif t['mode']=='double_pocket':vol=a-A*.065+(-.065)*B-b
    else:vol=.32*.32*.26 if t['hidden_cavity'] else 0.
    return vol*p['scale']**3

def holdout(s,a,p,t,oracle):
    candidate=Oracle(a,p,t|dict(mode='unchanged',hidden_cavity=False))
    poly=oracle.top[:,:2];lo=poly.min(0);hi=poly.max(0);mid=(oracle.top[:,2].min()+oracle.bot[:,2].max())/2
    n=5 if len(s.faces)>100000 else 9
    dirs=unit(np.array([[.17,-.38,1.],[-.31,-.21,1.]]))
    errors=[];disagree=0
    for x in np.linspace(.038,.962,n):
        for y in np.linspace(.049,.951,n):
            pt=np.r_[lo+(hi-lo)*[x,y],mid]
            for d in dirs:
                for sg in (1,-1):
                    w=oracle.hit(pt,d*sg);z=candidate.hit(pt,d*sg)
                    if w['state']!=z['state']:disagree+=1
                    elif w['state']=='hit':errors.append(abs(w['value']-z['value']))
    expected=truth_volume(s,p,t);removed=signed_volume(s.positions,s.faces)-signed_volume(a.positions,a.faces)
    correct=bool(disagree==0 and max(errors,default=0.)<TOL and abs(removed-expected)<max(1e-6,abs(expected)*1e-5))
    return dict(correct=correct,holdout_rays=4*n*n,holdout_state_disagreements=disagree,max_holdout_range_error=max(errors,default=0.),removed_volume=removed,expected_removed_volume=expected,volume_error=abs(removed-expected))

def run(root,seed,count):
    root.mkdir(parents=True,exist_ok=False)
    for k in ('public','private','requests','responses','previews'):(root/k).mkdir()
    cases=[]
    for j in range(count):
        for family in FAMILIES:
            core=CORE.get(family,family);tag=digest([seed,j,family,'ns20'])[:16]
            raw,p,t=fixture(family,seed+j*1000+FAMILIES.index(core)*17,dense_n=175 if j==0 else 370)
            (root/'public'/f'{tag}.glb').write_bytes(raw);write(root/'public'/f'{tag}.json',p);write(root/'private'/f'{tag}.json',t)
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
        s=load(root/'public'/f'{tag}.glb');p=read(root/'public'/f'{tag}.json');t=read(root/'private'/f'{tag}.json');oracle=Oracle(s,p,t)
        for mode in c['modes']:write(root/'responses'/f'{tag}-{mode}.json',acquisition(s,p,r['request'],t,mode,oracle))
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
        q=r['request'];t=read(root/'private'/f'{tag}.json');oracle=Oracle(s,p,t)
        for mode in c['modes']:
            k=f'{tag}-{mode}';res=read(root/'responses'/f'{k}.json');rec=read(root/'previews'/f'{k}.json');path=root/'previews'/f'{k}.glb';raw=path.read_bytes() if path.exists() else None
            need(verify(s,p,q,res,digest(q),digest(res),rec,raw,rec['sha256'])==s.raw,'rollback mismatch')
            need(acquisition(s,p,q,t,mode,oracle)==res,'target response replay')
            row=c|dict(mode=mode,truth=t['mode'],hidden_cavity=t['hidden_cavity'],status=rec['status'],selected=rec['selected'],source_faces=len(s.faces),rows=len(q['rows']),clear_vs_floor_lines=sum(v['clear_vs_floor_lines'] for v in q['coverage']),through_wall_rows=sum(v['through_upper_wall_rows']+v['through_lower_wall_rows'] for v in q['coverage']),pocket_wall_rows=sum(v['pocket_upper_wall_rows'] for v in q['coverage']),missing=len(rec['missing']),rollback_exact=True,authorized=False)
            if raw is not None:
                a=load(path);row.update(audit_candidate(s,a,p,rec['certificate'],t));row.update(holdout(s,a,p,t,oracle))
            rows.append(row)
    for j in {c['replica'] for c in manifest}:
        for a,b in CORE.items():
            ta,tb=[next(c['id'] for c in manifest if c['family']==f and c['replica']==j) for f in (a,b)]
            for suffix in ('glb','json'):need((root/'public'/f'{ta}.{suffix}').read_bytes()==(root/'public'/f'{tb}.{suffix}').read_bytes(),'same-source pair mismatch')
            need(read(root/'requests'/f'{ta}.json')==read(root/'requests'/f'{tb}.json'),'same-source request mismatch')
            if a=='hidden_cavity':
                tc=next(c['id'] for c in manifest if c['family']=='solid' and c['replica']==j)
                need(read(root/'responses'/f'{ta}-honest.json')==read(root/'responses'/f'{tc}-honest.json'),'hidden cavity changed external observations')
    counts=dict(sources=len(manifest),journals=len(rows),guards=sum(r['status']=='guard' for r in rows),overlays=sum(r['status']=='overlay_only' for r in rows),
        no_edit_supported=sum(r['status']=='no_edit_supported' for r in rows),previews=sum(r['status']=='unapproved_preview' for r in rows),
        honest_correct=sum(r.get('correct') is True and r.get('mode')=='honest' for r in rows),honest_wrong=sum(r.get('correct') is False and r.get('mode')=='honest' for r in rows),
        shared_false_wrong=sum(r.get('correct') is False and r.get('mode')=='shared_false' for r in rows),rollback_exact=sum(r.get('rollback_exact',False) for r in rows),authorized=0)
    return dict(schema='ns20-score-v1',pins=pins,rows=rows,counts=counts)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=2003026);ap.add_argument('--count',type=int,default=2);ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path)
    x=ap.parse_args()
    if x.rescore:
        need(x.expected_pins is not None,'external freeze pins required');r=score(x.out,read(x.expected_pins));need(canonical(r)==canonical(read(x.out/'scores.json')),'score mismatch')
    else:r=run(x.out,x.seed,x.count)
    print(r['counts'],flush=True)
if __name__=='__main__':main()
