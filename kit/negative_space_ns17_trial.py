"""Frozen synthetic non-lattice diagnostics; independent winding/point oracle,
matched physical probes at two orientations, separate simulated range overlay.
No hidden target used during mapping. No physical acquisition or mesh changes.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from negative_space_ns10 import Grid,lattice_mesh
from negative_space_ns10_trial import box_mesh
from negative_space_ns11 import load,sha
from negative_space_ns12 import digest,canonical,need
from negative_space_ns13_trial import glb
from negative_space_ns17 import Source,analyze,verify,EPS
from negative_space_ns16_trial import freeze,checkfreeze,paths

FAMILIES=('slanted_box','curved_ellipsoid','torus','thin_wall','narrow_gap','wide_gap','sealed_cavity',
          'interior_crop','aligned_contact','protected_face','authored_normal','split_seam','open_mesh','pinched_vertex',
          'overlap','extra_bridge','intended_bridge','hidden_target_cavity','hidden_target_solid')
PAIRED={'intended_bridge':'extra_bridge','hidden_target_solid':'hidden_target_cavity'}
RANGE_GROUPS={'extra_bridge','intended_bridge','hidden_target_cavity','hidden_target_solid'}
N=6

def read(p):return json.loads(Path(p).read_bytes())
def write(p,z):
    with Path(p).open('xb') as f:f.write(canonical(z)+b'\n')
def box(lo,hi):
    a=box_mesh(lo,hi);return a.positions,a.faces
def join(*meshes):
    v=[];f=[];n=0
    for x,y in meshes:v.append(x);f.append(y+n);n+=len(x)
    return np.concatenate(v),np.concatenate(f)
def ellipsoid():
    # Convex triangulated ellipsoid; orientation from exact hull facets.
    phi=np.arange(20)*2*np.pi/20;theta=np.arange(1,10)*np.pi/10
    v=np.array([[0,0,1.],*[[(np.sin(t)*np.cos(p)),np.sin(t)*np.sin(p),np.cos(t)] for t in theta for p in phi],[0,0,-1.]])
    v*=np.array([1.,.8,.65]);h=ConvexHull(v);f=h.simplices.copy()
    signs=(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])*h.equations[:,:3]).sum(1)<0
    f[signs]=f[signs][:,[0,2,1]]
    return v,f
def torus():
    nu,nv=24,12;v=[];f=[]
    for u in np.arange(nu)*2*np.pi/nu:
        for t in np.arange(nv)*2*np.pi/nv:v.append([(0.64+.26*np.cos(t))*np.cos(u),(0.64+.26*np.cos(t))*np.sin(u),.26*np.sin(t)])
    for i in range(nu):
        for j in range(nv):
            a=i*nv+j;b=((i+1)%nu)*nv+j;c=((i+1)%nu)*nv+(j+1)%nv;d=i*nv+(j+1)%nv
            f.extend([[a,b,c],[a,c,d]])
    return np.asarray(v),np.asarray(f)
def cavity(outer=(-1,-1,-1),upper=(1,1,1),r=.3):
    a=box(outer,upper);v,f=box((-r,)*3,(r,)*3);return join(a,(v,f[:,[0,2,1]]))
def bridge(want):
    g=np.zeros((8,8,8),bool);g[1:7,1:3,3:5]=True;g[1:3,3:7,3:5]=True;g[4:7,3:7,3:5]=True
    if want:g[3,5,3:5]=True
    m=lattice_mesh(g,Grid((-1.,-1.,-1.),.25,g.shape));return m.positions,m.faces

def fixture(family,seed):
    core=PAIRED.get(family,family);rng=np.random.default_rng(seed)
    p=.3;origin=np.zeros(3);rot=Rotation.from_euler('xyz',[.21,-.29,.31]).as_matrix()
    if core=='slanted_box':v,f=box((-.83,-.54,-.7),(.83,.54,.7));v=v@rot.T
    elif core in ('curved_ellipsoid','protected_face','authored_normal'):v,f=ellipsoid()
    elif core=='torus':v,f=torus()
    elif core=='thin_wall':v,f=box((-.85,-.7,-.06),(.85,.7,.06));v=v@rot.T
    elif core in ('narrow_gap','wide_gap'):
        gap=.12 if core=='narrow_gap' else .48
        v,f=join(box((-.85,-.65,-.65),(-gap/2,.65,.65)),box((gap/2,-.65,-.65),(.85,.65,.65)))
    elif core=='sealed_cavity':v,f=cavity(r=.36)
    elif core=='interior_crop':v,f=box((-2,-2,-2),(2,2,2));p=.2
    elif core=='aligned_contact':v,f=box((-.6,-.6,-.6),(.6,.6,.6));p=.3
    elif core in ('split_seam','open_mesh','pinched_vertex','overlap'):
        v,f=box((-.7,-.7,-.7),(.7,.7,.7))
        if core=='split_seam':
            # Geometrically coincident independent vertex IDs on one face. No weld.
            j=f[0,0];v=np.r_[v,v[j:j+1]];f=f.copy();f[0,0]=len(v)-1
        elif core=='open_mesh':f=f[1:]
        elif core=='pinched_vertex':
            # Two closed boxes share one original index and no edge (one point).
            w,g=box((.7,.7,.7),(1.3,1.3,1.3));v,f=join((v,f),(w,g))
            q=np.flatnonzero(np.all(v==[.7,.7,.7],axis=1));f[f==q[1]]=q[0]
        else:v,f=join((v,f),box((-.2,-.2,-.2),(1.05,1.05,1.05)))
    elif core=='extra_bridge':v,f=bridge(True);p=.19;origin=np.array([-.05,.20,0.])
    elif core=='hidden_target_cavity':v,f=box((-.82,-.82,-.82),(.82,.82,.82))
    else:raise ValueError(family)
    target_v,target_f=v.copy(),f.copy()
    if family=='extra_bridge':target_v,target_f=bridge(False)
    if family=='hidden_target_cavity':target_v,target_f=cavity((-.82,)*3,(.82,)*3,r=.25)
    # Same-source/different-target pairs share all geometry/spec data.
    scale=float(rng.choice([.5,1.,1.5]));offset=rng.uniform(-.15,.15,3)
    # Keep aligned contact exactly representable in binary, including grid pitch.
    if core=='aligned_contact':scale=1.;offset=np.zeros(3);p=.25;v,f=box((-.5,)*3,(.5,)*3);target_v,target_f=v.copy(),f.copy()
    world=lambda x:(x*scale+offset).astype('<f4').astype(float)
    v,target_v=world(v),world(target_v)
    # Deterministic original ID permutation on valid source.
    perm=rng.permutation(len(v));inv=np.argsort(perm);order=rng.permutation(len(f));v=v[perm];f=inv[f[order]]
    custom=int(f[np.argmax(v[f].mean(1)[:,2]),0]) if core=='authored_normal' else None
    raw=glb(v,f,custom);source=sha(raw)
    protected=[int(np.argmax(v[f].mean(1)[:,2]))] if core=='protected_face' else []
    specs=[]
    for basis in (np.eye(3),Rotation.from_euler('xyz',[.26,.37,-.23]).as_matrix()):
        specs.append(dict(source_sha256=source,origin=(origin*scale+offset).tolist(),basis=basis.tolist(),pitch=p*scale,n=N,protected_faces=protected))
    return raw,specs,target_v,target_f

def oracle_points(v,f,points):
    """Independent solid-angle winding + plane/barycentric contact exclusion.
    Integer 0/1 winding only; other values or surface contacts are unknown.
    This oracle samples points of the supplied actual triangles, not a smooth ideal.
    """
    t=v[f];e=t[:,1]-t[:,0];g=t[:,2]-t[:,0];n=np.cross(e,g);norm=np.linalg.norm(n,axis=1)
    tol=1e-7*max(1e-6,float(np.ptp(v,axis=0).max()))
    ee=(e*e).sum(1);gg=(g*g).sum(1);eg=(e*g).sum(1);den=ee*gg-eg*eg
    results=[]
    for i in range(0,len(points),96):
        p=points[i:i+96];d=p[:,None,:]-t[None,:,0,:]
        near=abs(np.einsum('ptc,tc->pt',d,n))<=tol*np.maximum(norm,1e-30)
        de=np.einsum('ptc,tc->pt',d,e);dg=np.einsum('ptc,tc->pt',d,g)
        u=(de*gg-dg*eg)/np.where(den>0,den,1);w=(dg*ee-de*eg)/np.where(den>0,den,1)
        contact=(near&(u>=-1e-6)&(w>=-1e-6)&(u+w<=1+1e-6)&(den>0)).any(1)
        a=-d;b=t[None,:,1,:]-p[:,None,:];c=t[None,:,2,:]-p[:,None,:]
        la=np.linalg.norm(a,axis=2);lb=np.linalg.norm(b,axis=2);lc=np.linalg.norm(c,axis=2)
        top=(a*np.cross(b,c)).sum(2)
        bottom=la*lb*lc+(a*b).sum(2)*lc+(a*c).sum(2)*lb+(b*c).sum(2)*la
        winding=np.arctan2(top,bottom).sum(1)/(2*np.pi)
        results.extend(np.where(contact,-1,np.where(abs(winding-1)<1e-5,1,np.where(abs(winding)<1e-5,0,-1))).tolist())
    return np.asarray(results,np.int8)

def grid_points(spec,n,h,corner=False):
    x=(np.arange(n+1)-n/2)*h if corner else (np.arange(n)+.5-n/2)*h
    q=np.stack(np.meshgrid(x,x,x,indexing='ij'),axis=-1).reshape(-1,3)
    return q*spec['pitch']@np.asarray(spec['basis']).T+np.asarray(spec['origin'])

def level_score(s,r,l):
    spec=r['spec'];n=l['n'];h=l['h'];cen=np.asarray(l['center']);state=np.asarray(l['state'])
    # Independently verify all stored barycentrics reconstruct original source,
    # and are inside the exact cell to the declared numeric clipping tolerance.
    q=(s.positions-np.asarray(spec['origin']))@np.asarray(spec['basis'])/spec['pitch']
    for row in l['band']:
        k=np.array(np.unravel_index(row['cell'],(n,n,n)));lo=(k-n/2)*h
        for poly in row['polygons']:
            face=s.faces[poly['face']];need(np.array_equal(face,poly['vertices']),'original IDs changed')
            w=np.array(poly['weights']);pts=w@q[face]
            need(np.all(w>=-EPS) and np.allclose(w.sum(1),1,atol=1e-7,rtol=0) and np.all(pts>=lo-5*EPS) and np.all(pts<=lo+h+5*EPS),'correspondence independent verification')
    if not r['source_topology_valid']:
        need(np.all(state==-1),'invalid source gave occupancy');return dict(cells=n**3,center_known=0,center_wrong=0,center_oracle_unknown=0,naive_mixed=0,guarded_known=0,guarded_mixed=0,guarded_oracle_unknown=0,guarded_center_wrong=0,band=len(l['band']),clipped_cells=sum(bool(x['polygons']) for x in l['band']))
    p=grid_points(spec,n,h);truth=oracle_points(s.positions,s.faces,p)
    corners=oracle_points(s.positions,s.faces,grid_points(spec,n,h,True)).reshape((n+1,)*3)
    cc=np.stack([corners[x:x+n,y:y+n,z:z+n].ravel() for x,y,z in np.ndindex(2,2,2)],axis=1)
    sampled=np.c_[truth,cc]
    wrong=lambda z: int(np.count_nonzero((z>=0)&(truth>=0)&(z!=truth)))
    mixed=lambda z: int(np.count_nonzero((z>=0)&np.any((sampled>=0)&(sampled!=z[:,None]),axis=1)))
    unknown=lambda z:int(np.count_nonzero((z>=0)&np.any(sampled<0,axis=1)))
    return dict(cells=n**3,center_known=int((cen>=0).sum()),center_wrong=wrong(cen),center_oracle_unknown=int(((cen>=0)&(truth<0)).sum()),naive_mixed=mixed(cen),
        guarded_known=int((state>=0).sum()),guarded_mixed=mixed(state),guarded_oracle_unknown=unknown(state),guarded_center_wrong=wrong(state),band=len(l['band']),clipped_cells=sum(bool(x['polygons']) for x in l['band']))

def orientation_score(s,rs):
    # Same 125 world-space probes, all in a sphere contained by either ROI;
    # compare containing coarse/fine cell labels, not unrelated rotated voxels.
    spec=rs[0]['spec'];p=np.stack(np.meshgrid(*([np.linspace(-1.2,1.2,5)]*3),indexing='ij'),-1).reshape(-1,3)*spec['pitch']+np.array(spec['origin'])
    labels=[]
    for r in rs:
        l=r['levels'][1];q=(p-np.array(r['spec']['origin']))@np.array(r['spec']['basis'])/spec['pitch'];k=np.floor(q/l['h']+l['n']/2).astype(int)
        need((k>=0).all() and (k<l['n']).all(),'orientation probe outside ROI')
        labels.append(np.array(l['state'])[np.ravel_multi_index(k.T,(l['n'],)*3)])
    a,b=labels
    return dict(probes=len(p),both_known=int(((a>=0)&(b>=0)).sum()),opposite=int(((a>=0)&(b>=0)&(a!=b)).sum()),one_unknown=int(((a<0)^(b<0)).sum()),both_unknown=int(((a<0)&(b<0)).sum()))

def first_depths(v,f,spec,n):
    """Independent Moller-Trumbore full-line target oracle for all orthographic
    first range hits from both sides, in normalized coarse pitch coordinates.
    """
    q=(v-np.array(spec['origin']))@np.array(spec['basis'])/spec['pitch'];t=q[f];e=t[:,1]-t[:,0];g=t[:,2]-t[:,0]
    x=(np.arange(n)+.5-n/2)*.5;rows=[]
    for a in range(3):
        d=np.eye(3)[a];uv=[i for i in range(3) if i!=a]
        h=np.cross(d,g);det=(e*h).sum(1);good=abs(det)>1e-11;safe=np.where(good,det,1)
        for i in range(n):
            for j in range(n):
                p=np.zeros(3);p[uv]=[x[i],x[j]];w=p-t[:,0];u=(w*h).sum(1)/safe;c=np.cross(w,e);vv=(c*d).sum(1)/safe;dist=(c*g).sum(1)/safe
                k=good&(u>=-1e-9)&(vv>=-1e-9)&(u+vv<=1+1e-9)
                rows.append(dict(axis=a,pixel=[i,j],near=-1,first=float(dist[k].min()) if k.any() else None))
                rows.append(dict(axis=a,pixel=[i,j],near=1,first=float(dist[k].max()) if k.any() else None))
    return rows

def request_range(receipt):
    l=receipt['levels'][1]
    # Only frozen ROI, axes and full inventory; request not informed by target.
    return dict(schema='ns17-range-request-v1',receipt=receipt['sha256'],spec=receipt['spec'],n=l['n'],families=['B','C'],rows=3*l['n']**2*2,authorized=False)

def range_overlay(receipt,req,response):
    need(req==request_range(receipt),'range request replay')
    need(set(response)=={'request','blocks'} and response['request']==digest(req),'range response binding')
    n=req['n'];shape=(n,)*3;x=(np.arange(n)+.5-n/2)*.5;votes=[np.zeros(shape,np.uint8) for _ in range(2)]
    need(len(response['blocks'])==2,'range family inventory')
    for index,(label,block) in enumerate(zip(req['families'],response['blocks'])):
        need(set(block)=={'family','rows'} and block['family']==label and len(block['rows'])==req['rows'],'range block inventory')
        for q,r in zip(((a,i,j,near) for a in range(3) for i in range(n) for j in range(n) for near in (-1,1)),block['rows']):
            a,i,j,near=q;need(set(r)=={'axis','pixel','near','first','state'} and (r['axis'],*r['pixel'],r['near'])==q,'range row identity')
            val=r['first'];state=r['state']
            need(state in ('missing','empty','hit') and ((state=='hit' and type(val) in (int,float) and np.isfinite(val)) or (state!='hit' and val is None)),'range row value')
            if state=='missing':continue
            # Conservative point prefix; empty full ray does not cover the cell volume.
            empty=np.ones(n,bool) if state=='empty' else (x<val-.01 if near==-1 else x>val+.01)
            uv=[k for k in range(3) if k!=a];idx=[slice(None)]*3;idx[uv[0]]=i;idx[uv[1]]=j
            votes[index][tuple(idx)]|=empty.astype(np.uint8)*(1<<a)
    cross=np.zeros(shape,bool)
    for a in range(3):
        for b in range(3):
            if a!=b:cross|=((votes[0]&(1<<a))!=0)&((votes[1]&(1<<b))!=0)
    solid=np.asarray(receipt['levels'][1]['state']).reshape(shape)==1
    return dict(schema='ns17-point-disagreement-v1',request=digest(req),response=digest(response),crossed_empty_point_ids=np.flatnonzero(cross&solid).tolist(),authorized=False,
        caveat='two declared lineages, simulated exact registration; center points only, NOT empty whole cells in target')

def run(root,seed,count):
    root.mkdir(parents=True,exist_ok=False)
    for z in ('public','private','maps','requests','responses','overlays'):(root/z).mkdir()
    manifest=[]
    for j in range(count):
        for family in FAMILIES:
            core=PAIRED.get(family,family);s=seed+j*1000+FAMILIES.index(core)*17
            ident=digest([seed,j,family,'ns17'])[:16];raw,specs,tv,tf=fixture(family,s)
            (root/'public'/f'{ident}.glb').write_bytes(raw);write(root/'public'/f'{ident}.json',specs)
            manifest.append(dict(id=ident,family=family,replica=j))
            if family in RANGE_GROUPS:np.savez_compressed(root/'private'/f'{ident}.npz',positions=tv,faces=tf)
    write(root/'private'/'key.json',manifest);write(root/'public'/'manifest.json',[r['id'] for r in manifest])
    pins={k:freeze(root,paths(root,k),k+'-freeze.json') for k in ('public','private')}
    for ident in read(root/'public'/'manifest.json'):
        s=Source(load(root/'public'/f'{ident}.glb'));specs=read(root/'public'/f'{ident}.json')
        rs=[analyze(s,p) for p in specs];write(root/'maps'/f'{ident}.json',rs)
        # All cases get a request plan; only four held-out target families are acquired.
        write(root/'requests'/f'{ident}.json',request_range(rs[0]))
        print(ident,'mapped',len(s.f),[len(r['cross_scale']['stable']) for r in rs],flush=True)
    for k in ('maps','requests'):pins[k]=freeze(root,paths(root,k),k+'-freeze.json')
    for k in ('maps','requests','private'):checkfreeze(root,k+'-freeze.json',pins[k])
    manifest=read(root/'private'/'key.json')
    for row in manifest:
        ident=row['id'];family=row['family']
        if family not in RANGE_GROUPS:continue
        q=read(root/'requests'/f'{ident}.json');t=np.load(root/'private'/f'{ident}.npz',allow_pickle=False)
        vals=first_depths(t['positions'],t['faces'],q['spec'],q['n'])
        modes=['honest','missing_C']
        if family=='intended_bridge':
            other=next(x['id'] for x in manifest if x['family']=='extra_bridge' and x['replica']==row['replica'])
            tfalse=np.load(root/'private'/f'{other}.npz',allow_pickle=False)
            falsevals=first_depths(tfalse['positions'],tfalse['faces'],q['spec'],q['n'])
            modes+=['one_false','shared_false']
        for mode in modes:
            blocks=[]
            for label in ('B','C'):
                observed=falsevals if mode=='shared_false' or (mode=='one_false' and label=='B') else vals
                rows=[dict(r,state='empty' if r['first'] is None else 'hit') for r in observed]
                if mode=='missing_C' and label=='C':rows=[dict(r,state='missing',first=None) for r in rows]
                blocks.append(dict(family=label,rows=rows))
            write(root/'responses'/f'{ident}-{mode}.json',dict(request=digest(q),blocks=blocks))
    pins['responses']=freeze(root,paths(root,'responses'),'responses-freeze.json')
    for path in sorted((root/'responses').glob('*.json')):
        ident=path.stem.split('-')[0];rs=read(root/'maps'/f'{ident}.json');q=read(root/'requests'/f'{ident}.json');res=read(path)
        write(root/'overlays'/path.name,range_overlay(rs[0],q,res))
    pins['overlays']=freeze(root,paths(root,'overlays'),'overlays-freeze.json');write(root/'pins.json',pins)
    result=score(root,pins,True);write(root/'scores.json',result);return result

def score(root,pins,replay=True):
    need(set(pins)=={'public','private','maps','requests','responses','overlays'},'freeze inventory')
    for k,v in pins.items():checkfreeze(root,k+'-freeze.json',v)
    saved={}
    # Verify every frozen map against original source before scoring.
    for ident in read(root/'public'/'manifest.json'):
        s=load(root/'public'/f'{ident}.glb');specs=read(root/'public'/f'{ident}.json');rs=read(root/'maps'/f'{ident}.json')
        if replay:
            idx=Source(s)
            for p,r in zip(specs,rs):verify(idx,p,r,r['sha256'])
        need(read(root/'requests'/f'{ident}.json')==request_range(rs[0]),'range request differs')
        saved[ident]=(s,rs)
    rows=[];ranges=[]
    for c in read(root/'private'/'key.json'):
        ident=c['id'];s,rs=saved[ident]
        for i,r in enumerate(rs):
            levels=[level_score(s,r,l) for l in r['levels']]
            cross=r['cross_scale']
            rows.append(c|dict(orientation=i,source_triangles=len(s.faces),valid=r['source_topology_valid'],levels=levels,
                stable=len(cross['stable']),coarse_withheld=len(cross['coarse_known_withheld']),mapped_parents=len(cross['mapped_parents']),
                id_mismatch=len(cross['face_id_mismatch']),band_mismatch=len(cross['band_mismatch']),area_mismatch=len(cross['area_mismatch']),flags=r['flags'],
                origin_truth=int(oracle_points(s.positions,s.faces,np.asarray([r['spec']['origin']]))[0]),
                origin_containing_states=[l['state'][np.ravel_multi_index((l['n']//2,)*3,(l['n'],)*3)] for l in r['levels']],
                source_sha256=s.source_sha256,receipt_sha256=r['sha256'],authorized=False))
        if c['family'] in RANGE_GROUPS:
            t=np.load(root/'private'/f'{ident}.npz',allow_pickle=False);q=read(root/'requests'/f'{ident}.json')
            for mode in ['honest','missing_C']+(['one_false','shared_false'] if c['family']=='intended_bridge' else []):
                path=f'{ident}-{mode}.json';o=range_overlay(rs[0],q,read(root/'responses'/path));need(o==read(root/'overlays'/path),'overlay replay')
                points=grid_points(rs[0]['spec'],q['n'],.5);hits=o['crossed_empty_point_ids']
                truth=oracle_points(t['positions'],t['faces'],points[hits]) if hits else np.array([],int)
                ranges.append(dict(id=ident,family=c['family'],replica=c['replica'],mode=mode,flagged_points=len(hits),true_empty=int((truth==0).sum()),false_empty=int((truth==1).sum()),oracle_unknown=int((truth<0).sum()),authorized=False))
    manifest=read(root/'private'/'key.json')
    for j in {r['replica'] for r in manifest}:
        for a,b in PAIRED.items():
            pair=[next(r['id'] for r in manifest if r['family']==f and r['replica']==j) for f in (a,b)]
            need(saved[pair[0]][0].source_sha256==saved[pair[1]][0].source_sha256 and saved[pair[0]][1]==saved[pair[1]][1],'paired source changed')
            if a=='hidden_target_solid':
                # Outer first-hit returns and overlay must match hidden cavity.
                for mode in ('honest','missing_C'):
                    a0,b0=[read(root/'responses'/f'{i}-{mode}.json') for i in pair]
                    need(a0==b0,'hidden cavity changed first hits')
    # Recompute shared-orientation metrics on same probe locations.
    probes=[dict(id=r['id'],family=r['family'],replica=r['replica'],**orientation_score(*saved[r['id']])) for r in manifest]
    level_totals=[{k:sum(r['levels'][i][k] for r in rows) for k in rows[0]['levels'][i]} for i in range(2)]
    counts=dict(sources=len(manifest),maps=len(rows),invalid_maps=sum(not r['valid'] for r in rows),levels=level_totals,
        stable=sum(r['stable'] for r in rows),coarse_withheld=sum(r['coarse_withheld'] for r in rows),
        mapped_parents=sum(r['mapped_parents'] for r in rows),id_mismatch=sum(r['id_mismatch'] for r in rows),band_mismatch=sum(r['band_mismatch'] for r in rows),area_mismatch=sum(r['area_mismatch'] for r in rows),
        orientation={k:sum(r[k] for r in probes) for k in ('probes','both_known','opposite','one_unknown','both_unknown')},range_journals=len(ranges),honest_flagged=sum(r['flagged_points'] for r in ranges if r['mode']=='honest'),honest_false=sum(r['false_empty'] for r in ranges if r['mode']=='honest'),fault_flagged=sum(r['flagged_points'] for r in ranges if r['mode']!='honest'),fault_false=sum(r['false_empty'] for r in ranges if r['mode']!='honest'),authorized=0)
    return dict(schema='ns17-score-v1',pins=pins,rows=rows,orientation=probes,ranges=ranges,counts=counts)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=1703026);ap.add_argument('--count',type=int,default=2);ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path)
    x=ap.parse_args()
    if x.rescore:
        need(x.expected_pins is not None,'externally retained freeze pins required');r=score(x.out,read(x.expected_pins));need(canonical(r)==canonical(read(x.out/'scores.json')),'score mismatch')
    else:r=run(x.out,x.seed,x.count)
    print(r['counts'])
if __name__=='__main__':main()
