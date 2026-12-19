"""NS.12: guarded non-lattice height-graph scale-brush preview.
A patch is an oriented convex-projected disk with fixed boundary. This is
a local surface displacement, not arbitrary Boolean surgery or authorization.
"""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,struct
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from negative_space_ns11 import load,topology,sha
EPS=2e-6
MAX_PATCH=512
MAX_MESH=20000
MAX_SAMPLES=2048

def need(ok,msg):
    if not ok:raise ValueError(msg)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(x):return sha(canonical(x))
def arr(v,shape,label):
    a=np.asarray(v,dtype=float);need(a.shape==shape and np.isfinite(a).all(),label);return a
def ids(a,n,label):
    need(isinstance(a,list) and all(type(i) is int and 0<=i<n for i in a) and len(set(a))==len(a),label)
    return np.array(a,dtype=np.int64)
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def frame(p):
    o=arr(p['origin'],(3,),'origin');b=arr(p['basis'],(3,3),'basis')
    need(np.allclose(b.T@b,np.eye(3),atol=1e-9,rtol=0) and np.linalg.det(b)>0,'right-handed orthonormal frame required')
    return o,b
def _source_contract(s):
    need(len(s.parts)==1 and len(s.document['nodes'])==1 and len(s.document['meshes'])==1 and len(s.document['scenes'])==1,'one rigid primitive / scene only')
    p=s.parts[0];need(np.array_equal(p.matrix,np.eye(4)) and p.indices is not None,'identity transform and indexed triangles required')
    need(len(s.faces)<=MAX_MESH and len(s.positions)<=MAX_MESH,'mesh resource cap')
    extras=s.document.get('extras',{});need(isinstance(extras,dict) and 'ns12_preview' not in extras,'candidate or unsupported root extras')
    a=s.document['accessors'][p.accessor_ids['POSITION']];v=s.document['bufferViews'][a['bufferView']]
    need(a.get('byteOffset',0)==0 and v.get('byteStride',12)==12 and v['byteLength']==12*len(s.positions),'exclusive packed POSITION view required')
    start=v.get('byteOffset',0);end=start+v['byteLength']
    for k,other in enumerate(s.document['bufferViews']):
        if k!=a['bufferView']:
            x=other.get('byteOffset',0);y=x+other['byteLength'];need(y<=start or x>=end,'overlapping POSITION view')
    need(sum(x.get('bufferView')==a['bufferView'] for x in s.document['accessors'])==1,'aliased POSITION accessor')
    need(not any(x.get('bufferView')==a['bufferView'] for x in s.document.get('images',[])),'POSITION aliases image')
    audit=topology(s.positions,s.faces)
    need(audit['boundary']==audit['nonmanifold']==audit['winding']==audit['duplicate']==audit['degenerate']==0,'closed oriented indexed source required')
    # Vertex links: exactly one cycle per referenced vertex.
    links=defaultdict(list)
    for i,j,k in s.faces.tolist():
        links[i].append((j,k));links[j].append((k,i));links[k].append((i,j))
    for edges in links.values():
        adj=defaultdict(set)
        for i,j in edges:adj[i].add(j);adj[j].add(i)
        need(all(len(v)==2 for v in adj.values()) and len(edges)==len(adj),'source vertex link')
        todo=[next(iter(adj))];seen=set()
        while todo:
            i=todo.pop()
            if i not in seen:seen.add(i);todo.extend(adj[i]-seen)
        need(len(seen)==len(adj),'disconnected source vertex link')
    return start,end,a,p

def disk(q,f,patch):
    """Positive projected triangles, one convex simple boundary, connected disk.
    Strict interior vertices and no duplicate projected vertices. Positive
    orientation on a triangulated disk with injective convex boundary excludes
    overlapping projected interiors (within the stated numerical margin).
    """
    ff=f[patch];used=np.unique(ff);xy=q[used,:2]
    need(len(np.unique(np.rint(xy/EPS).astype(np.int64),axis=0))==len(used),'duplicate patch projection')
    tri=q[ff,:2];a=cross2(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);need((a>EPS).all(),'folded or degenerate projection')
    edges=defaultdict(list)
    for i,(x,y,z) in zip(patch.tolist(),ff.tolist()):
        for u,v in ((x,y),(y,z),(z,x)):edges[tuple(sorted((u,v)))].append((u,v,i))
    need(all(len(v)<=2 for v in edges.values()),'patch edge nonmanifold')
    boundary=[v[0][:2] for v in edges.values() if len(v)==1]
    need(len(boundary)>=3,'patch boundary missing')
    start={u:v for u,v in boundary};need(len(start)==len(boundary) and len(set(start.values()))==len(boundary),'patch boundary branch')
    loop=[boundary[0][0]]
    for _ in range(len(boundary)-1):
        k=start.get(loop[-1]);need(k is not None and k not in loop,'multiple boundary loops');loop.append(k)
    need(start.get(loop[-1])==loop[0],'open boundary')
    need(len(used)-len(edges)+len(ff)==1,'patch not disk')
    adj=defaultdict(set)
    for es in edges.values():
        if len(es)==2:
            u,v=es;need(u[0]==v[1] and u[1]==v[0],'patch winding');adj[u[2]].add(v[2]);adj[v[2]].add(u[2])
    seen=set();todo=[int(patch[0])]
    while todo:
        i=todo.pop()
        if i not in seen:seen.add(i);todo.extend(adj[i]-seen)
    need(len(seen)==len(patch),'disconnected patch')
    # Check vertex links on patch: one path for boundary, one cycle interior.
    bset=set(loop);links=defaultdict(list)
    for x,y,z in ff.tolist():
        links[x].append((y,z));links[y].append((z,x));links[z].append((x,y))
    for k,es in links.items():
        ad=defaultdict(set)
        for u,v in es:ad[u].add(v);ad[v].add(u)
        d=[len(z) for z in ad.values()];need(all(x in (1,2) for x in d) and d.count(1)==(2 if k in bset else 0),'patch vertex link')
        seen2=set();todo=[next(iter(ad))]
        while todo:
            i=todo.pop()
            if i not in seen2:seen2.add(i);todo.extend(ad[i]-seen2)
        need(len(seen2)==len(ad),'patch disconnected vertex link')
    poly=q[loop,:2];dv=np.roll(poly,-1,axis=0)-poly;ln=np.linalg.norm(dv,axis=1);need((ln>EPS).all(),'short boundary edge')
    # Every polygon vertex on inward side of every oriented edge: convex.
    side=cross2(dv[:,None,:],poly[None,:,:]-poly[:,None,:])/ln[:,None]
    need((side>=-EPS).all(),'nonconvex boundary')
    area=float(cross2(poly,np.roll(poly,-1,axis=0)).sum()/2)
    try:hull=ConvexHull(poly)
    except QhullError:raise ValueError('degenerate boundary') from None
    need(area>EPS and abs(area-hull.volume)<=EPS*max(1.,area) and abs(area-a.sum()/2)<=EPS*max(1.,area),'projected patch area mismatch')
    interior=np.array(sorted(set(used.tolist())-bset),np.int64)
    need(len(interior)>0,'no interior vertices')
    sides=cross2(dv[:,None,:],q[interior,:2][None,:,:]-poly[:,None,:])/ln[:,None]
    need((sides>EPS).all(),'interior too close to boundary')
    return used,np.array(loop,np.int64),interior,poly,dv,ln

def _model(s,p):
    start,end,meta,part=_source_contract(s)
    need(p.get('source_sha256')==s.source_sha256,'proposal source digest')
    o,b=frame(p);q=(s.positions-o)@b
    need(np.max(np.abs(q))<1e4,'frame scale out of bounds')
    patch=ids(p['patch_faces'],len(s.faces),'patch face IDs')
    need(1<=len(patch)<=MAX_PATCH,'patch size')
    protected=ids(p['protected_faces'],len(s.faces),'protected face IDs')
    chosen=ids(p['vertices'],len(q),'moved vertex IDs');need(0<len(chosen)<=128,'vertex budget')
    ds=arr(p['delta'],(len(chosen),),'displacements')
    limit=p['max_displacement'];need(type(limit) in (float,int) and np.isfinite(limit) and 0<limit<=.5 and (abs(ds)<=limit).all() and (abs(ds)>EPS).all(),'displacement budget')
    used,loop,interior,poly,dv,ln=disk(q,s.faces,patch)
    need(np.isin(chosen,interior).all(),'fixed boundary / outside patch')
    center=arr(p['brush_center'],(2,),'brush center');radius=p['brush_radius']
    need(type(radius) in (int,float) and np.isfinite(radius) and 0<radius<=2.,'brush radius')
    rho=np.linalg.norm(q[chosen,:2]-center,axis=1)/radius
    need((rho<1).all() and (abs(ds)<=limit*(1-rho)+EPS/8).all(),'scale brush radius/falloff budget')
    affected=np.flatnonzero(np.isin(s.faces,chosen).any(1))
    need(np.isin(affected,patch).all(),'changed vertex touches nonpatch face')
    need(not np.isin(affected,protected).any(),'protected face incident')
    proposed=s.positions.copy();proposed[chosen]+=ds[:,None]*b[:,2]
    # Preview precision is the actual float32 GLB POSITION representation.
    proposed=proposed.astype('<f4').astype(float)
    need(np.array_equal(proposed[np.setdiff1d(np.arange(len(q)),chosen)],s.positions[np.setdiff1d(np.arange(len(q)),chosen)]),'nonedited positions changed')
    qq=(proposed-o)@b
    need(np.max(np.abs(qq[:,:2]-q[:,:2]))<EPS/8,'float32 projection drift')
    need(np.all(np.sign(qq[chosen,2]-q[chosen,2])==np.sign(ds)) and np.max(abs(qq[chosen,2]-q[chosen,2]))<=limit+EPS/8,'quantized delta')
    disk(qq,s.faces,patch)
    # Conservative swept-prism clearance: for each non-patch triangle, its
    # projection must be outside/separate from the open convex footprint,
    # OR its whole height range must stay strictly outside the swept heights.
    # Finite precision near an edge can only be tolerated for faces attached
    # to exact fixed boundary vertices; all others need strict separation.
    lo=min(q[used,2].min(),qq[used,2].min());hi=max(q[used,2].max(),qq[used,2].max())
    outside=np.setdiff1d(np.arange(len(s.faces)),patch)
    for i in outside:
        f=s.faces[i];t=q[f]
        if t[:,2].max()<lo-EPS or t[:,2].min()>hi+EPS:continue
        side=cross2(dv[:,None,:],t[None,:,:2]-poly[:,None,:])/ln[:,None]
        if np.any((side<-EPS).all(1)):continue
        # Exact boundary-aligned side geometry allowed only when every vertex
        # is on/outside a supporting line and any near-boundary vertex is
        # either an actual fixed boundary vertex or is below/above the sweep.
        permit=False
        for row in side:
            if np.max(row)>EPS/8:continue
            near=row>=-EPS
            if np.all(~near|np.isin(f,loop)|(t[:,2]<lo-EPS)|(t[:,2]>hi+EPS)):
                permit=True;break
        need(permit,'outside surface intersects or approaches swept prism')
    # Geometry topology unchanged; ensure no zero area, and cap slope change
    # at actual quantized mesh triangles. Patch graph blocks local folds.
    old=s.positions[s.faces[affected]];new=proposed[s.faces[affected]]
    no=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0]);nn=np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0])
    cosine=(no*nn).sum(1)/(np.linalg.norm(no,axis=1)*np.linalg.norm(nn,axis=1))
    need(np.isfinite(cosine).all() and (cosine>=.5).all(),'normal change exceeds 60 degrees')
    return proposed,affected,loop,start,end,meta,part

def first_hit(v,f,point,direction):
    """Continuous two-sided geometric range, no raster pixel quantization."""
    # point gives line origin; positive direction is toward camera. Build
    # independent orthonormal transverse axes; projected barycentric hits.
    k=np.argmin(abs(direction));u=np.cross(direction,np.eye(3)[k]);u/=np.linalg.norm(u);w=np.cross(direction,u)
    t=v[f]-point;a=t@u;b=t@w;z=t@direction
    x=a[:,1]-a[:,0];y=b[:,1]-b[:,0];p=a[:,2]-a[:,0];q=b[:,2]-b[:,0]
    det=x*q-y*p;ok=abs(det)>1e-12;safe=np.where(ok,det,1)
    l=(-a[:,0]*q+b[:,0]*p)/safe;m=(-x*b[:,0]+y*a[:,0])/safe
    good=ok&(l>=-1e-8)&(m>=-1e-8)&(l+m<=1+1e-8)
    # Degenerate projected segment potentially lying on the ray: abstain.
    bad=~ok&(a.min(1)<=EPS)&(a.max(1)>=-EPS)&(b.min(1)<=EPS)&(b.max(1)>=-EPS)
    if bad.any():return None
    if not good.any():return None
    ranges=z[:,0]+l*(z[:,1]-z[:,0])+m*(z[:,2]-z[:,0])
    return float(ranges[good].max())

def request(s,p):
    proposed,affected,loop,*_=_model(s,p);o,b=frame(p)
    dirs=arr(p['directions'],(2,3),'two directions')
    need(np.allclose(np.linalg.norm(dirs,axis=1),1,atol=1e-9,rtol=0) and abs(dirs[0]@dirs[1])<.95 and (dirs@b[:,2]>.5).all(),'independent nonopposite direction geometry')
    families=p['families'];need(isinstance(families,list) and len(families)==2 and all(isinstance(x,str) and 0<len(x)<=80 for x in families) and len(set(families))==2,'distinct declared source families')
    points=[('vertex',int(i),proposed[i]) for i in p['vertices']]+[('face',int(i),proposed[s.faces[i]].mean(0)) for i in affected]
    need(len(points)*2<=MAX_SAMPLES,'sample budget')
    rows=[]
    for kind,index,point in points:
        for k,d in enumerate(dirs):
            pred=first_hit(proposed,s.faces,point,d);old=first_hit(s.positions,s.faces,point,d)
            need(pred is not None and old is not None and abs(pred)<=EPS,'candidate sample not visible / grazing')
            # Require resolvable baseline disagreement, not a no-op hidden change.
            need(abs(old-pred)>4*EPS,'baseline change below range resolution')
            rows.append(dict(kind=kind,index=index,family=families[k],direction=d.tolist(),point=point.tolist(),baseline=old,prediction=pred))
    return dict(schema='ns12-range-request-v1',source_sha256=s.source_sha256,proposal_sha256=digest(p),rows=rows,authorized=False)

def _candidate(s,p,proposed,start,end,meta):
    # Re-serialize only JSON (POSITION extrema and explicit preview marker);
    # original BIN bytes are preserved except selected POSITION rows.
    d=json.loads(json.dumps(s.document));a=d['accessors'][s.parts[0].accessor_ids['POSITION']]
    a['min']=proposed.min(0).tolist();a['max']=proposed.max(0).tolist()
    extras=d.setdefault('extras',{});need(isinstance(extras,dict),'unsupported root extras')
    extras['ns12_preview']=dict(authorized=False,source_sha256=s.source_sha256,proposal_sha256=digest(p),stale_normals=any(k in s.parts[0].attrs for k in ('NORMAL','TANGENT')))
    binary=bytearray(s.binary);binary[start:end]=proposed.astype('<f4').tobytes()
    j=canonical(d);j+=b' '*((-len(j))%4);binary=bytes(binary)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(binary))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(binary),b'BIN\0')+binary

def preview(s,p,req,response,expected_request,expected_response):
    # Pinned hashes detect changed bytes, not dishonest acquisition or spoofed
    # source labels. Caller must retain hashes externally before scoring.
    need(digest(req)==expected_request and digest(response)==expected_response,'frozen digest mismatch')
    expected=request(s,p);need(expected==req,'request replay mismatch')
    need(response.get('request_sha256')==expected_request and response.get('schema')=='ns12-range-response-v1','response binding')
    rows=response.get('rows');need(isinstance(rows,list) and len(rows)==len(req['rows']),'response cardinality')
    unresolved=[]
    for i,(a,r) in enumerate(zip(req['rows'],rows)):
        need(isinstance(r,dict) and r.get('index')==i and r.get('family')==a['family'],'response order/family')
        val=r.get('range');tol=r.get('uncertainty')
        if not (type(val) in (int,float) and np.isfinite(val) and type(tol) in (int,float) and np.isfinite(tol) and 0<tol<=EPS):unresolved.append(i);continue
        if abs(val-a['prediction'])>tol or abs(val-a['baseline'])<=tol:unresolved.append(i)
    receipt=dict(schema='ns12-preview-receipt-v1',source_sha256=s.source_sha256,request_sha256=expected_request,response_sha256=expected_response,proposal_sha256=digest(p),authorized=False,unresolved=unresolved)
    if unresolved:return receipt|dict(status='overlay_only',candidate_sha256=None),None
    proposed,affected,loop,start,end,meta,part=_model(s,p)
    candidate=_candidate(s,p,proposed,start,end,meta)
    return receipt|dict(status='unapproved_preview',candidate_sha256=sha(candidate),changed_vertices=p['vertices'],affected_faces=affected.tolist(),fixed_boundary=loop.tolist(),stale_normal_or_tangent_attributes=any(k in part.attrs for k in ('NORMAL','TANGENT'))),candidate

def verify(s,p,req,response,reqhash,resphash,receipt,candidate):
    r,b=preview(s,p,req,response,reqhash,resphash)
    need(r==receipt and b==candidate,'preview receipt or bytes changed')
    return True

def rollback(s,p,req,response,reqhash,resphash,receipt,candidate):
    verify(s,p,req,response,reqhash,resphash,receipt,candidate)
    need(sha(s.raw)==s.source_sha256,'source changed')
    return s.raw
