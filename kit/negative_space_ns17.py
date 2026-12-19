"""NS.17 read-only local non-lattice occupancy/correspondence diagnostics.
All occupancy describes the supplied static mesh, not the target or a sensor.
Closed indexed source, full-scene rays and conservative padded SAT exclusion.
No conversion, Boolean, replacement geometry, or application command.
"""
import math
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from negative_space_ns11 import topology,sha
from negative_space_ns13 import normals
from negative_space_ns12 import digest,canonical,need,arr,frame,ids

EPS=1e-8 # in normalized coarse pitch units
BAND=.05 # same physical width in both grids
MAX_FACES=1_000_000
MAX_N=8
MAX_LINKS=60_000
UNKNOWN=-1
EMPTY=0
SOLID=1

def validate_spec(s,p):
    need(isinstance(p,dict) and set(p)=={'source_sha256','origin','basis','pitch','n','protected_faces'},'spec schema')
    need(p['source_sha256']==s.source_sha256,'source digest')
    o,b=frame(p);pitch=p['pitch'];n=p['n']
    need(type(pitch) in (int,float) and np.isfinite(pitch) and 1e-8<=pitch<=1e5,'pitch bounds')
    need(type(n) is int and 2<=n<=MAX_N,'coarse dimension bounds')
    protected=ids(p['protected_faces'],len(s.faces),'protected faces')
    return o,b,float(pitch),n,protected

def link_audit(f,nv):
    # For each oriented corner (vertex,next), successor=(vertex,previous).
    # Closed oriented edges imply a permutation; one cycle per vertex required.
    v=f.ravel();nxt=np.roll(f,-1,axis=1).ravel();prev=np.roll(f,1,axis=1).ravel()
    k=v*nv+nxt;wanted=v*nv+prev;order=np.argsort(k);ks=k[order]
    if len(np.unique(ks))!=len(ks):return None
    j=np.searchsorted(ks,wanted)
    if (j>=len(ks)).any() or not np.array_equal(ks[j],wanted):return None
    g=coo_matrix((np.ones(len(k),np.uint8),(np.arange(len(k)),order[j])),shape=(len(k),len(k))).tocsr()
    count,labels=connected_components(g,directed=False)
    return int(count-len(np.unique(v)))

class Source:
    def __init__(self,s):
        need(len(s.positions)<=MAX_FACES and len(s.faces)<=MAX_FACES,'source resource cap')
        need(len(s.parts)==len(s.document['nodes'])==len(s.document['meshes'])==len(s.document['scenes'])==1,'one rigid indexed primitive required')
        part=s.parts[0]
        need(part.indices is not None and np.array_equal(part.matrix,np.eye(4)),'identity indexed source required')
        need(not any(k.endswith('_preview') for k in s.document.get('extras',{})),'unapproved candidate source refused')
        self.s=s;self.v=s.positions;self.f=s.faces
        a=topology(self.v,self.f)
        good=not any(a[k] for k in ('boundary','nonmanifold','winding','degenerate','duplicate'))
        a['extra_vertex_link_cycles']=link_audit(self.f,len(self.v)) if good else None
        self.valid=good and a['extra_vertex_link_cycles']==0;self.audit=a
        self.tree=cKDTree(self.v)
        self.normal=normals(self.v,self.f) if 'NORMAL' in part.attrs else None

def _ray_events(t,f,face_ids,a,xy):
    """Ascending full-line intersections. No crop along depth.
    Coalesces coincident consistent source-edge/vertex hits; ambiguous lines
    (grazing, mixed normals, bad alternation) are withheld.
    """
    if not len(t):return [],[]
    uv=[i for i in range(3) if i!=a];p=t[:,:,uv];e=p[:,1]-p[:,0];g=p[:,2]-p[:,0];d=xy-p[:,0]
    det=e[:,0]*g[:,1]-e[:,1]*g[:,0]
    scale=np.maximum(1,np.linalg.norm(e,axis=1)*np.linalg.norm(g,axis=1))
    parallel=abs(det)<=EPS*scale
    # The caller has already filtered transverse AABBs; near-parallel
    # projections in this box are conservatively ambiguous, even if a false positive.
    reasons=['grazing_or_near_parallel'] if parallel.any() else []
    safe=np.where(parallel,1,det);u=(d[:,0]*g[:,1]-d[:,1]*g[:,0])/safe;v=(e[:,0]*d[:,1]-e[:,1]*d[:,0])/safe
    mask=~parallel&(u>=-EPS)&(v>=-EPS)&(u+v<=1+EPS)
    depth=t[:,0,a]+u*(t[:,1,a]-t[:,0,a])+v*(t[:,2,a]-t[:,0,a])
    normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])[:,a]
    active=np.flatnonzero(mask);order=active[np.argsort(depth[active],kind='stable')]
    groups=[]
    for i in order:
        if groups and abs(depth[i]-depth[groups[-1][0]])<=EPS:groups[-1].append(int(i))
        else:groups.append([int(i)])
    events=[]
    for group in groups:
        signs=set(map(int,np.sign(normal[group])));common=set(map(int,f[group[0]]))
        for i in group[1:]:common.intersection_update(map(int,f[i]))
        if len(signs)!=1 or not common:reasons.append('ambiguous_coincident_hit')
        events.append(dict(depth=float(depth[group[0]]),sign=next(iter(signs)) if len(signs)==1 else 0,faces=sorted(int(face_ids[i]) for i in group)))
    if len(events)%2 or any(r['sign']!=(-1 if i%2==0 else 1) for i,r in enumerate(events)):reasons.append('nonalternating_crossings')
    return events,sorted(set(reasons))

def center_scan(q,f,n,h,valid):
    """Use all source triangles on each transverse line, even outside ROI depth."""
    t=q[f];lo=t.min(1);hi=t.max(1);x=(np.arange(n)+.5-n/2)*h
    states=[];rays=[];broad=[]
    for a in range(3):
        uv=[i for i in range(3) if i!=a];pad=EPS+EPS*(hi[:,uv]-lo[:,uv])
        # filter by ROI transverse coordinates only, never depth
        ids0=np.flatnonzero(((lo[:,uv]-pad<=x[-1])&(hi[:,uv]+pad>=x[0])).all(1))
        broad.append(len(ids0));low=lo[ids0][:,uv]-pad[ids0];high=hi[ids0][:,uv]+pad[ids0]
        st=np.full((n,n,n),UNKNOWN,np.int8);rows=[]
        for u in range(n):
            for v in range(n):
                xy=np.array([x[u],x[v]])
                possible=ids0[((low<=xy)&(high>=xy)).all(1)]
                events,reasons=_ray_events(t[possible],f[possible],possible,a,xy)
                if not valid:reasons=sorted(set(reasons+['source_index_topology_invalid']))
                if not reasons:
                    depths=np.array([r['depth'] for r in events])
                    z=(np.searchsorted(depths,x,side='right')%2).astype(np.int8)
                    if len(depths):z[(abs(x[:,None]-depths)<=EPS).any(1)]=UNKNOWN
                    st[:,u,v]=z
                rows.append(dict(axis=a,pixel=[u,v],events=events,reasons=reasons))
        states.append(np.moveaxis(st,0,a));rays.extend(rows)
    s=np.stack(states);center=np.where((s>=0).all(0)&(s==s[0]).all(0),s[0],UNKNOWN).astype(np.int8)
    return center,s,rays,broad

def _sat_cells(t,centers,half):
    """Conservative box/triangle test: strict gap on a normalized SAT axis.
    Near contact is always retained; this is not a distance estimate.
    """
    e=np.roll(t,-1,axis=0)-t
    cross=np.cross(e[:,None,:],np.eye(3)[None,:,:]).reshape(-1,3)
    axes=np.r_[np.eye(3),np.cross(e[0],e[1])[None,:],cross]
    norm=np.linalg.norm(axes,axis=1);axes=axes[norm>EPS];axes/=np.linalg.norm(axes,axis=1)[:,None]
    tv=t@axes.T;cp=centers@axes.T;rad=half*abs(axes).sum(1)
    gap=np.maximum(tv.min(0)-(cp+rad),(cp-rad)-tv.max(0))
    return ~(gap>EPS).any(1)

def clip(t,lo,hi):
    """Barycentric Sutherland-Hodgman triangle / exact cell clipping.
    Closed contacts are retained, including zero-area edge/vertex contacts.
    Output weights refer to the ORIGINAL ordered source triangle.
    """
    w=np.eye(3)
    for a in range(3):
        for boundary,sign in ((lo[a],1),(hi[a],-1)):
            if not len(w):return np.empty((0,3))
            value=sign*(w@t[:,a]-boundary);out=[]
            for i in range(len(w)):
                j=(i+1)%len(w);d,e=value[i],value[j];inside=d>=-EPS;other=e>=-EPS
                if inside:out.append(w[i])
                if inside!=other:
                    # Clip against padded numerical plane for stable closed contacts.
                    alpha=np.clip((d+EPS)/(d-e),0,1)
                    out.append(w[i]+alpha*(w[j]-w[i]))
            if not out:return np.empty((0,3))
            clean=[]
            for p in out:
                if not clean or np.max(abs(p-clean[-1]))>EPS:clean.append(p)
            if len(clean)>1 and np.max(abs(clean[0]-clean[-1]))<=EPS:clean.pop()
            w=np.array(clean)
    return w

def polygon_area(pts):
    if len(pts)<3:return 0.
    return float(np.linalg.norm(np.cross(pts[1:-1]-pts[0],pts[2:]-pts[0]).sum(0))*.5)

def surface_map(q,f,n,h):
    """Padded SAT band and exact source-clipped polygon records, not a mesh."""
    t=q[f];lo=t.min(1);hi=t.max(1);bound=n*h/2
    pad=BAND+EPS
    local=np.flatnonzero(((lo<=bound+pad)&(hi>=-bound-pad)).all(1))
    touch=defaultdict(list);clips=defaultdict(list);links=0
    for face in local:
        tri=t[face]
        first=np.maximum(0,np.ceil((lo[face]-pad+bound)/h-1-EPS).astype(int))
        last=np.minimum(n-1,np.floor((hi[face]+pad+bound)/h+EPS).astype(int))
        if (last<first).any():continue
        cells=np.stack(np.meshgrid(*(np.arange(x,y+1) for x,y in zip(first,last)),indexing='ij'),axis=-1).reshape(-1,3)
        centers=(cells+.5)*h-bound
        take=_sat_cells(tri,centers,h/2+BAND)
        for ij,c in zip(cells[take],centers[take]):
            k=int(np.ravel_multi_index(tuple(ij),(n,n,n)));touch[k].append(int(face));links+=1
            if links>MAX_LINKS:raise ValueError('local face-cell correspondence budget')
            w=clip(tri,c-h/2,c+h/2)
            if len(w):
                pts=w@tri
                need(np.isfinite(w).all() and (w>=-EPS).all() and np.max(abs(w.sum(1)-1))<1e-7 and (pts>=c-h/2-5*EPS).all() and (pts<=c+h/2+5*EPS).all(),'clip correspondence invalid')
                clips[k].append(dict(face=int(face),vertices=f[face].tolist(),weights=w.tolist(),area=polygon_area(pts)))
    return dict(touch),dict(clips),len(local)

def _level(q,f,n,h,valid):
    center,axis,rays,broad=center_scan(q,f,n,h,valid);touch,clips,local=surface_map(q,f,n,h)
    state=center.copy();state.ravel()[list(touch)]=UNKNOWN
    return dict(n=n,h=h,center=center.ravel().tolist(),axes=[a.ravel().tolist() for a in axis],state=state.ravel().tolist(),
        rays=rays,transverse_candidates=broad,local_aabb_faces=local,
        band=[dict(cell=k,faces=touch[k],polygons=clips.get(k,[])) for k in sorted(touch)])

def _cross_scale(coarse,fine):
    n=coarse['n'];fn=fine['n'];c=np.array(coarse['state']);f=np.array(fine['state']).reshape(fn,fn,fn)
    cp={r['cell']:r for r in coarse['band']};fp={r['cell']:r for r in fine['band']}
    stable=[];withheld=[];mapping=[];area_mismatch=[];id_mismatch=[];band_mismatch=[]
    for k in range(n**3):
        ij=np.array(np.unravel_index(k,(n,n,n)));sl=tuple(slice(2*x,2*x+2) for x in ij);ch=f[sl]
        if c[k]>=0 and np.all(ch==c[k]):stable.append(k)
        elif c[k]>=0:withheld.append(k)
        child_ids=[int(np.ravel_multi_index(tuple(2*ij+z),(fn,fn,fn))) for z in np.ndindex(2,2,2)]
        ps=cp.get(k,{'faces':[],'polygons':[]});children=[fp[x] for x in child_ids if x in fp]
        pa={a['face']:a['area'] for a in ps['polygons']};fa=defaultdict(float)
        for r in children:
            for p in r['polygons']:fa[p['face']]+=p['area']
        if set(pa)!=set(fa):id_mismatch.append(k)
        if not set(i for r in children for i in r['faces']).issubset(ps['faces']):band_mismatch.append(k)
        if any(abs(pa.get(i,0)-fa.get(i,0))>3e-6*max(1.,pa.get(i,0)) for i in set(pa)|set(fa)):area_mismatch.append(k)
        if pa or fa:mapping.append(k)
    return dict(stable=stable,coarse_known_withheld=withheld,mapped_parents=mapping,
        face_id_mismatch=id_mismatch,band_mismatch=band_mismatch,area_mismatch=area_mismatch)

def _attributes(source,p,q,levels,protected):
    faces=sorted(set(i for l in levels for r in l['band'] for i in r['faces']))
    vertices=np.unique(source.f[faces]) if faces else np.array([],np.int64)
    near=[]
    if len(vertices):
        rad=max(p['pitch']*EPS,1e-12)
        for i,neighbors in zip(vertices,source.tree.query_ball_point(source.v[vertices],rad)):
            if any(j!=i for j in neighbors):near.append(int(i))
    old=source.s.parts[0].attrs.get('NORMAL')
    authored=[]
    if old is not None and len(vertices):
        a=old[vertices].astype(float);ln=np.linalg.norm(a,axis=1);n=source.normal[vertices]
        bad=(abs(ln-1)>1e-4)|((a*n).sum(1)/np.maximum(ln,1e-30)<math.cos(math.radians(.5)))
        authored=vertices[bad].tolist()
    part=source.s.parts[0]
    return dict(local_faces=faces,local_vertices=len(vertices),protected_faces=sorted(set(faces)&set(protected.tolist())),
        split_or_near_coincident_vertices=near,authored_or_non_area_normals=authored,
        material=part.material,attribute_names=sorted(part.attrs),uv_present=any(k.startswith('TEXCOORD_') for k in part.attrs),
        normal_map=any('normalTexture' in m for m in source.s.document.get('materials',[])),
        custom_or_tangent=any(k.startswith('_') or k=='TANGENT' for k in part.attrs))

def analyze(source,p):
    o,b,h,n,prot=validate_spec(source.s,p);q=(source.v-o)@b/h
    need(np.isfinite(q).all() and np.max(abs(q))<1e7,'normalized coordinate cap')
    levels=[_level(q,source.f,n,1.,source.valid),_level(q,source.f,2*n,.5,source.valid)]
    cross=_cross_scale(*levels);attr=_attributes(source,p,q,levels,prot)
    flags=[]
    if not source.valid:flags.append('source_index_topology_invalid')
    if cross['coarse_known_withheld']:flags.append('coarse_fine_state_not_confirmed')
    if cross['face_id_mismatch'] or cross['band_mismatch'] or cross['area_mismatch']:flags.append('boundary_correspondence_not_reconciled')
    for k in ('protected_faces','split_or_near_coincident_vertices','authored_or_non_area_normals','normal_map','custom_or_tangent'):
        if attr[k]:flags.append(k)
    result=dict(schema='ns17-readonly-v1',source_sha256=source.s.source_sha256,spec=p,audit=source.audit,
        source_topology_valid=source.valid,levels=levels,cross_scale=cross,attributes=attr,flags=sorted(flags),
        status='overlay_only',authorized=False,mesh_edit=False,physical_evidence=False)
    return result|dict(sha256=digest(result))

def verify(source,p,receipt,expected):
    need(receipt.get('sha256')==expected,'receipt pin')
    need(canonical(analyze(source,p))==canonical(receipt),'receipt replay mismatch')
    return receipt
