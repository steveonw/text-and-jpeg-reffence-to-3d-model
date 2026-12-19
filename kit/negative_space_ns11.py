"""NS.11 static GLB evidence bridge. Source bytes remain authoritative.

No mesh edits, pose evaluation, texture rendering, occupancy or authorization.
Ray maps describe the supplied model, never physical depth of a reference.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json
import numpy as np
from controlled_skinning_glb import _read, _access, _get, _need
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
MAX_FACES=2_000_000
MAX_VERTS=2_000_000
MAX_PIXELS=4_194_304
EPS=1e-9
TIE=1e-8

def sha(raw): return hashlib.sha256(raw).hexdigest()

def _array(value,shape,label):
    try: x=np.asarray(value,dtype=np.float64)
    except (TypeError,ValueError) as e: raise ValueError(label) from e
    _need(x.shape==shape and np.isfinite(x).all(),label)
    return x

def transform(node):
    if 'matrix' in node:
        _need(not any(k in node for k in ('translation','rotation','scale')),'matrix plus TRS')
        m=_array(node['matrix'],(16,),'matrix').reshape(4,4,order='F')
        _need(np.array_equal(m[3],[0,0,0,1]),'non-affine transform')
    else:
        x,y,z,w=_array(node.get('rotation',[0,0,0,1]),(4,),'rotation')
        _need(abs(x*x+y*y+z*z+w*w-1)<1e-5,'non-unit quaternion')
        r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        m=np.eye(4);m[:3,:3]=r@np.diag(_array(node.get('scale',[1,1,1]),(3,),'scale'))
        m[:3,3]=_array(node.get('translation',[0,0,0]),(3,),'translation')
    _need(np.isfinite(m).all() and abs(np.linalg.det(m[:3,:3]))>1e-15,'singular transform')
    return m

@dataclass(frozen=True)
class Part:
    node:int
    mesh:int
    primitive:int
    material:int|None
    matrix:np.ndarray
    attrs:dict
    accessor_ids:dict
    indices:int|None
    first_vertex:int
    first_face:int
    count:int

@dataclass(frozen=True)
class Scene:
    document:dict
    binary:bytes
    raw:bytes
    source_sha256:str
    scene_index:int
    positions:np.ndarray
    faces:np.ndarray
    parts:tuple

def _decoded(a,meta):
    if meta.get('normalized',False):
        return np.maximum(a.astype(float)/np.iinfo(a.dtype).max,-1.)
    return a.astype(np.float64)

def load(path,scene_index=None):
    d,b,raw=_read(path)
    _need(not d.get('extensionsUsed') and not d.get('extensions'),'extended GLB unsupported')
    _need(not d.get('animations'),'animation evaluation unsupported')
    # No external dependencies; image bytes not interpreted. Opaque image payloads
    # remain inside the source GLB, including UVs and material records.
    for image in d.get('images',[]):
        _need(isinstance(image,dict) and 'uri' not in image and image.get('mimeType') in ('image/png','image/jpeg'),'external/unsupported image')
        q=_get(d.get('bufferViews'),image.get('bufferView'),'image bufferView')
        off=q.get('byteOffset',0);sz=q.get('byteLength')
        _need(q.get('buffer')==0 and type(off) is int and type(sz) is int and off>=0 and sz>0 and off+sz<=d['buffers'][0]['byteLength'],'image bounds')
    scenes=d.get('scenes',[])
    if scene_index is None:
        _need('scene' in d or len(scenes)==1,'explicit scene required')
        scene_index=d.get('scene',0)
    scene=_get(scenes,scene_index,'scene')
    nodes=d.get('nodes',[]); parts=[]; verts=[];faces=[]; nv=nf=0;seen=set()
    def walk(i,parent,depth):
        nonlocal nv,nf
        _need(depth<=128,'scene too deep')
        node=_get(nodes,i,'node');_need(i not in seen,'cycle or multiple active parents');seen.add(i)
        _need('skin' not in node and 'weights' not in node and 'extensions' not in node,'skin, morph or extension unsupported')
        m=parent@transform(node);_need(np.isfinite(m).all() and abs(np.linalg.det(m[:3,:3]))>1e-15,'invalid world transform')
        if 'mesh' in node:
            mesh=_get(d.get('meshes'),node['mesh'],'mesh')
            _need('weights' not in mesh and 'extensions' not in mesh,'mesh morph or extension')
            ps=mesh.get('primitives');_need(isinstance(ps,list) and ps,'missing primitives')
            for j,p in enumerate(ps):
                _need(isinstance(p,dict) and p.get('mode',4)==4 and 'targets' not in p and 'extensions' not in p,'only rigid triangle lists')
                attrs=p.get('attributes');_need(isinstance(attrs,dict) and 'POSITION' in attrs,'position required')
                # Enforce vertex attribute cardinality and supported raw layouts.
                arrays={}
                for key,idx in attrs.items():
                    meta=_get(d.get('accessors'),idx,'attribute')
                    _need(meta.get('count',0)<=MAX_VERTS,'attribute resource cap')
                    _need(not key.startswith(('JOINTS_','WEIGHTS_')),'skinning attributes unsupported')
                    _need(meta.get('type') in ('SCALAR','VEC2','VEC3','VEC4'),'unsupported attribute layout')
                    a=_access(d,b,idx,normalized=True)
                    _need(not meta.get('normalized') or a.dtype.kind in 'iu' and a.dtype.itemsize<=2,'invalid normalization')
                    if key=='POSITION' or key=='NORMAL':
                        _need(a.shape[1]==3 and meta['componentType']==5126 and not meta.get('normalized'),'float vec3 required')
                    elif key=='TANGENT':
                        _need(a.shape[1]==4 and meta['componentType']==5126,'float vec4 tangent')
                    elif key.startswith('TEXCOORD_'):
                        _need(a.shape[1]==2 and (a.dtype.kind=='f' or a.dtype.kind=='u' and a.dtype.itemsize<=2 and meta.get('normalized')),'UV layout')
                    elif key.startswith('COLOR_'):
                        _need(a.shape[1] in (3,4) and (a.dtype.kind=='f' or a.dtype.kind=='u' and a.dtype.itemsize<=2 and meta.get('normalized')),'color layout')
                    elif not key.startswith('_'):raise ValueError('unsupported attribute semantic')
                    arrays[key]=a
                v=arrays['POSITION'];n=len(v);_need(n>=3 and all(len(a)==n for a in arrays.values()),'attribute length mismatch')
                if 'indices' in p:
                    a=_get(d['accessors'],p['indices'],'indices')
                    _need(a.get('count',0)<=MAX_FACES*3,'index resource cap')
                    ids=_access(d,b,p['indices'],kind=('SCALAR',),components=(5121,5123,5125)).reshape(-1)
                    _need(ids.max()<n,'index range')
                else: ids=np.arange(n)
                _need(len(ids)>=3 and len(ids)%3==0,'triangle index count')
                f=ids.astype(np.int64).reshape(-1,3);_need(nv+n<=MAX_VERTS and nf+len(f)<=MAX_FACES,'scene resource cap')
                material=p.get('material')
                if 'material' in p:
                    mat=_get(d.get('materials'),material,'material')
                    _need(mat.get('alphaMode','OPAQUE')=='OPAQUE' and not mat.get('extensions'),'transparent/extended material unsupported')
                vv=v.astype(np.float64)@m[:3,:3].T+m[:3,3]
                _need(np.isfinite(vv).all(),'nonfinite world positions')
                parts.append(Part(i,node['mesh'],j,material,m.copy(),arrays,dict(attrs),p.get('indices'),nv,nf,len(f)))
                verts.append(vv);faces.append(f+nv);nv+=n;nf+=len(f)
        kids=node.get('children',[]);_need(isinstance(kids,list),'children')
        for k in kids:walk(k,m,depth+1)
    roots=scene.get('nodes',[]);_need(isinstance(roots,list),'scene roots')
    for i in roots:walk(i,np.eye(4),0)
    _need(parts,'empty active triangle scene')
    position=np.concatenate(verts);triangles=np.concatenate(faces)
    position.setflags(write=False);triangles.setflags(write=False)
    for part in parts:
        part.matrix.setflags(write=False)
        for arr in part.attrs.values():arr.setflags(write=False)
    return Scene(d,b,raw,sha(raw),scene_index,position,triangles,tuple(parts))

def exact_copy(s,path):
    """Only byte-for-byte archival copy, never reserialize or overwrite."""
    _need(sha(s.raw)==s.source_sha256,'source digest mismatch')
    with Path(path).open('xb') as w:w.write(s.raw)
    _need(sha(Path(path).read_bytes())==s.source_sha256,'copy digest mismatch')

def topology(v,f):
    """Raw index topology. No seam weld, no global self-intersection proof."""
    e=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    edge,inv,c=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True)
    wind=np.bincount(inv,weights=np.where(e[:,0]<e[:,1],1,-1))
    used=np.unique(f);ij=np.searchsorted(used,edge);g=coo_matrix((np.ones(len(ij)),(ij[:,0],ij[:,1])),shape=(len(used),len(used))).tocsr()
    components=connected_components(g,directed=False,return_labels=False)
    areas=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
    return dict(vertices=len(v),referenced_vertices=len(used),triangles=len(f),edges=len(edge),components=int(components),boundary=int((c==1).sum()),nonmanifold=int((c>2).sum()),winding=int(((c==2)&(wind!=0)).sum()),degenerate=int((areas==0).sum()),duplicate=int(len(f)-len(np.unique(np.sort(f,axis=1),axis=0))),euler=int(len(used)-len(edge)+len(f)))

def inventory(s):
    return dict(schema="ns11-static-scene-v1",source_sha256=s.source_sha256,scene=s.scene_index,vertices=len(s.positions),triangles=len(s.faces),bounds=[s.positions.min(0).tolist(),s.positions.max(0).tolist()],images=len(s.document.get('images',[])),materials=len(s.document.get('materials',[])),parts=[dict(node=p.node,mesh=p.mesh,primitive=p.primitive,material=p.material,matrix=p.matrix.tolist(),first_face=p.first_face,count=p.count,first_vertex=p.first_vertex,attributes={k:dict(accessor=p.accessor_ids[k],dtype=str(a.dtype),shape=list(a.shape),sha256=sha(a.tobytes())) for k,a in p.attrs.items()},indices=p.indices,mirrored=bool(np.linalg.det(p.matrix[:3,:3])<0)) for p in s.parts],topology=topology(s.positions,s.faces),authorized=False)

def project(s,cam):
    size=cam['size'];_need(isinstance(size,(tuple,list)) and len(size)==2 and all(type(x) is int and x>0 for x in size) and size[0]*size[1]<=MAX_PIXELS,'camera size')
    basis=np.column_stack([_array(cam[k],(3,),k) for k in ('right','down','toward_camera')])
    _need(np.allclose(basis.T@basis,np.eye(3),atol=1e-7,rtol=0),'camera basis not orthonormal')
    scale=cam['pixels_per_unit'];_need(type(scale) in (int,float) and np.isfinite(scale) and scale>0,'camera scale')
    xyz=(s.positions-_array(cam['origin'],(3,),'origin'))@basis
    xyz[:,:2]=xyz[:,:2]*scale+_array(cam['centre_px'],(2,),'centre')
    _need(np.isfinite(xyz).all() and np.max(np.abs(xyz[:,:2]))<1e9,'projection bounds')
    return xyz

def _candidates(t,w,h):
    """Enumerate pixel-center intersections in bounded batches, two-pass caller."""
    for base in range(0,len(t),8192):
        a=t[base:base+8192]
        lo=np.maximum(np.ceil(a[:,:,:2].min(1)-.5-EPS),0).astype(np.int64)
        hi=np.minimum(np.floor(a[:,:,:2].max(1)-.5+EPS),[w-1,h-1]).astype(np.int64)
        ext=np.maximum(hi-lo+1,0);sizes=ext.prod(1);ends=np.cumsum(sizes);total=int(ends[-1])
        # Even huge screen-covering triangles cannot allocate an unbounded array.
        for start in range(0,total,300_000):
            q=np.arange(start,min(start+300_000,total));i=np.searchsorted(ends,q,side='right')
            k=q-(ends[i]-sizes[i]);x=lo[i,0]+k%ext[i,0];y=lo[i,1]+k//ext[i,0]
            tr=a[i];u=tr[:,1]-tr[:,0];v=tr[:,2]-tr[:,0]
            det=u[:,0]*v[:,1]-u[:,1]*v[:,0];ok=np.abs(det)>EPS
            dx=x+.5-tr[:,0,0];dy=y+.5-tr[:,0,1]
            safe=np.where(ok,det,1.)
            b1=(dx*v[:,1]-dy*v[:,0])/safe;b2=(u[:,0]*dy-u[:,1]*dx)/safe
            ok&=(b1>=-EPS)&(b2>=-EPS)&(b1+b2<=1+EPS)
            depth=tr[:,0,2]+b1*u[:,2]+b2*v[:,2]
            if np.any(ok):yield y[ok]*w+x[ok],(i[ok]+base),depth[ok]

def raster(s,cam):
    """Two-sided geometric first surface, not composited materials or RGB.
    Edge-on triangles ignored; all near-equal first hits flagged, deterministic
    minimum face ID only for display. No occupancy/parity or empty-space proof.
    """
    p=project(s,cam);w,h=cam['size'];t=p[s.faces]
    z=np.full(w*h,-np.inf);ids=np.full(w*h,len(t),np.int32);count=np.zeros(w*h,np.int32)
    for pixel,face,d in _candidates(t,w,h):np.maximum.at(z,pixel,d)
    for pixel,face,d in _candidates(t,w,h):
        q=np.abs(d-z[pixel])<=TIE
        np.minimum.at(ids,pixel[q],face[q]);np.add.at(count,pixel[q],1)
    ids[ids==len(t)]=-1
    return dict(depth=z.reshape(h,w),face=ids.reshape(h,w),ties=count.reshape(h,w)>1,source_sha256=s.source_sha256,scene=s.scene_index,authorized=False)

def face_record(s,face):
    _need(type(face) is int and 0<=face<len(s.faces),'face id')
    p=next(p for p in s.parts if p.first_face<=face<p.first_face+p.count)
    local=s.faces[face]-p.first_vertex
    return dict(global_face=face,node=p.node,mesh=p.mesh,primitive=p.primitive,local_face=face-p.first_face,local_vertices=local.tolist(),material=p.material,attribute_accessors=p.accessor_ids,mirrored=bool(np.linalg.det(p.matrix[:3,:3])<0))

def trace(s,cam,col,row):
    p=project(s,cam);w,h=cam['size']
    _need(type(col) is int and type(row) is int and 0<=col<w and 0<=row<h,'pixel outside camera')
    t=p[s.faces];a=t[:,0];u=t[:,1]-a;v=t[:,2]-a
    d=u[:,0]*v[:,1]-u[:,1]*v[:,0];good=np.abs(d)>EPS;safe=np.where(good,d,1)
    dx=col+.5-a[:,0];dy=row+.5-a[:,1]
    b=(dx*v[:,1]-dy*v[:,0])/safe;c=(u[:,0]*dy-u[:,1]*dx)/safe
    ok=good&(b>=-EPS)&(c>=-EPS)&(b+c<=1+EPS)
    depth=a[:,2]+b*u[:,2]+c*v[:,2];ii=np.flatnonzero(ok);ii=ii[np.lexsort((ii,-depth[ii]))]
    hits=[]
    for i in ii.tolist():
        bary=np.array([1-b[i]-c[i],b[i],c[i]])
        rec=face_record(s,i);part=next(p for p in s.parts if p.first_face<=i<p.first_face+p.count);local=rec['local_vertices']
        attrs={}
        for key,ar in part.attrs.items():
            if key.startswith(('TEXCOORD_','COLOR_')):
                attrs[key]=(bary@_decoded(ar[local],s.document['accessors'][part.accessor_ids[key]])).tolist()
        hits.append(dict(**rec,depth=float(depth[i]),barycentric=bary.tolist(),world=(bary@s.positions[s.faces[i]]).tolist(),interpolated_attributes=attrs))
    tied=bool(len(ii)>1 and depth[ii[0]]-depth[ii[1]]<=TIE)
    # Degenerate projected rays may run along a triangle; their excluded
    # geometry cannot certify free space even if no ordinary intersections.
    mins=t[:,:,:2].min(1);maxs=t[:,:,:2].max(1);q=np.array([col+.5,row+.5])
    grazing=bool(np.any(~good&np.all((mins-EPS<=q)&(q<=maxs+EPS),axis=1)))
    return dict(source_sha256=s.source_sha256,scene=s.scene_index,pixel=[col,row],hits=hits,first_hit=hits[0] if hits and not tied and not grazing else None,tie=tied,grazing_possible=grazing,authorized=False)

def compare_masks(rendered,reference,exact_background,*,available=None,margin=2):
    """RGB-based reference masks remain hypotheses. No edits or range claims."""
    from scipy.ndimage import distance_transform_edt
    r=np.asarray(rendered);f=np.asarray(reference);b=np.asarray(exact_background)
    _need(r.dtype==f.dtype==b.dtype==np.bool_ and r.ndim==2 and r.shape==f.shape==b.shape and r.size>0,'boolean aligned masks')
    _need(type(margin) in (int,float) and np.isfinite(margin) and margin>=0,'margin')
    a=np.ones(r.shape,bool) if available is None else np.asarray(available)
    _need(a.dtype==np.bool_ and a.shape==r.shape,'availability')
    def dist(x):
        return distance_transform_edt(~x) if x.any() else np.full(x.shape,np.inf)
    missing=a&f&~r;extra=a&~f&r
    # Unavailable neighbors cannot certify the distance margin.
    deep_missing=missing&(dist(r|~a)>margin)
    deep_extra=extra&b&(dist(f|~a)>margin)
    union=(r|f)&a
    return dict(missing=missing,extra=extra,deep_missing=deep_missing,deep_extra=deep_extra,uncertain=(missing|extra)&~(deep_missing|deep_extra),unknown=~a,metrics=dict(iou=float(((r&f)&a).sum()/union.sum()) if union.any() else None,missing=int(missing.sum()),extra=int(extra.sum()),deep_missing=int(deep_missing.sum()),deep_exact_extra=int(deep_extra.sum()),unknown=int((~a).sum()),authorized=False))
