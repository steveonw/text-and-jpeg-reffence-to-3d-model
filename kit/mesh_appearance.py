"""Experimental image-guided mesh appearance brush (not geometry reconstruction).

Explicit indexed, closed, oriented triangle meshes, float64 RGB in [0,1].
No implicit alignment, material/UV/skin transfer, source overwrite or geometry inference.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np


@dataclass(frozen=True)
class Mesh:
    positions: np.ndarray
    faces: np.ndarray
    rgb: np.ndarray


def _array(a, dtype):
    x = np.array(a, dtype=dtype, order='C', copy=True)
    x.setflags(write=False)
    return x


def _edges(f):
    directed = f[:, [[0,1],[1,2],[2,0]]].reshape(-1,2)
    e, inv, counts = np.unique(np.sort(directed, axis=1), axis=0,
                               return_inverse=True, return_counts=True)
    return e, inv.reshape(-1,3), counts, directed


def audit(v, f):
    e, inv, counts, directed = _edges(f)
    cross = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
    sums = np.bincount(inv.ravel(), weights=np.where(directed[:,0]<directed[:,1], 1., -1.))
    # Edge connectivity, not a global self-intersection or vertex-link test.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    mat=coo_matrix((np.ones(len(e)), (e[:,0], e[:,1])), shape=(len(v),len(v))).tocsr()
    return dict(vertices=len(v), triangles=len(f), edges=len(e),
                components=int(connected_components(mat,directed=False,return_labels=False)),
                boundary=int(np.sum(counts==1)), nonmanifold=int(np.sum(counts>2)),
                winding=int(np.sum(sums!=0)), duplicate=int(len(f)-len(np.unique(np.sort(f,axis=1),axis=0))),
                zero_area=int(np.sum(np.linalg.norm(cross,axis=1)==0)),
                euler=int(len(v)-len(e)+len(f)),
                area=float(np.linalg.norm(cross,axis=1).sum()/2),
                volume=float(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum()/6))


def mesh(positions, faces, rgb):
    raw=np.asarray(faces)
    if raw.dtype.kind not in 'iu': raise ValueError('integer indices required')
    v=_array(positions,'<f8'); f=_array(raw,'<i8'); c=_array(rgb,'<f8')
    if v.ndim!=2 or v.shape[1:]!=(3,) or c.shape!=v.shape or not len(v): raise ValueError('invalid vertex/RGB shape')
    if f.ndim!=2 or f.shape[1:]!=(3,) or not len(f) or f.min()<0 or f.max()>=len(v): raise ValueError('invalid faces')
    if not np.isfinite(v).all() or not np.isfinite(c).all() or (c<0).any() or (c>1).any(): raise ValueError('invalid positions/RGB')
    if len(np.unique(f))!=len(v): raise ValueError('unused vertices')
    a=audit(v,f)
    if not np.isfinite([a['area'],a['volume']]).all(): raise ValueError('nonfinite geometry audit')
    if any(a[k] for k in ('boundary','nonmanifold','winding','duplicate','zero_area')): raise ValueError('requires closed, consistently wound nondegenerate edge-manifold triangles')
    return Mesh(v,f,c)


def _hash_arrays(*arrays):
    h=sha256()
    for a in arrays:
        a=np.ascontiguousarray(a); h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()


def digest(m):
    return _hash_arrays(m.positions,m.faces,m.rgb)


def _mask(x, n):
    a=np.asarray(x)
    if a.shape!=(n,) or a.dtype!=bool: raise ValueError('explicit boolean selection required')
    return a.copy()


@dataclass(frozen=True)
class Edit:
    before: Mesh
    after: Mesh
    before_hash: str
    after_hash: str
    report: dict
    parent_face: np.ndarray | None = None

    def rollback(self, current):
        if digest(current)!=self.after_hash or digest(self.before)!=self.before_hash:
            raise ValueError('rollback input or snapshot modified')
        return mesh(self.before.positions,self.before.faces,self.before.rgb)


def _edit(old,new,report,parent=None):
    return Edit(old,new,digest(old),digest(new),report,None if parent is None else _array(parent,'<i8'))


# Local conforming shared-edge splits; same planar surface, no smoothing.
def _split(a,b,c,ab,bc,ca):
    mask=int(ab>=0)+2*int(bc>=0)+4*int(ca>=0)
    return (((a,b,c),), ((a,ab,c),(ab,b,c)), ((b,bc,a),(bc,c,a)),
            ((ab,b,bc),(a,ab,bc),(a,bc,c)), ((c,ca,b),(ca,a,b)),
            ((ca,a,ab),(c,ca,ab),(c,ab,b)), ((bc,c,ca),(b,bc,ca),(b,ca,a)),
            ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)))[mask]


def refine(source, selected_faces, max_edge, *, face_budget=250000, passes=8):
    """Refine selected original faces and their shared edges; fail atomically on budget.

    Every child triangle records its original parent. New positions are exact edge
    midpoints (up to floating precision); RGB is linearly interpolated. Selection
    remains attached to original faces. No texture, normal or skin support yet.
    """
    old=mesh(source.positions,source.faces,source.rgb)
    sel=_mask(selected_faces,len(old.faces))
    if not np.isfinite(max_edge) or max_edge<=0 or type(face_budget)!=int or face_budget<len(old.faces) or type(passes)!=int or not 0<=passes<=16:
        raise ValueError('invalid edge target/budget/pass count')
    v,f,c=old.positions.copy(),old.faces.copy(),old.rgb.copy(); parent=np.arange(len(f))
    for count in range(passes+1):
        e,ei,_,_=_edges(f)
        wanted=np.zeros(len(e),bool);wanted[ei[sel[parent]].ravel()]=True
        wanted &= np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)>max_edge
        if not wanted.any(): break
        if count==passes: raise ValueError('edge target not reached within pass limit')
        n=len(f)+int(wanted[ei].sum())
        if n>face_budget: raise ValueError('face budget exceeded; no edit committed')
        chosen=e[wanted]; ids=np.full(len(e),-1,dtype=np.int64); ids[wanted]=np.arange(len(v),len(v)+len(chosen))
        v=np.concatenate((v,v[chosen].mean(axis=1))); c=np.concatenate((c,c[chosen].mean(axis=1)))
        chunks=[_split(*tri,*mids) for tri,mids in zip(f,ids[ei])]
        parent=np.repeat(parent,[len(x) for x in chunks]);f=np.array([t for chunk in chunks for t in chunk],dtype=np.int64)
    new=mesh(v,f,c); a,b=audit(old.positions,old.faces),audit(new.positions,new.faces)
    if a['euler']!=b['euler'] or a['components']!=b['components'] or not np.isclose(a['area'],b['area'],rtol=1e-11,atol=1e-12): raise ValueError('refinement topology/area guard failed')
    # Source vertices are retained in original order, and never displaced.
    return _edit(old,new,dict(operation='conforming_refine',new_vertices=len(v)-len(old.positions),new_triangles=len(f)-len(old.faces),passes=count,max_edge=float(max_edge),face_budget=face_budget,pass_limit=passes,selection_hash=_hash_arrays(sel),before=a,after=b),parent)


@dataclass(frozen=True)
class Guide:
    name: str
    rgb: np.ndarray       # H,W,3 normalized RGB in declared common color space
    valid: np.ndarray     # H,W, bool (trusted image region, not silhouette inference)
    origin: tuple
    right: tuple
    down: tuple
    toward: tuple
    scale: float          # pixels per model unit
    centre: tuple         # pixel-edge coordinate, pixel (i,j) spans [j,j+1) x [i,i+1)


def _guide(g):
    im=np.array(g.rgb,dtype=float,copy=True); valid=np.asarray(g.valid)
    basis=np.array([g.right,g.down,g.toward],float).T; origin=np.asarray(g.origin,float); centre=np.asarray(g.centre,float)
    if not isinstance(g.name,str) or not g.name or im.ndim!=3 or im.shape[2]!=3 or not im.shape[0] or not im.shape[1] or valid.dtype!=bool or valid.shape!=im.shape[:2]: raise ValueError('invalid guide or mask')
    if not np.isfinite(im).all() or (im<0).any() or (im>1).any() or basis.shape!=(3,3) or not np.allclose(basis.T@basis,np.eye(3),rtol=0,atol=1e-8) or origin.shape!=(3,) or centre.shape!=(2,) or not np.isfinite(origin).all() or not np.isfinite(centre).all() or not np.isfinite(g.scale) or g.scale<=0: raise ValueError('invalid guide calibration or RGB')
    return im,valid.copy(),basis,origin,centre


def _sample(m, ids, guide, facing, depth_tol):
    im,valid,basis,origin,centre=_guide(guide);h,w=valid.shape
    p=(m.positions-origin)@basis; p[:,:2]=p[:,:2]*guide.scale+centre
    if not np.isfinite(p).all(): raise ValueError('nonfinite projected points')
    # Candidate self-occlusion at each actual projected vertex ray. Tile indexing
    # avoids an all-pairs ray/triangle array. No claim about hidden reference depth.
    tris=p[m.faces];lo=tris[:,:,:2].min(axis=1);hi=tris[:,:,:2].max(axis=1)
    tile=16; bins={}; nx=(w+tile-1)//tile;ny=(h+tile-1)//tile
    for i in np.flatnonzero((hi[:,0]>=0)&(hi[:,1]>=0)&(lo[:,0]<w)&(lo[:,1]<h)):
        a=np.maximum(np.floor(lo[i]/tile),0).astype(int);b=np.minimum(np.floor(hi[i]/tile),[nx-1,ny-1]).astype(int)
        for y in range(a[1],b[1]+1):
            for x in range(a[0],b[0]+1): bins.setdefault((x,y),[]).append(i)
    bins={k:np.asarray(v,dtype=int) for k,v in bins.items()}
    v=m.positions;f=m.faces;cr=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    normals=np.zeros_like(v);np.add.at(normals,f.ravel(),np.repeat(cr,3,axis=0));normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-30)
    rgb=np.zeros((len(ids),3));good=np.zeros(len(ids),bool); reason=dict(outside=0,invalid=0,grazing=0,occluded_or_unresolved=0,visible=0)
    for k,i in enumerate(ids):
        x,y,z=p[i];ix,iy=int(np.floor(x)),int(np.floor(y))
        if not (0<=ix<w and 0<=iy<h): reason['outside']+=1;continue
        if not valid[iy,ix]: reason['invalid']+=1;continue
        if normals[i]@basis[:,2]<facing:reason['grazing']+=1;continue
        which=bins.get((ix//tile,iy//tile),np.empty(0,dtype=int));t=tris[which]
        a=t[:,1,:2]-t[:,0,:2];b=t[:,2,:2]-t[:,0,:2];q=np.array([x,y])-t[:,0,:2]
        det=a[:,0]*b[:,1]-a[:,1]*b[:,0];ok=np.abs(det)>1e-14
        u=np.divide(q[:,0]*b[:,1]-q[:,1]*b[:,0],det,out=np.zeros_like(det),where=ok);s=np.divide(a[:,0]*q[:,1]-a[:,1]*q[:,0],det,out=np.zeros_like(det),where=ok)
        inside=ok&(u>=-1e-9)&(s>=-1e-9)&(u+s<=1+1e-9)
        zz=t[:,0,2]+u*(t[:,1,2]-t[:,0,2])+s*(t[:,2,2]-t[:,0,2]);front=zz[inside]
        if not len(front) or abs(front.max()-z)>depth_tol:reason['occluded_or_unresolved']+=1;continue
        good[k]=True;rgb[k]=im[iy,ix];reason['visible']+=1
    reason['guide_hash']=_hash_arrays(im,valid,basis,origin,centre,np.array([guide.scale],dtype='<f8'))
    return rgb,good,reason


def paint(source, selected_vertices, guides, *, strength=1., conflict=.12, min_facing=.2, depth_tolerance=1e-7):
    """Explicit opt-in image color samples. Model-visible only; conflicts abstain.

    Guide alignment is supplied by caller, not inferred or authenticated.
    Never edits geometry or claims source depth. Duplicated guide IDs rejected.
    """
    old=mesh(source.positions,source.faces,source.rgb);selection=_mask(selected_vertices,len(old.positions));ids=np.flatnonzero(selection);guides=list(guides)
    if not guides or len({g.name for g in guides})!=len(guides): raise ValueError('unique, nonempty guide set required')
    if not 0<=strength<=1 or not 0<=conflict<=1 or not 0<min_facing<=1 or not np.isfinite(depth_tolerance) or not 0<depth_tolerance<=1e-5:raise ValueError('invalid brush parameters')
    samples=[];valids=[];details={}
    for g in guides:
        s,ok,reason=_sample(old,ids,g,min_facing,depth_tolerance);samples.append(s);valids.append(ok);details[g.name]=reason
    s=np.stack(samples);ok=np.stack(valids);support=ok.sum(axis=0);lo=np.where(ok[:,:,None],s,np.inf).min(axis=0);hi=np.where(ok[:,:,None],s,-np.inf).max(axis=0)
    good=(support>0)&((hi-lo).max(axis=1)<=conflict);c=old.rgb.copy();avg=np.sum(np.where(ok[:,:,None],s,0),axis=0)/np.maximum(support[:,None],1)
    c[ids[good]]=c[ids[good]]*(1-strength)+avg[good]*strength
    new=mesh(old.positions,old.faces,c)
    report=dict(operation='image_guided_rgb',selected=len(ids),accepted=int(good.sum()),unobserved=int((support==0).sum()),conflicts=int(((support>0)&~good).sum()),changed=int(np.any(c!=old.rgb,axis=1).sum()),guides=details,geometry_unchanged=True,selection_hash=_hash_arrays(selection),strength=float(strength),conflict_threshold=float(conflict),min_facing=float(min_facing),depth_tolerance=float(depth_tolerance),meaning='art-directed RGB only; candidate visibility is not measured reference geometry')
    return _edit(old,new,report)
