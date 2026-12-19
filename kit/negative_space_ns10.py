"""NS.10: guarded read-only triangle mesh evidence adapter.
Generic indexed closed triangles can be inspected. Only exact unit lattice
boundary meshes qualify for a local candidate mesh; others get overlays only.
No operation modifies source or authorizes edits. Calibrated grid supplied by
caller; arbitrary self-intersection, texture/UV/rig/GLB transfer not certified.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
import numpy as np
from negative_space_ns8 import (array_digest,digest,canonical,packet_digest,verify,
    independent_review,_guard,model_digest,axes,expand,Packet,validate as validate_packet)
from negative_space_ns9 import review as range_review
EPS=1e-8
MAX_TRIANGLES=100000
MAX_VERTICES=100000
MAX_GRID=64

@dataclass(frozen=True)
class Mesh:
    positions:np.ndarray
    faces:np.ndarray
    rgb:np.ndarray
    material:np.ndarray

@dataclass(frozen=True)
class Grid:
    origin:tuple
    pitch:float
    shape:tuple

@dataclass
class Scan:
    grid:np.ndarray
    known:np.ndarray
    rays:tuple
    source:str
    spec:dict
    audit:dict
    axis_unknown:tuple
    disagreement:int
    sha256:str

def grid_dict(s):
    if len(s.origin)!=3 or len(s.shape)!=3 or any(type(x)!=int or not 2<=x<=MAX_GRID for x in s.shape) or not all(np.isfinite(s.origin)) or not np.isfinite(s.pitch) or s.pitch<=0:raise ValueError("grid calibration")
    return dict(origin=list(map(float,s.origin)),pitch=float(s.pitch),shape=list(s.shape))

def validate(m):
    v,f,c,mat=m.positions,m.faces,m.rgb,m.material
    if not isinstance(v,np.ndarray) or v.dtype!=np.float64 or v.ndim!=2 or v.shape[1]!=3 or not 3<=len(v)<=MAX_VERTICES or not np.isfinite(v).all():raise ValueError("positions")
    if not isinstance(f,np.ndarray) or f.dtype!=np.int64 or f.ndim!=2 or f.shape[1]!=3 or not 1<=len(f)<=MAX_TRIANGLES or f.min()<0 or f.max()>=len(v):raise ValueError("faces")
    if c.dtype!=np.uint8 or c.shape!=v.shape or mat.dtype!=np.int32 or mat.shape!=(len(f),) or np.any(mat< -1):raise ValueError("attributes")
    return m

def mesh_hash(m):
    validate(m);return digest([array_digest(a) for a in (m.positions,m.faces,m.rgb,m.material)])

def audit(m):
    validate(m);v,f=m.positions,m.faces
    used=np.unique(f)
    e=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2);unique,inv,n=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True)
    w=np.bincount(inv,weights=np.where(e[:,0]<e[:,1],1,-1))
    cr=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    area=np.linalg.norm(cr,axis=1)
    # Vertex links must be a single cycle (closed oriented 2-manifold).
    links=defaultdict(list)
    for a,b,c in f.tolist():
        links[a].append((b,c));links[b].append((c,a));links[c].append((a,b))
    badlinks=0
    for edges in links.values():
        adj=defaultdict(set);counts=Counter()
        for a,b in edges:adj[a].add(b);adj[b].add(a);counts[tuple(sorted((a,b)))]+=1
        if any(len(z)!=2 for z in adj.values()) or any(x!=1 for x in counts.values()):badlinks+=1;continue
        todo=[next(iter(adj))];seen=set()
        while todo:
            k=todo.pop()
            if k not in seen:seen.add(k);todo.extend(adj[k]-seen)
        if len(seen)!=len(adj):badlinks+=1
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ids=np.searchsorted(used,unique);graph=coo_matrix((np.ones(len(ids)),(ids[:,0],ids[:,1])),shape=(len(used),len(used))).tocsr()
    comps=int(connected_components(graph,directed=False,return_labels=False))
    return dict(vertices=len(v),referenced_vertices=len(used),faces=len(f),edges=len(unique),components=comps,euler=int(len(used)-len(unique)+len(f)),
        boundary=int(np.sum(n==1)),nonmanifold=int(np.sum(n>2)),winding=int(np.sum(w!=0)),duplicate=int(len(f)-len(np.unique(np.sort(f,axis=1),axis=0))),
        degenerate=int(np.count_nonzero(~np.isfinite(area)|(area<=0))),bad_vertex_links=badlinks)

def valid_audit(a):
    return not any(a[k] for k in ("boundary","nonmanifold","winding","duplicate","degenerate","bad_vertex_links"))

def local_positions(m,s):
    grid_dict(s);v=(m.positions-np.array(s.origin))/s.pitch
    if not np.isfinite(v).all() or (v<-EPS).any() or (v>np.array(s.shape)+EPS).any():raise ValueError("mesh outside registered grid")
    return v

def _plane_scan(v,f,shape,a):
    """Orthographic triangle intersections at canonical pixel centers.
    Coplanar rays, mixed signs, nonadjacent coincident hits and bad parity
    are explicitly unknown. Same-winding shared triangle edges coalesce.
    """
    rem=[k for k in range(3) if k!=a];h,w=shape[rem[0]],shape[rem[1]]
    buckets=defaultdict(list);grazing=set()
    tri=v[f]
    for i,t in enumerate(tri):
        p=t[:,rem];low=np.maximum(np.ceil(p.min(0)-.5-EPS).astype(int),0);high=np.minimum(np.floor(p.max(0)-.5+EPS).astype(int),[h-1,w-1])
        if np.any(high<low):continue
        u,b=p[1]-p[0],p[2]-p[0];det=u[0]*b[1]-u[1]*b[0]
        n=np.cross(t[1]-t[0],t[2]-t[0])[a]
        if abs(det)<=EPS:
            # Projected triangle becomes a segment. If the grid ray sits in
            # that segment, it can lie on the surface: abstain.
            j,k=max(((j,k) for j,k in ((0,1),(1,2),(0,2))),key=lambda z:float(np.linalg.norm(p[z[1]]-p[z[0]])))
            d=p[k]-p[j];dd=float(d@d)
            for x in range(low[0],high[0]+1):
                for y in range(low[1],high[1]+1):
                    q=np.array([x+.5,y+.5])-p[j]
                    lam=float(q@d/dd) if dd>EPS**2 else 0.
                    if -EPS<=lam<=1+EPS and np.linalg.norm(q-lam*d)<=EPS:grazing.add((x,y))
            continue
        for x in range(low[0],high[0]+1):
            for y in range(low[1],high[1]+1):
                q=np.array([x+.5,y+.5])-p[0];b1=(q[0]*b[1]-q[1]*b[0])/det;b2=(u[0]*q[1]-u[1]*q[0])/det
                if b1>=-EPS and b2>=-EPS and b1+b2<=1+EPS:
                    depth=float(t[0,a]+b1*(t[1,a]-t[0,a])+b2*(t[2,a]-t[0,a]));buckets[x,y].append((depth,int(np.sign(n)),i))
    occ=np.zeros((shape[a],h,w),bool);known=np.ones_like(occ);rows={};centers=np.arange(shape[a])+.5
    for px in sorted(set(buckets)|grazing):
        raw=sorted(buckets[px]);groups=[]
        for hit in raw:
            if groups and abs(hit[0]-groups[-1][0][0])<=EPS:groups[-1].append(hit)
            else:groups.append([hit])
        events=[];reasons=[]
        if px in grazing:reasons.append("coplanar_or_grazing")
        for group in groups:
            dep=float(group[0][0]);signs={t[1] for t in group};ids=sorted(t[2] for t in group)
            common=set(map(int,f[ids[0]]))
            for i in ids[1:]:common.intersection_update(map(int,f[i]))
            if len(signs)!=1 or not common:reasons.append("ambiguous_coincident_hit")
            events.append(dict(depth=round(dep,12),sign=next(iter(signs)) if len(signs)==1 else 0,faces=ids))
        if len(events)%2 or any(e["sign"]!=(-1 if i%2==0 else 1) for i,e in enumerate(events)):reasons.append("nonalternating_crossings")
        x,y=px
        if reasons:known[:,x,y]=False
        else:
            depths=np.array([e["depth"] for e in events])
            occ[:,x,y]=np.searchsorted(depths,centers,side="right")%2==1
            if len(depths):known[:,x,y]=~(np.abs(centers[:,None]-depths[None,:])<=EPS).any(1)
        rows[px]=dict(events=events,reasons=sorted(set(reasons)))
    return np.moveaxis(occ,0,a),np.moveaxis(known,0,a),rows

def scan(m,s):
    a=audit(m)
    if not valid_audit(a):raise ValueError("mesh topology rejected: "+canonical(a))
    v=local_positions(m,s);occ=[];known=[];rays=[]
    for k in range(3):
        g,q,r=_plane_scan(v,m.faces,s.shape,k);occ.append(g);known.append(q);rays.append(r)
    agreed=(occ[0]==occ[1])&(occ[0]==occ[2]);allknown=known[0]&known[1]&known[2];valid=allknown&agreed
    # Invalid centers are not background. The False placeholder is never
    # turned into an NS8 packet when the known map contains any false entry.
    grid=occ[0]&valid
    rows=[[[list(k),r[k]] for k in sorted(r)] for r in rays]
    meta=dict(source=mesh_hash(m),spec=grid_dict(s),grid=array_digest(grid),known=array_digest(valid),rays=digest(rows),audit=a)
    return Scan(grid,valid,tuple(rays),meta["source"],meta["spec"],a,tuple(int((~q).sum()) for q in known),int((allknown&~agreed).sum()),digest(meta))

def trace(sc,a,near,u,v):
    if type(a)!=int or a not in (0,1,2) or type(near)!=int or near not in (-1,1) or type(u)!=int or type(v)!=int:raise ValueError("ray index")
    rem=[k for k in range(3) if k!=a];shape=sc.grid.shape
    if not 0<=u<shape[rem[0]] or not 0<=v<shape[rem[1]]:raise ValueError("ray pixel")
    r=sc.rays[a].get((u,v),dict(events=[],reasons=[]));ev=r["events"] if near==-1 else list(reversed(r["events"]))
    g=np.moveaxis(sc.grid,a,0)[:,u,v];known=np.moveaxis(sc.known,a,0)[:,u,v];indices=range(shape[a]) if near==-1 else range(shape[a]-1,-1,-1)
    return dict(schema="ns10-ray-v1",scan=sc.sha256,axis=a,near=near,pixel=[u,v],events=ev,first_hit=ev[0] if ev and not r["reasons"] else None,
        reasons=r["reasons"],cells=[dict(index=i,state="occupied" if known[i] and g[i] else "empty" if known[i] else "unknown") for i in indices],authorized=False)

def boundary_keys(g):
    out=set();s=g.shape
    for a in range(3):
        rem=[i for i in range(3) if i!=a]
        for sign in (-1,1):
            neighbor=np.zeros_like(g)
            q=[slice(None)]*3;r=q.copy()
            if sign==1:q[a]=slice(0,-1);r[a]=slice(1,None)
            else:q[a]=slice(1,None);r[a]=slice(0,-1)
            neighbor[tuple(q)]=g[tuple(r)]
            for x in np.argwhere(g&~neighbor):
                out.add((a,int(x[a])+(sign==1),int(x[rem[0]]),int(x[rem[1]]),sign))
    return out

def face_corners(key):
    a,k,u,v,sign=key;rem=[i for i in range(3) if i!=a];out=[]
    for x,y in ((u,v),(u+1,v),(u+1,v+1),(u,v+1)):
        pos=[0]*3;pos[a]=k;pos[rem[0]]=x;pos[rem[1]]=y;out.append(tuple(pos))
    if (1 if a!=1 else -1)!=sign:out=[out[0],out[3],out[2],out[1]]
    return out

def lattice_certificate(m,s,grid):
    """Exact canonical boundary: unit squares made of two outward triangles.
    Unused vertices allowed (local preview preserves them); duplicate positions
    among original vertices are refused, since attribute seams need a new map.
    """
    v=local_positions(m,s);iv=np.rint(v).astype(np.int64)
    if not np.allclose(v,iv,atol=EPS,rtol=0) or len(np.unique(iv,axis=0))!=len(iv):return None
    groups=defaultdict(list)
    for i,f in enumerate(m.faces):
        t=iv[f];span=t.max(0)-t.min(0);const=np.flatnonzero(span==0)
        if len(const)!=1 or sorted(span.tolist())!=[0,1,1]:return None
        a=int(const[0]);rem=[k for k in range(3) if k!=a];n=int(np.cross(t[1]-t[0],t[2]-t[0])[a])
        if abs(n)!=1:return None
        key=(a,int(t[0,a]),int(t[:,rem[0]].min()),int(t[:,rem[1]].min()),int(np.sign(n)))
        groups[key].append(i)
    if set(groups)!=boundary_keys(grid):return None
    for k,ids in groups.items():
        if len(ids)!=2:return None
        a,b=(set(map(tuple,iv[m.faces[i]])) for i in ids)
        if a|b!=set(face_corners(k)) or len(a&b)!=2:return None
        p,q=sorted(a&b)
        if sum(abs(x-y) for x,y in zip(p,q))!=2:return None
    return dict(groups)

def lattice_mesh(g,s):
    """Synthetic helper: generate exact indexed boundary with RGB/material."""
    v=[];f=[];material=[];idx={}
    for k in sorted(boundary_keys(g)):
        corners=face_corners(k);ids=[]
        for p in corners:
            if p not in idx:idx[p]=len(v);v.append(p)
            ids.append(idx[p])
        f.extend([(ids[0],ids[1],ids[2]),(ids[0],ids[2],ids[3])]);material.extend([k[0],k[0]])
    v=np.array(v,dtype=np.float64)*s.pitch+np.array(s.origin)
    c=np.tile(np.array([82,132,163],np.uint8),(len(v),1))
    return validate(Mesh(v,np.asarray(f,np.int64),c,np.asarray(material,np.int32)))

def _editable_face(key,editable):
    a,k,u,v,sign=key;rem=[i for i in range(3) if i!=a]
    for d in (k-1,k):
        c=[0]*3;c[a]=d;c[rem[0]]=u;c[rem[1]]=v
        if any(not 0<=x<s for x,s in zip(c,editable.shape)) or not editable[tuple(c)]:return False
    return True

def _patch(m,s,old_groups,new_keys):
    old_keys=set(old_groups);drop=sorted(i for k in old_keys-new_keys for i in old_groups[k]);d=set(drop)
    keep=[i for i in range(len(m.faces)) if i not in d]
    v=list(map(tuple,m.positions));rgb=list(map(tuple,m.rgb));faces=m.faces[keep].tolist();mat=m.material[keep].tolist();parents=keep.copy()
    iv=np.rint(local_positions(m,s)).astype(int);lookup={tuple(x):i for i,x in enumerate(iv)}
    for k in sorted(new_keys-old_keys):
        ids=[]
        for corner in face_corners(k):
            if corner not in lookup:
                lookup[corner]=len(v);v.append(tuple(np.array(s.origin)+s.pitch*np.array(corner)));rgb.append((234,163,65))
            ids.append(lookup[corner])
        faces.extend([(ids[0],ids[1],ids[2]),(ids[0],ids[2],ids[3])]);mat.extend([-1,-1]);parents.extend([-1,-1])
    new=validate(Mesh(np.array(v,np.float64),np.array(faces,np.int64),np.array(rgb,np.uint8),np.array(mat,np.int32)))
    return new,keep,drop,parents

def _report(sc):
    return dict(schema="ns10-scan-v1",source=sc.source,scan=sc.sha256,spec=sc.spec,audit=sc.audit,
        occupied=int(sc.grid.sum()),unknown=int((~sc.known).sum()),axis_unknown=list(sc.axis_unknown),disagreement=sc.disagreement,authorized=False,
        caveat="center sampling of registered triangles, not proof of watertight physical volume or global self-intersection freedom")

def bind_packet(m,s,template):
    """Bind caller-supplied observation masks, ROI and RGB grid to scanned
    occupancy. RGB is not inferred from mesh material; unknown centers refuse.
    """
    sc=scan(m,s);validate_packet(template)
    if template.grid.shape!=s.shape or not sc.known.all():raise ValueError("cannot bind unknown or mismatched grid")
    p=validate_packet(Packet(sc.grid.copy(),template.color.copy(),template.roi.copy(),template.protected.copy(),template.views))
    receipt=dict(schema="ns10-binding-v1",source=sc.source,scan=sc.sha256,template=packet_digest(template),packet=packet_digest(p),authorized=False)
    receipt["sha256"]=digest(receipt);return p,receipt

def propose_mesh(m,s,p,j,range_inputs=None,external=None):
    sc=scan(m,s);g,c=verify(p,j);original=mesh_hash(m)
    if p.grid.shape!=s.shape or not sc.known.all() or not np.array_equal(sc.grid,p.grid):raise ValueError("mesh/grid binding requires exact known baseline center occupancy")
    ns9=None;mask=None
    if range_inputs is not None:
        q,response,reg,expected=range_inputs
        if digest(reg)!=expected:raise ValueError("registry pin changed")
        ns9=range_review(p,j,q,response,reg)
    if external is not None:mask=independent_review(p,j,external)
    support=set(ns9["supported"]) if ns9 else set();veto=set(ns9["veto"]) if ns9 else set();conf=set(ns9["conflict"]) if ns9 else set()
    if mask:
        # External explicit masks can veto additions and confirm removal of
        # material on background rays, but never supply positive depth.
        families={v.family for v in p.views}
        eligible=tuple(v for v in external.views if v.family not in families and v.modality=="mask")
        mask_conflict=set()
        if eligible:
            q=Packet(p.grid,p.color,p.roi,p.protected,eligible)
            for a,z in enumerate(axes(q)):
                mask_conflict.update(set(np.flatnonzero(expand(z["conflict"],a,p.grid.shape)).tolist())&set(j["add"]))
        conflict_add=(set(mask["new_addition_veto"])&support)|mask_conflict
        conf|=conflict_add;veto|=set(mask["new_addition_veto"])-support-conf;support-=conf|veto
    veto-=conf
    missing=set(j["add"])-support-veto-conf
    rem=set(mask["removal_mask_witness"]) if mask and not mask["new_foreground_loss"] else set()
    rem&=set(j["remove"])
    overlay=dict(supported=sorted(support),veto=sorted(veto),conflict=sorted(conf),unresolved=sorted(missing),removal_witness=sorted(rem),removal_unresolved=sorted(set(j["remove"])-rem),paint_unmapped=len(j["paint"]))
    proposed=p.grid.copy();proposed.ravel()[list(support)]=True;proposed.ravel()[list(rem)]=False
    candidate=None;guards=[];parents=[];keep=[];drop=[];changed=[];post=None;newscan=None
    old_groups=lattice_certificate(m,s,sc.grid)
    if not support and not rem:guards.append("no_conditionally_supported_geometry")
    elif old_groups is None:guards.append("non_lattice_overlay_only")
    else:
        newkeys=boundary_keys(proposed);changed=sorted(set(old_groups)^newkeys)
        if any(not _editable_face(k,p.roi&~p.protected) for k in changed):guards.append("changed_face_touches_protected_or_outside_scope")
        reasons,_=_guard(p,proposed);guards.extend(reasons)
        if not guards:
            test,keep,drop,parents=_patch(m,s,old_groups,newkeys);post=audit(test)
            if not valid_audit(post):guards.append("candidate_topology_invalid")
            elif lattice_certificate(test,s,proposed) is None:guards.append("candidate_lattice_mismatch")
            elif not (np.array_equal(test.positions[:len(m.positions)],m.positions) and np.array_equal(test.rgb[:len(m.rgb)],m.rgb) and np.array_equal(test.faces[:len(keep)],m.faces[keep]) and np.array_equal(test.material[:len(keep)],m.material[keep])):guards.append("untouched_arrays_changed")
            else:
                try:newscan=scan(test,s)
                except ValueError:guards.append("candidate_scan_invalid")
                if newscan is not None:
                    if not newscan.known.all() or not np.array_equal(newscan.grid,proposed):guards.append("candidate_rescan_mismatch")
                    # Independently compare all rays not intersecting a changed
                    # cell. Face indices are remapped via provenance; depths and
                    # orientation, not compressed candidate IDs, must match.
                    delta=proposed!=p.grid
                    for a in range(3):
                        mask_rays=delta.any(a)
                        for xy in set(sc.rays[a])|set(newscan.rays[a]):
                            if mask_rays[xy]:continue
                            def sig(r):return [(e["depth"],e["sign"]) for e in r.get(xy,{"events":[]})["events"]]
                            if sig(sc.rays[a])!=sig(newscan.rays[a]):guards.append("outside_affected_ray_changed");break
            if not guards:candidate=test
    if candidate is None:keep=[];drop=[];parents=[];post=None;newscan=None
    receipt=dict(schema="ns10-preview-v1",source=original,scan=sc.sha256,packet=packet_digest(p),parent=j["sha256"],range_review=None if ns9 is None else ns9["sha256"],mask_review=None if mask is None else digest(mask),
        status="unapproved_lattice_preview" if candidate is not None else "overlay_only",authorized=False,lattice=old_groups is not None,overlay=overlay,
        guards=sorted(set(guards)),candidate=None if candidate is None else mesh_hash(candidate),candidate_scan=None if newscan is None else newscan.sha256,source_audit=sc.audit,candidate_audit=post,
        retained_source_faces=keep,removed_source_faces=drop,face_parent=parents,changed_boundary_squares=[list(k) for k in changed] if candidate is not None else [],
        caveats=["no source modification or application command","new material -1 and new vertex RGB are preview placeholders","no UV/textures/skin/normals or arbitrary mesh Boolean support","source calibration/provenance conditional; no global arbitrary self-intersection proof"])
    if mesh_hash(m)!=original:raise AssertionError("source changed")
    receipt["sha256"]=digest(receipt)
    return receipt,candidate,sc

def verify_preview(m,s,p,j,receipt,candidate,range_inputs=None,external=None):
    r,c,_=propose_mesh(m,s,p,j,range_inputs,external)
    if canonical(r)!=canonical(receipt) or (c is None)!=(candidate is None) or c is not None and mesh_hash(c)!=mesh_hash(candidate):raise ValueError("preview differs from replay")
    return r

def rollback(m,s,p,j,receipt,candidate,range_inputs=None,external=None):
    verify_preview(m,s,p,j,receipt,candidate,range_inputs,external)
    return Mesh(*(a.copy() for a in (m.positions,m.faces,m.rgb,m.material)))
