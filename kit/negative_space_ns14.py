"""NS.14 bounded adaptive original-face patch construction, read-only.
Search is heuristic; acceptance uses unchanged NS.13 geometry/normal/clearance
guards. No displacement, range request, candidate mesh or authorization.
"""
import heapq
from collections import defaultdict,Counter
import numpy as np
from negative_space_ns12 import EPS,MAX_PATCH,need,ids,cross2,digest
from negative_space_ns13 import SceneIndex,clear_prism

MAX_STATES=96
MAX_RADIUS_MULTIPLIER=3.0
MAX_BRANCH_REFLEX=3

def basis(normal):
    n=np.asarray(normal,dtype=float);length=np.linalg.norm(n)
    need(np.isfinite(length) and length>0,'undefined construction frame')
    n=n/length;u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u)
    return np.stack([u,np.cross(n,u),n],axis=1)

def seed_vertex(index,face):
    need(type(face) is int and 0<=face<len(index.f),'invalid original seed face')
    ff=index.f[face];pts=index.v[ff]
    # Explicit vertex-ID tiebreak, independent of ordering of triangle corners.
    return int(min(zip(np.linalg.norm(pts-pts.mean(0),axis=1),ff),key=lambda z:(z[0],z[1]))[1])

def rim(f,patch):
    """One oriented boundary loop or refuse; local patch topology only."""
    edges=defaultdict(list)
    for i,(a,b,c) in zip(patch,f[list(patch)].tolist()):
        for x,y in ((a,b),(b,c),(c,a)):edges[tuple(sorted((x,y)))].append((x,y,i))
    boundary=[]
    for v in edges.values():
        need(len(v)<=2,'patch edge nonmanifold')
        if len(v)==1:boundary.append(v[0])
        else:need(v[0][:2]==v[1][:2][::-1],'patch winding')
    need(len(boundary)>=3,'patch boundary missing')
    nxt={a:b for a,b,_ in boundary}
    need(len(nxt)==len(boundary) and len(set(nxt.values()))==len(nxt),'patch boundary branch')
    loop=[min(nxt)]
    for _ in range(len(nxt)-1):
        k=nxt.get(loop[-1]);need(k is not None and k not in loop,'multiple boundary loops');loop.append(k)
    need(nxt.get(loop[-1])==loop[0],'open patch boundary')
    return np.array(loop,np.int64)

def evaluate(index,q,patch,protected,max_faces,max_radius):
    """Cheap search ordering, never a certificate."""
    need(len(patch)<=max_faces,'patch face budget')
    need(not set(patch)&protected,'protected face in patch')
    ff=index.f[list(patch)];used=np.unique(ff)
    need(np.max(np.linalg.norm(q[used],axis=1))<=max_radius,'patch radius budget')
    t=q[ff,:2];need((cross2(t[:,1]-t[:,0],t[:,2]-t[:,0])>EPS).all(),'folded or degenerate projection')
    loop=rim(index.f,patch);poly=q[loop,:2];dv=np.roll(poly,-1,axis=0)-poly;ln=np.linalg.norm(dv,axis=1)
    need((ln>EPS).all(),'short boundary edge')
    side=cross2(dv[:,None,:],poly[None,:,:]-poly[:,None,:])/ln[:,None]
    depth=np.maximum(0,-side.min(1)-EPS)
    # Rank true projected concavity, not 3D smoothness or resemblance to truth.
    turn=cross2(np.roll(dv,1,axis=0),dv)/(np.roll(ln,1)+ln)
    reflex=np.flatnonzero(turn<-EPS/16)
    if np.any(depth>0) and len(reflex)==0:
        j=int(np.argmax(depth));reflex=np.array([j,(j+1)%len(loop)])
    ranking=sorted(reflex.tolist(),key=lambda j:(float(turn[j]),int(loop[j])))
    return loop,ranking,float(depth.max()),float(depth.sum()),np.flatnonzero(depth>0).tolist()

def branches(index,patch,loop,reflex):
    """Resolve reflex corners via entire incident fan or either boundary edge."""
    old=set(patch)
    for j in reflex[:MAX_BRANCH_REFLEX]:
        i=int(loop[j]);others=(int(loop[(j-1)%len(loop)]),int(loop[(j+1)%len(loop)]))
        incident=index.one_ring(i)
        yield tuple(sorted(old|set(incident.tolist())))
        for k in others:
            adjacent=incident[np.isin(index.f[incident],k).any(1)]
            yield tuple(sorted(old|set(adjacent.tolist())))

def close_concavity(index,patch,loop,bad_edges):
    # A nonsupporting oriented boundary edge has other patch vertices on its
    # exterior side. Add its original neighboring triangle; batch all such
    # edges, then recalculate the boundary. No new triangulation or hull faces.
    old=set(patch)
    for j in bad_edges:
        a,k=int(loop[j]),int(loop[(j+1)%len(loop)])
        incident=index.one_ring(a)
        old.update(incident[np.isin(index.f[incident],k).any(1)].tolist())
    return tuple(sorted(old))

def _certificate(index,p):
    q,patch,used,loop,interior,poly,dv,ln,*_=index.region(p)
    chosen,affected,normal_ids,halo=index.normal_scope(p,patch,interior)
    nearby=clear_prism(q,index.f,patch,used,loop,poly,dv,ln,q)
    return dict(fixed_boundary=loop.tolist(),normal_vertices=normal_ids.tolist(),normal_support_faces=halo.tolist(),affected_faces=affected.tolist(),stationary_broad_phase_faces=nearby)

def baseline(index,face,protected_faces=()):
    """Repeat NS.13 one-, two-, and three-ring policy, same original vertex."""
    i=seed_vertex(index,face);ring=index.one_ring(i)
    normal=index.local_normals(index.v,np.array([i]),ring)[0];b=basis(normal);rows=[]
    for r in (1,2,3):
        used=np.unique(index.f[ring]);scale=float(np.linalg.norm(index.v[used]-index.v[i],axis=1).max())
        p=dict(source_sha256=index.s.source_sha256,origin=index.v[i].tolist(),basis=b.tolist(),scale=scale,patch_faces=ring.tolist(),vertices=[i],protected_faces=list(protected_faces))
        row=dict(ring=r,faces=len(ring))
        try:_certificate(index,p);row['status']='eligible'
        except ValueError as e:row.update(status='guard',reason=str(e))
        rows.append(row);ring=index.incident(used)
    return rows

def construct(index,face,protected_faces=(),*,max_faces=MAX_PATCH,max_states=MAX_STATES,max_radius=MAX_RADIUS_MULTIPLIER):
    """Input: source original face ID and protected face IDs. Output: stationary
    patch + original IDs, or explicit guard. Bounded per frame, never expands
    past fixed radius or face cap. First certified result, not best or unique.
    """
    need(type(max_faces) is int and 1<=max_faces<=MAX_PATCH,'patch face budget')
    need(type(max_states) is int and 1<=max_states<=MAX_STATES,'search state budget')
    need(type(max_radius) in (int,float) and np.isfinite(max_radius) and 1<=max_radius<=MAX_RADIUS_MULTIPLIER,'patch radius budget')
    protected=set(ids(list(protected_faces),len(index.f),'protected face IDs').tolist())
    i=seed_vertex(index,face);affected=index.one_ring(i);normal_ids=np.unique(index.f[affected]);halo=index.incident(normal_ids)
    used=np.unique(index.f[halo]);scale=float(np.linalg.norm(index.v[used]-index.v[i],axis=1).max())
    base=dict(schema='ns14-region-v1',source_sha256=index.s.source_sha256,seed_face=face,seed_vertex=i,required_halo_faces=halo.tolist(),normal_vertices=normal_ids.tolist(),scale=scale,max_faces=max_faces,max_states_per_frame=max_states,max_radius_multiplier=max_radius,protected_faces=sorted(protected),authorized=False,displacement=None,physical_ranges=0)
    history=[]
    def refused(reason):
        return base|dict(status='guard',reason=reason,frames=history,patch=None)
    if not np.isfinite(scale) or not 1e-8<=scale<=1e5:return refused('local scale')
    if protected.intersection(halo.tolist()):return refused('protected face in normal support')
    if len(halo)>max_faces:return refused('required halo exceeds patch face budget')
    n=index.local_normals(index.v,np.array([i]),affected)[0]
    tri=index.v[index.f[face]];fn=np.cross(tri[1]-tri[0],tri[2]-tri[0]);fn/=np.linalg.norm(fn)
    t=index.v[index.f[halo]];hn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]).sum(0)
    directions=[]
    for name,v in [('seed_normal',n),('seed_face_normal',fn),('halo_normal',hn)]:
        if np.linalg.norm(v)==0:continue
        v=v/np.linalg.norm(v)
        if all(v@prev<np.cos(np.deg2rad(.25)) for _,prev in directions):directions.append((name,v))
    all_failures=Counter()
    for name,v in directions:
        b=basis(v);q=(index.v-index.v[i])@b/scale
        seen=set();front=[];fail=Counter();popped=0;best=None;terminal_checks=0;closure_steps=0
        def push(patch):
            nonlocal best
            if patch in seen or len(seen)>=max_states:return None
            seen.add(patch)
            try:loop,reflex,depth,total,bad=evaluate(index,q,patch,protected,max_faces,max_radius)
            except ValueError as e:fail[str(e)]+=1;return None
            key=(depth,total,len(patch),patch)
            if best is None or key<best[0]:best=(key,patch)
            item=(key,loop.tolist(),reflex,bad)
            heapq.heappush(front,item)
            return item
        init=tuple(halo.tolist());item=push(init)
        # Compact search can resolve a single notch quickly. First make a
        # bounded deterministic batch-closure path available to the queue;
        # otherwise many tiny branches may use the whole state budget.
        for _ in range(min(18,max_states-1)):
            if item is None or item[0][0]==0:break
            key,loop,reflex,bad=item
            new=close_concavity(index,key[3],loop,bad)
            if len(new)==len(key[3]):break
            item=push(new);closure_steps+=1
        while front:
            key,loop,reflex,bad=heapq.heappop(front);patch=key[3];popped+=1
            if key[0]==0:
                terminal_checks+=1
                p=dict(source_sha256=index.s.source_sha256,origin=index.v[i].tolist(),basis=b.tolist(),scale=scale,patch_faces=list(patch),vertices=[i],protected_faces=sorted(protected))
                try:
                    cert=_certificate(index,p)
                    history.append(dict(frame=name,states=len(seen),expanded=popped,closure_steps=closure_steps,certificates=terminal_checks,failures=dict(fail)))
                    return base|dict(status='eligible',reason=None,frames=history,patch=p,certificate=cert,patch_faces_count=len(patch),max_vertex_radius=float(np.linalg.norm(q[np.unique(index.f[list(patch)])],axis=1).max()),added_faces=len(patch)-len(halo))
                except ValueError as e:
                    reason=str(e);fail[reason]+=1
                    # Normal compatibility / seam is independent of growth
                    # and frame; no region can change the original halo.
                    if reason in ('authored/non-area-weighted normal','coincident or near-coincident seam','protected face in normal support'):
                        history.append(dict(frame=name,states=len(seen),expanded=popped,closure_steps=closure_steps,certificates=terminal_checks,failures=dict(fail)))
                        return refused(reason)
                continue
            for new in branches(index,patch,np.array(loop),reflex):
                if len(new)>len(patch):push(new)
        history.append(dict(frame=name,states=len(seen),expanded=popped,closure_steps=closure_steps,certificates=terminal_checks,failures=dict(fail),best_depth=None if best is None else best[0][0],best_faces=None if best is None else len(best[1])))
        all_failures.update(fail)
    # Don't confuse bounded search exhaustion with proof of impossibility.
    return refused('bounded search found no certified region')

def verify(index,result):
    need(result.get('schema')=='ns14-region-v1' and result.get('source_sha256')==index.s.source_sha256,'region receipt binding')
    expected=construct(index,result['seed_face'],result['protected_faces'],max_faces=result['max_faces'],max_states=result['max_states_per_frame'],max_radius=result['max_radius_multiplier'])
    need(result==expected,'region receipt replay mismatch')
    return True
