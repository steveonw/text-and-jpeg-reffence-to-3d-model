"""NS.15 protected one-vertex smoothing hypotheses on a certified NS.14 region.
Source-only local fits; never interpret a residual as a defect or approval.
Unchanged NS.13 model/range/rollback gate plus a conservative clearance band.
"""
import numpy as np
from collections import defaultdict
from scipy.spatial import ConvexHull,QhullError
from negative_space_ns12 import EPS,need,digest
from negative_space_ns13 import model,request,preview,rollback
from negative_space_ns14 import basis,verify

RESIDUAL_RATIO=.018
NOISE_FLOOR=.015
MAX_MOVE_RATIO=.32
GAP_RATIO=.10
CREASE_DEG=22.
MAX_DIRECTION_DEG=22.
REFIT_DEG=3.
MAX_CONDITION=160.

def unit(a):
    a=np.asarray(a,float);l=np.linalg.norm(a);need(np.isfinite(l) and l>0,'undefined fit normal');return a/l

def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))

def fit(points):
    """Quadratic z(x,y), centered and radius-normalized. No hidden truth."""
    need(len(points)>=8,'insufficient fit samples')
    xy=points[:,:2];r=float(np.linalg.norm(xy,axis=1).max());need(r>EPS,'vanishing fit radius')
    try:h=ConvexHull(xy/r)
    except QhullError:raise ValueError('degenerate fit support') from None
    need((h.equations[:,2]<-1e-3).all(),'seed outside strict fit support')
    x,y=(xy/r).T;A=np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]
    c,_,rank,sv=np.linalg.lstsq(A,points[:,2],rcond=None)
    need(rank==6 and sv[-1]>0 and sv[0]/sv[-1]<=MAX_CONDITION,'ill-conditioned quadratic support')
    return dict(height=float(c[0]),slope=(c[1:3]/r).tolist(),max_residual=float(abs(A@c-points[:,2]).max()),condition=float(sv[0]/sv[-1]),samples=len(points))

def scales(q,used,i,edge):
    ix=used[used!=i];rho=np.linalg.norm(q[ix,:2],axis=1);ix=ix[np.lexsort((ix,rho))]
    need(len(ix)>=12,'insufficient two-scale support')
    # Nested, deterministic support; these are not independent range evidence.
    k=max(8,int(np.ceil(.6*len(ix))));need(k<len(ix),'insufficient two-scale support')
    inner=fit(q[ix[:k]]);outer=fit(q[ix]);tol=RESIDUAL_RATIO*edge
    return dict(inner=inner,outer=outer,inner_ids=ix[:k].tolist(),outer_ids=ix.tolist(),tol=tol,
                residual_ok=max(inner['max_residual'],outer['max_residual'],abs(inner['height']-outer['height']))<=tol,
                slope_difference=angle([-inner['slope'][0],-inner['slope'][1],1],[-outer['slope'][0],-outer['slope'][1],1]))

def crease(index,patch,i):
    """Check shared edges of unchanged neighbor faces. Ignore affected faces,
    since the suspected one-vertex defect itself can create steep normals."""
    faces=index.f[patch];keep=~np.isin(faces,[i]).any(1);faces=faces[keep]
    t=index.v[faces];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
    edges=defaultdict(list)
    for k,(a,b,c) in enumerate(faces.tolist()):
        for x,y in ((a,b),(b,c),(c,a)):edges[tuple(sorted((x,y)))].append(k)
    angles=[angle(n[a],n[b]) for a,b in [v for v in edges.values() if len(v)==2]]
    need(bool(angles),'insufficient unchanged-face crease support')
    return max(angles)

def naive(index,i):
    """Uncertified one-ring normal Laplacian comparison, never edit output."""
    affected=index.one_ring(i);ids=np.unique(index.f[affected]);ids=ids[ids!=i]
    v=index.v;normal=index.local_normals(v,np.array([i]),affected)[0]
    edge=float(np.median(np.linalg.norm(v[ids]-v[i],axis=1)))
    d=float((v[ids].mean(0)-v[i])@normal)
    return dict(delta_world=d,edge_world=edge,point_world=(v[i]+d*normal).tolist(),suggested=abs(d)>NOISE_FLOOR*edge,authorized=False)

def separated_by_margin(sweep,tri,margin):
    """Verify a sufficient separating unit axis, not an exact distance.
    The swept one-vertex triangle is within convex hull(old,new). Every
    projection measures separation of the entire hull from the other tri.
    """
    from itertools import combinations
    h=np.unique(sweep,axis=0)
    he=np.array([h[j]-h[i] for i,j in combinations(range(len(h)),2)])
    te=np.roll(tri,-1,axis=0)-tri
    hn=[np.cross(h[j]-h[i],h[k]-h[i]) for i,j,k in combinations(range(len(h)),3)]
    axes=np.r_[np.eye(3),np.array(hn).reshape(-1,3),np.cross(te[0],te[1])[None,:],np.cross(he[:,None,:],te[None,:,:]).reshape(-1,3)]
    lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-12]/lengths[lengths>1e-12,None]
    a=h@axes.T;b=tri@axes.T
    gap=np.maximum(b.min(0)-a.max(0),a.min(0)-b.max(0))
    return bool((gap>margin+EPS).any())

def clearance_band(index,q,qq,patch,affected,margin):
    """Full-scene conservative AABB broad phase, then separating unit axes
    against the complete swept convex hull of each changed triangle.
    Extra margin is a conservative gap guard, not measured thickness.
    """
    tri=index.f[affected];old=q[tri];new=qq[tri]
    lo=np.minimum(old.min(1),new.min(1))-margin-EPS;hi=np.maximum(old.max(1),new.max(1))+margin+EPS
    low=lo.min(0);high=hi.max(0);hits=[]
    for start in range(0,len(index.f),32768):
        t=q[index.f[start:start+32768]];a=t.min(1);b=t.max(1)
        cand=np.flatnonzero(((b>=low)&(a<=high)).all(1));cand=cand[~np.isin(cand+start,patch)]
        for j in cand:
            near=np.flatnonzero(((b[j]>=lo)&(a[j]<=hi)).all(1))
            if any(not separated_by_margin(np.r_[old[k],new[k]],t[j],margin) for k in near):hits.append(int(start+j))
    return hits

def analyze(index,region,expected_region):
    """Stationary source-only analysis. Numeric displacement is a hypothesis,
    not an edit. External canonical region hash pins caller's receipt."""
    need(digest(region)==expected_region,'pinned region digest mismatch');verify(index,region)
    i=region['seed_vertex'];base=dict(schema='ns15-analysis-v1',source_sha256=index.s.source_sha256,region_sha256=expected_region,seed_face=region['seed_face'],seed_vertex=i,authorized=False,physical_ranges=0,ordinary=naive(index,i),diagnostics={})
    diag=base['diagnostics']
    def stop(status,reason):return base|dict(status=status,reason=reason,proposal=None)
    if region['status']!='eligible':return stop('guard','NS.14 region refused: '+region['reason'])
    p=dict(region['patch']);q,patch,used,loop,interior,poly,dv,ln,o,b,scale=index.region(p)
    chosen,affected,nids,halo=index.normal_scope(p,patch,interior)
    neighbors=nids[nids!=i];edge=float(np.median(np.linalg.norm(q[neighbors]-q[i],axis=1)))
    diag['edge_scale']=edge
    try:
        c=crease(index,patch,i);diag['max_unchanged_crease_deg']=c
        need(c<=CREASE_DEG,'sharp neighboring edge')
        pre=scales(q,used,i,edge);diag['initial_fit']=pre
        need(pre['residual_ok'] and pre['slope_difference']<=REFIT_DEG,'rough or disagreeing two-scale support')
        a=pre['outer']['slope'];direction=b@unit([-a[0],-a[1],1]);turn=angle(direction,b[:,2]);diag['direction_turn_deg']=turn
        need(turn<=MAX_DIRECTION_DEG,'fit direction diverges from certified frame')
        # Refine direction from source support, not target or requested ranges.
        # Re-certify original patch in the new frame; no alternate gate.
        p['basis']=basis(direction).tolist();q,patch,used,loop,interior,*_=index.region(p);index.normal_scope(p,patch,interior)
        post=scales(q,used,i,edge);diag['refined_fit']=post
        need(post['residual_ok'] and post['slope_difference']<=REFIT_DEG,'refined support disagreement')
        a=post['outer']['slope'];need(angle([-a[0],-a[1],1],[0,0,1])<=REFIT_DEG,'unstable refined direction')
        d=float(post['outer']['height']);diag['inferred_delta_local']=d
        if abs(d)<=max(4*EPS,NOISE_FLOOR*edge):return stop('no_change','below smoothing significance floor')
        limit=min(.2,MAX_MOVE_RATIO*edge);need(abs(d)<=limit,'smoothing movement budget')
        p.update(delta=[d],max_displacement=limit,brush_center=[0.,0.],brush_radius=min(2.,max(.1,edge*1.5)))
        m=model(index,p);v,q,qq,chosen,affected,*_=m
        hits=clearance_band(index,q,qq,patch,affected,max(EPS,GAP_RATIO*edge));diag['clearance_band_local']=max(EPS,GAP_RATIO*edge);diag['clearance_band_hit_faces']=hits
        need(not hits,'nearby surface inside preservation band')
        diag['proposal_point_world']=v[i].tolist()
        return base|dict(status='hypothesis',reason=None,proposal=p)
    except ValueError as e:return stop('guard',str(e))

def verify_analysis(index,region,analysis,expected_region,expected_analysis):
    need(digest(analysis)==expected_analysis,'pinned analysis digest mismatch')
    need(analyze(index,region,expected_region)==analysis,'analysis replay mismatch')
    return True

def prepare(index,region,analysis,expected_region,expected_analysis,directions,families):
    """Bind calibrated caller directions; cannot manufacture physical ranges."""
    verify_analysis(index,region,analysis,expected_region,expected_analysis)
    need(analysis['status']=='hypothesis','no smoothing hypothesis')
    p=dict(analysis['proposal']);p.update(directions=directions,families=families)
    r=request(index,p)
    return dict(schema='ns15-request-v1',source_sha256=index.s.source_sha256,region_sha256=expected_region,analysis_sha256=expected_analysis,proposal=p,request=r,authorized=False)

def transfer(index,region,analysis,packet,response,expected_region,expected_analysis,expected_packet,expected_response):
    need(digest(packet)==expected_packet and digest(response)==expected_response,'pinned transfer digest mismatch')
    p=packet['proposal'];expected=prepare(index,region,analysis,expected_region,expected_analysis,p['directions'],p['families'])
    need(expected==packet,'packet replay mismatch')
    q=packet['request'];return preview(index,p,q,response,digest(q),expected_response)

def restore(index,region,analysis,packet,response,expected_region,expected_analysis,expected_packet,expected_response,receipt,raw):
    r,b=transfer(index,region,analysis,packet,response,expected_region,expected_analysis,expected_packet,expected_response)
    need(r==receipt and b==raw,'changed smoothing preview or receipt')
    p=packet['proposal'];q=packet['request'];return rollback(index,p,q,response,digest(q),expected_response,receipt,raw)
