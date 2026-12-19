"""Bounded, render-guided mesh deformation; image evidence is not metric depth.

The caller supplies frozen registered fit masks, fixed ROI and CPU depth
renderer. Only source-rendered visibility and binary silhouettes guide steps.
A separate held-out comparison and human visual review are required.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from hybrid_stage import box_membership, scope_boxes

@dataclass
class FitView:
    name: str
    target: np.ndarray
    roi: np.ndarray
    project: object
    axes: np.ndarray
    scale: float
    def __post_init__(self):
        self.target=np.asarray(self.target).copy()
        self.roi=np.asarray(self.roi).copy()
        if self.target.ndim!=2 or self.target.shape!=self.roi.shape or self.target.dtype!=bool or self.roi.dtype!=bool or not (self.target&self.roi).any():
            raise ValueError('invalid fit masks or empty target ROI')
        self.axes=np.asarray(self.axes,float)
        if self.axes.shape!=(3,3) or not np.allclose(self.axes@self.axes.T,np.eye(3),atol=1e-5) or not np.isfinite(self.scale) or self.scale<=0:
            raise ValueError('invalid camera')
        self.gap=nd.binary_fill_holes(self.target)&~self.target&self.roi
        for i in range(len(self.roi)):
            e=np.flatnonzero(np.diff(np.r_[False,self.roi[i],False]))
            for start,stop in zip(e[::2],e[1::2]):
                a=np.flatnonzero(self.target[i,start:stop])
                if len(a)>=2:self.gap[i,start+a[0]:start+a[-1]+1]|=~self.target[i,start+a[0]:start+a[-1]+1]
        # Nearest pixel of the opposite class gives a direction towards
        # the target boundary, for foreground and for background alike.
        self.in_dist,self.in_idx=nd.distance_transform_edt(self.target,return_indices=True)
        self.out_dist,self.out_idx=nd.distance_transform_edt(~self.target,return_indices=True)
    def score(self,mask):
        mask=np.asarray(mask)
        if mask.shape!=self.target.shape or mask.dtype!=bool:raise ValueError('bad render mask')
        both=self.target&mask;either=self.target|mask
        return dict(iou=float(both.sum()/max(1,either.sum())),
                    roi_iou=float((both&self.roi).sum()/max(1,(either&self.roi).sum())),
                    covered_gap_pixels=int((mask&self.gap).sum()),
                    roi_missing=int((self.target&~mask&self.roi).sum()),
                    roi_excess=int((~self.target&mask&self.roi).sum()))

def eligible_vertices(source,faces,bounds):
    inside=box_membership(source,bounds)
    eligible=inside.copy()
    eligible[faces[~inside[faces].all(1)].ravel()]=False
    return eligible

def brush(source,current,eligible,bounds,center,direction,radius,step,max_displacement):
    """Wendland compact brush with fixed source scope and hard cumulative cap."""
    source=np.asarray(source);current=np.asarray(current);eligible=np.asarray(eligible)
    c=np.asarray(center,float);d=np.asarray(direction,float)
    if source.shape!=current.shape or source.ndim!=2 or source.shape[1]!=3 or eligible.shape!=(len(source),) or eligible.dtype!=bool or c.shape!=(3,) or d.shape!=(3,) or not all(np.isfinite(x).all() for x in (source,current,c,d)) or not np.isfinite([radius,step,max_displacement]).all() or min(radius,step,max_displacement)<=0 or not np.linalg.norm(d)>0:
        raise ValueError('bad brush parameters')
    r=np.linalg.norm(current-c,axis=1)/radius
    t=np.maximum(0,1-r)
    weight=t**4*(1+4*r)
    # Smooth fade to zero near the declared scope boundary.
    b=scope_boxes(bounds)
    fade=np.zeros(len(source))
    for lo,hi in b:
        dist=np.min(np.minimum(source-lo,hi-source),axis=1)
        s=np.clip(dist/(radius*.5),0,1)
        fade=np.maximum(fade,s*s*(3-2*s))
    q=current.copy()
    active=eligible&(weight>0)&(fade>0)
    q[active]=(current[active]+(weight[active]*fade[active]*step)[:,None]*(d/np.linalg.norm(d))).astype(source.dtype)
    if not np.array_equal(q[~eligible],source[~eligible]) or np.any(np.linalg.norm(q-source,axis=1)>max_displacement+1e-8) or not box_membership(q,bounds)[active].all():
        return None
    return q

def face_guard(source,current,faces,area_ratio=.2,normal_cos=.2):
    """Reject collapsed or severely rotated changed faces; not collision proof."""
    changed=np.any(source!=current,axis=1)
    f=faces[changed[faces].any(1)]
    if not len(f):return False
    def cross(p):
        a,b,c=p[f.T].astype(float)
        return np.cross(b-a,c-a)
    a,b=cross(source),cross(current);na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
    return bool(np.all(nb>=np.maximum(na*area_ratio,1e-14)) and np.all((a*b).sum(1)>=normal_cos*na*nb))

def score_mesh(points,faces,views,render):
    rows={};depths={};dt=0.;sc=0.
    for v in views:
        t=time.perf_counter();z=render(v.project(points),faces,v.target.shape);dt+=time.perf_counter()-t
        t=time.perf_counter();rows[v.name]=v.score(np.isfinite(z));sc+=time.perf_counter()-t
        depths[v.name]=z
    return rows,depths,dict(render_seconds=dt,score_seconds=sc)

def mean_roi(rows):return float(np.mean([x['roi_iou'] for x in rows.values()]))

def score_gate(base,previous,trial,*,min_gain,roi_tolerance,whole_tolerance):
    if not base or set(base)!=set(previous) or set(base)!=set(trial):raise ValueError('mismatched views')
    return mean_roi(trial)>=mean_roi(previous)+min_gain and all(
        trial[k]['covered_gap_pixels']<=min(previous[k]['covered_gap_pixels'],base[k]['covered_gap_pixels'])
        and trial[k]['roi_iou']>=base[k]['roi_iou']-roi_tolerance
        and trial[k]['iou']>=base[k]['iou']-whole_tolerance for k in base)

def residual_handles(points,eligible,views,depths,limit=4,separation=.030,policy="global"):
    """Propose visible contour handles from missing/excess image residuals.

    For each view, use visible source vertices near current mask boundary;
    lift the nearest target-boundary direction into the camera plane. This
    uses renderer depth solely for visibility, never as reference depth.
    Suppress nearby handles so trials cover multiple errors.
    """
    if policy not in ("global","balanced"):raise ValueError("unknown handle policy")
    pool=[];groups=[]
    ids=np.flatnonzero(eligible)
    for v in views:
        z=depths[v.name];mask=np.isfinite(z)
        contour=mask&~nd.binary_erosion(mask,iterations=2)
        near=nd.binary_dilation(contour,iterations=2)
        q=v.project(points[ids]);xy=np.floor(q[:,:2]).astype(int)
        ok=(xy[:,0]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]>=0)&(xy[:,1]<mask.shape[0])
        loc=np.flatnonzero(ok);x,y=xy[loc].T
        # Pixel center and triangle interpolation differ at contour;
        # nearest front sample in 3x3 neighborhood only.
        maxz=nd.maximum_filter(z,size=3)[y,x]
        vis=np.isfinite(maxz)&(np.abs(q[loc,2]-maxz)<=.008)&near[y,x]&v.roi[y,x]
        loc=loc[vis];x,y=xy[loc].T
        inside=v.target[y,x]
        dist=np.where(inside,v.in_dist[y,x],v.out_dist[y,x])
        target=np.where(inside[None,:],v.in_idx[:,y,x],v.out_idx[:,y,x])
        vec=(target[::-1].T-np.column_stack([x,y]))/v.scale
        dirs=vec@v.axes[:2]
        # Cap huge distances (inconsistent generated poses).
        strength=np.minimum(dist,30)/v.scale
        orders=[np.argsort(-strength,kind='stable')] if policy=="global" else [
            np.flatnonzero(inside==kind)[np.argsort(-strength[inside==kind],kind='stable')] for kind in (False,True)]
        for order in orders:
            chosen=[];group=[]
            for j in order:
                if dist[j]<2:break
                pid=int(ids[loc[j]]);c=points[pid]
                if any(np.linalg.norm(c-points[k])<separation for k in chosen):continue
                chosen.append(pid);group.append(dict(vertex=pid,center=c.tolist(),direction=dirs[j].tolist(),view=v.name,residual_pixels=float(dist[j]),priority=float(strength[j]),residual_kind="missing" if inside[j] else "excess"))
                if len(chosen)>=limit:break
            groups.append(group);pool.extend(group)
    if policy=="global":pool.sort(key=lambda h:-h['priority'])
    else:pool=[g[i] for i in range(max(map(len,groups),default=0)) for g in groups if i<len(g)]
    out=[]
    for h in pool:
        if all(np.linalg.norm(np.array(h['center'])-k['center'])>=separation or (policy=='balanced' and np.dot(h['direction'],k['direction'])<.8*np.linalg.norm(h['direction'])*np.linalg.norm(k['direction'])) for k in out):out.append(h)
        if len(out)>=limit:break
    return out

def search(source,faces,bounds,views,render,safe,*,iterations=12,radii=(.025,.045,.065),steps=(.006,.003,.0015),max_displacement=.018,min_gain=.0001,roi_tolerance=.002,whole_tolerance=.001,handle_limit=4,handle_policy="global",on_iteration=None):
    """Deterministic best-improvement search; safe is caller's collision guard.

    Each candidate is the actual deformed triangle mesh, not an overlapping
    or proxy patch. Render all fit views; never pass a held-out view here.
    """
    source=np.asarray(source);faces=np.asarray(faces)
    if not views or len(set(v.name for v in views))!=len(views) or not 1<=iterations<=1000 or not 1<=handle_limit<=100 or not len(radii) or not len(steps) or not np.isfinite([*radii,*steps,max_displacement,min_gain,roi_tolerance,whole_tolerance]).all() or min([*radii,*steps,max_displacement,min_gain])<=0 or min(roi_tolerance,whole_tolerance)<0:
        raise ValueError('invalid search policy')
    eligible=eligible_vertices(source,faces,bounds);q=source.copy()
    start=time.perf_counter();base,depths,timing=score_mesh(q,faces,views,render);current=base;trace=[];step_index=0;accepted=0
    for iteration in range(iterations):
        t0=time.perf_counter();handles=residual_handles(q,eligible,views,depths,handle_limit,policy=handle_policy);trials=[];passing=[]
        if not handles:break
        for h in handles:
            for radius in radii:
                row=dict(handle=h,radius=float(radius),step=float(steps[step_index]),status='geometry rejected')
                candidate=brush(source,q,eligible,bounds,h['center'],h['direction'],radius,steps[step_index],max_displacement)
                if candidate is not None and face_guard(source,candidate,faces):
                    scored,z,t=score_mesh(candidate,faces,views,render);row.update(scores=scored,timing=t,status='image rejected')
                    if score_gate(base,current,scored,min_gain=min_gain,roi_tolerance=roi_tolerance,whole_tolerance=whole_tolerance):
                        row['status']='image passed';passing.append((mean_roi(scored),len(trials),candidate,scored))
                trials.append(row)
        selected=None
        for _,idx,candidate,scored in sorted(passing,key=lambda a:(-a[0],a[1])):
            t=time.perf_counter();ok=bool(safe(candidate));trials[idx]['collision_seconds']=time.perf_counter()-t
            if not ok:trials[idx]['status']='contact rejected';continue
            selected=idx;trials[idx]['status']='accepted';q=candidate;current,depths,recheck=score_mesh(q,faces,views,render);trials[idx]['accepted_recheck_timing']=recheck;accepted+=1;break
        entry=dict(iteration=iteration,step_index=step_index,trials=trials,selected=selected,mean_roi=mean_roi(current),elapsed_seconds=time.perf_counter()-t0)
        trace.append(entry)
        if on_iteration:on_iteration(entry,q)
        if selected is None:
            step_index+=1
            if step_index==len(steps):break
    return q,dict(baseline=base,final=current,baseline_timing=timing,trace=trace,accepted=accepted,elapsed_seconds=time.perf_counter()-start,physical_repair_authorized=False)
