"""H6 bounded nominal orthographic registration on protected image anchors.

Fits the *current model* to an existing image, not a measured camera.
No local repair pixels participate in camera fitting, and the result must
never be treated as independent range/depth evidence. The caller declares
the complete possible local-edit scope and separates fit and review images.
"""
from dataclasses import dataclass
import itertools
import time
import numpy as np
from hybrid_stage import scope_boxes, roi_from_projected_box

DEFAULT_LIMITS=(18.,6.,3.,.035,.035,.055)
ZERO=np.zeros(6,dtype=float)

@dataclass(frozen=True)
class Camera:
    yaw: float
    origin: tuple
    center: tuple
    scale: float
    shape: tuple
    def __post_init__(self):
        if (len(self.origin)!=3 or len(self.center)!=2 or len(self.shape)!=2
                or any(not isinstance(v,(int,np.integer)) or v<32 for v in self.shape)
                or not np.isfinite([self.yaw,*self.origin,*self.center,self.scale]).all()
                or self.scale<=0):
            raise ValueError("invalid nominal level orthographic camera")
    def axes(self,delta=ZERO):
        a=np.asarray(delta,float)
        if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError("invalid camera parameters")
        t,p,r=np.radians([self.yaw+a[0],a[1],a[2]])
        c,s=np.cos(t),np.sin(t); b,h=np.cos(p),np.sin(p)
        R=np.array([[c,0,s],[-s*h,-b,c*h],[-s*b,h,c*b]],float)
        roll=np.array([[np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]])
        return roll@R
    def project(self,points,delta=ZERO):
        a=np.asarray(delta,float);q=(np.asarray(points)-self.origin)@self.axes(a).T
        q[:,:2]=q[:,:2]*(self.scale*np.exp(a[5]))+np.asarray(self.center)+self.scale*a[3:5]
        return q.astype('f4')
    def scaled(self,shape):
        h,w=shape
        if not np.isclose(h/self.shape[0],w/self.shape[1]):raise ValueError("preserve image aspect ratio")
        s=h/self.shape[0]
        return Camera(self.yaw,self.origin,tuple(np.array(self.center)*s),self.scale*s,tuple(shape))
    def record(self,delta=ZERO):
        a=np.asarray(delta,float);ax=self.axes(a)
        return dict(azimuth_deg=float(self.yaw+a[0]),elevation_deg=float(a[1]),roll_deg=float(a[2]),
                    origin=list(self.origin),centre_px=(np.asarray(self.center)+self.scale*a[3:5]).tolist(),
                    pixels_per_unit=float(self.scale*np.exp(a[5])),right=ax[0].tolist(),down=ax[1].tolist(),
                    toward_camera=ax[2].tolist(),shape=list(self.shape),delta=a.tolist())

def corners(bounds):
    return [np.array(list(itertools.product(*zip(*b))),float) for b in scope_boxes(bounds)]

def fixed_regions(camera,bounds,limits=DEFAULT_LIMITS,padding=3):
    """Conservative row exclusion contains projection of every scope point
    for all allowed level-camera corrections; no camera-dependent ROI drift.
    Upper head and lower feet fit; middle body strip is a separate check.
    This layout is for upright objects; reject inadequate support.
    """
    L=np.asarray(limits,float)
    if L.shape!=(6,) or not np.isfinite(L).all() or np.any(L<=0) or L[0]>45 or L[1]>30 or L[2]>20 or max(L[3:5])>.2 or L[5]>.3 or padding<0:
        raise ValueError("invalid bounded camera search")
    c=np.concatenate(corners(bounds))-camera.origin
    # down after pitch and roll: -cos(pitch)*cos(roll)*dy + horizontal
    # terms with norm <= sin(maxpitch)+sin(maxroll). Yaw doesn't increase this bound.
    radius=np.linalg.norm(c[:,[0,2]],axis=1)
    w=radius*(np.sin(np.radians(L[1]))+np.sin(np.radians(L[2])))
    y=-c[:,1];k=np.cos(np.radians(L[1]))*np.cos(np.radians(L[2]))
    lo=float(np.min(np.minimum(y,k*y)-w));hi=float(np.max(np.maximum(y,k*y)+w))
    vals=np.array([lo,hi])[:,None]*np.exp([-L[5],L[5]])
    bottom=camera.center[1]+camera.scale*(vals.max()+L[4])+padding
    top=camera.center[1]+camera.scale*(vals.min()-L[4])-padding
    yy=np.arange(camera.shape[0])[:,None]+.5
    head_end=min(top,camera.center[1]-.13*camera.scale)
    head=np.broadcast_to(yy<head_end,camera.shape).copy()
    check=np.broadcast_to((yy>=head_end)&(yy<top),camera.shape).copy()
    feet=np.broadcast_to(yy>bottom,camera.shape).copy()
    blocked=np.broadcast_to((yy>=top)&(yy<=bottom),camera.shape).copy()
    return dict(head=head,feet=feet,check=check,excluded=blocked),[top,bottom]

def masked_iou(a,b,region):
    both=np.count_nonzero(a&b&region);either=np.count_nonzero((a|b)&region)
    return float(both/either) if either else None

def local_roi(cam,bounds,delta):
    return np.logical_or.reduce([roi_from_projected_box(cam.shape,cam.project(b,delta)[:,:2]) for b in corners(bounds)])

def check_gate(base,proposed,*,min_anchor=.94,min_check=.90,tolerance=.005,min_gain=.004):
    """Reject a camera that improves one anchor by sacrificing another.
    Candidate check strip is independent of optimization, not independent art.
    """
    keys=("head","feet","check")
    if any(base.get(k) is None or proposed.get(k) is None or not np.isfinite([base[k],proposed[k]]).all() for k in keys):
        return dict(qualified=False,reason="insufficient anchor/check support")
    anchors=min(proposed["head"],proposed["feet"])
    gain=(proposed["head"]+proposed["feet"]-base["head"]-base["feet"])/2
    nonreg=all(proposed[k]>=base[k]-tolerance for k in keys)
    return dict(qualified=bool(nonreg and anchors>=min_anchor and proposed["check"]>=min_check and gain>=min_gain),
                anchor_gain=float(gain),nonregression=bool(nonreg),anchor_min=float(anchors),
                check_score=proposed["check"],reason="camera proposal is relative to mesh, not calibrated")
def fit_camera(points,faces,camera,target,bounds,render,*,limits=DEFAULT_LIMITS,
               min_anchor=.94,min_check=.90,tolerance=.005,min_gain=.004,
               ambiguity_score=.0015,ambiguity_px=3.0,refine=True):
    """Bounded deterministic multistart coordinate search on fixed protected
    silhouette stripes only. Does not modify masks, model or camera inputs.
    Near-tied *tested* solutions with different local projection cause hold.
    """
    target=np.asarray(target)
    if target.shape!=camera.shape or target.dtype!=bool or not target.any():raise ValueError("invalid target mask")
    regions,interval=fixed_regions(camera,bounds,limits)
    L=np.asarray(limits,float)
    support={k:int((target&regions[k]).sum()) for k in ("head","feet","check")}
    sufficient=all(n>=max(40,.00025*target.size) for n in support.values())
    start=time.perf_counter();cache={};pts=np.asarray(points);fs=np.asarray(faces)
    if pts.ndim!=2 or pts.shape[1]!=3 or not np.isfinite(pts).all() or fs.ndim!=2 or fs.shape[1]!=3 or fs.size==0 or fs.min()<0 or fs.max()>=len(pts):raise ValueError("invalid mesh")
    if not np.isfinite([min_anchor,min_check,tolerance,min_gain,ambiguity_score,ambiguity_px]).all() or min(min_anchor,min_check)<0 or max(min_anchor,min_check)>1 or min(tolerance,min_gain,ambiguity_score,ambiguity_px)<0:raise ValueError("invalid thresholds")
    # Only head and feet masks enter objective. The separate check is
    # computed after optimization for the nominal and selected camera only.
    fit_indices=[regions[k] for k in ("head","feet")]
    tvals=[target[m] for m in fit_indices]
    def render_mask(d):return np.isfinite(render(camera.project(pts,d),fs,camera.shape))
    def evaluate(d):
        d=np.clip(np.asarray(d,float),-L,L);key=tuple(np.round(d,8))
        if key not in cache:
            m=render_mask(d);scores=[]
            for i,idx in enumerate(fit_indices):
                a=tvals[i];b=m[idx];n=np.count_nonzero(a|b)
                scores.append(float(np.count_nonzero(a&b)/n) if n else 0.)
            cache[key]=(float(np.mean(scores)),scores)
        return cache[key][0],np.array(key)
    base_mask=render_mask(ZERO)
    def record(d,mask,roi=None):
        scores={k:masked_iou(target,mask,regions[k]) for k in ("head","feet","check")}
        scores["whole"]=masked_iou(target,mask,np.ones_like(target))
        scores["local"]=masked_iou(target,mask,local_roi(camera,bounds,d) if roi is None else roi)
        return scores
    base=record(ZERO,base_mask)
    if not sufficient:
        return dict(status="hold_insufficient_anchors",delta=ZERO.tolist(),proposed=ZERO.tolist(),nominal=base,selected=base,
                    anchor_support=support,excluded_rows=interval,evaluations=0,elapsed_seconds=time.perf_counter()-start,
                    physical_repair_authorized=False)
    # Nominal and three yaw starts, half-resolution translation/scale steps
    # tied to the model height; refine all six parameters, not a warping field.
    step_levels=np.asarray([[6,3,1.5,.014,.014,.024],[3,1.5,.75,.007,.007,.012],
                            [1.5,.75,.375,.0035,.0035,.006],[.75,.375,.1875,.00175,.00175,.003],
                            [.375,.1875,.09375,.000875,.000875,.0015]],float)
    finalists=[]
    for yaw0 in (0.,-L[0]*2/3,L[0]*2/3):
        d=ZERO.copy();d[0]=yaw0
        val,d=evaluate(d)
        for steps in step_levels:
            for _ in range(2):
                changed=False
                for j in (0,1,2,3,4,5):
                    options=[]
                    for sign in (-1,1):
                        x=d.copy();x[j]+=sign*steps[j];options.append(evaluate(x))
                    nv,nd=max(options,key=lambda a:a[0])
                    if nv>val+1e-10:val,d=nv,nd;changed=True
                if not changed:break
        finalists.append((val,d))
    val,d=max(finalists,key=lambda a:a[0])
    # Joint refinement resolves the strongly coupled pitch/translation and
    # yaw/scale nuisance parameters. Objective stays on the same two anchors.
    if refine and val<.999999:
        from scipy.optimize import minimize
        units=np.array([1.5,.75,.375,.0035,.0035,.006])
        starts=[d.copy(),d.copy()]
        starts[1][1]=np.clip(starts[1][1]+1.5,-L[1],L[1])
        for initial in starts:
            x=initial/units
            simplex=np.vstack([x,x+np.eye(6)])
            for j in range(6):
                if simplex[j+1,j]>L[j]/units[j]:simplex[j+1,j]=x[j]-1
            res=minimize(lambda u:-evaluate(u*units)[0],x,method='Nelder-Mead',
                         bounds=list(zip(-L/units,L/units)),
                         options=dict(initial_simplex=simplex,maxiter=320,xatol=.025,fatol=1e-7))
            v,nd=evaluate(res.x*units);finalists.append((v,nd))
            if v>val:val,d=v,nd
    # Test nearby parameters independently for projection ambiguity.
    for j in range(6):
        for s in (-1,1):
            x=d.copy();x[j]+=s*step_levels[-2,j];evaluate(x)
    # A near-optimal sampled alternative can preserve anchors and move
    # the local repair target; don't pick an arbitrary one.
    cs=np.concatenate(corners(bounds))
    best_projection=camera.project(cs,d)[:,:2]
    ambiguous=[]
    for k,(score,_) in cache.items():
        if score>=val-ambiguity_score:
            drift=float(np.linalg.norm(camera.project(cs,k)[:,:2]-best_projection,axis=1).max())
            if drift>ambiguity_px:ambiguous.append((float(score),drift,list(k)))
    ambiguous.sort(key=lambda x:-x[0])
    comparison_roi=local_roi(camera,bounds,ZERO)|local_roi(camera,bounds,d)
    base=record(ZERO,base_mask,comparison_roi)
    proposed=record(d,render_mask(d),comparison_roi)
    gate=check_gate(base,proposed,min_anchor=min_anchor,min_check=min_check,tolerance=tolerance,min_gain=min_gain)
    boundary=bool(np.any(np.abs(d)>=L-np.maximum(1e-5,L*.01)))
    if gate["qualified"] and not ambiguous and not boundary:
        chosen=d;status="alignment_selected"
    elif all(base[k] is not None for k in ("head","feet","check")) and min(base["head"],base["feet"])>=min_anchor and base["check"]>=min_check and (val-(base["head"]+base["feet"])/2)<min_gain and not ambiguous:
        chosen=ZERO;status="nominal_supported"
    else:
        chosen=ZERO;status="hold_ambiguous" if ambiguous else "hold_bounds" if boundary else "hold_anchor_disagreement"
    selected=proposed if status=="alignment_selected" else base
    return dict(status=status,delta=chosen.tolist(),proposed=d.tolist(),nominal=base,proposal_scores=proposed,selected=selected,
                camera=camera.record(chosen),proposed_camera=camera.record(d),gate=gate,ambiguous_alternatives=ambiguous[:8],
                ambiguous_count=len(ambiguous),at_bound=boundary,anchor_support=support,excluded_rows=interval,
                evaluations=len(cache),finalists=[dict(score=s,delta=v.tolist()) for s,v in finalists],
                elapsed_seconds=time.perf_counter()-start,physical_repair_authorized=False)

def route(results,*,local_iou=.985,min_direction_separation_deg=25):
    """Only supported cameras may suggest local repair, never certified.
    Opposites count as one line-of-sight family. Requires local discrepancy
    in at least two independently oriented supported views.
    """
    good=[(k,v) for k,v in results.items() if v["status"] in ("alignment_selected","nominal_supported")]
    residual=[(k,v) for k,v in good if v["selected"].get("local") is not None and v["selected"]["local"]<local_iou]
    def separated(a,b):
        delta=abs((a["camera"]["azimuth_deg"]-b["camera"]["azimuth_deg"])%180)
        return min(delta,180-delta)>=min_direction_separation_deg
    supported=any(separated(a,b) for i,(_,a) in enumerate(residual) for _,b in residual[i+1:])
    return dict(eligible=bool(supported),supported_views=[k for k,_ in good],residual_views=[k for k,_ in residual],
                disposition="bounded_image_guided_candidate" if supported else "retain_no_supported_multidirectional_local_edit",
                physical_repair_authorized=False)
