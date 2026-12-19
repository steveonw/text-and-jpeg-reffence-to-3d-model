"""NS.2 controlled local hypothesis classifier, CPU-only.

This is a registered discrete-voxel experiment, not natural-image inference.
A calibrated parallel camera samples the first occupied voxel with exact
grid-cell traversal; directional shadows use the same traversal from surface
face centers. Trusted masks are separate from RGB. No depth images, true
geometry, hidden labels, or held-out views enter fit(). No geometry is edited.
"""
from dataclasses import dataclass, asdict
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
from scipy import ndimage
from negative_space import mask_labels, PIXEL_BACKGROUND

GRID = (36, 16, 36)
N = int(np.prod(GRID))
W = H = 44
TOP, BOTTOM = 12, 3
THICKNESS = TOP - BOTTOM + 1
RADIUS = tuple(np.arange(4.5, 8., .5).tolist())
STRETCH = (1., 1.5)
ANGLES = (0, 45, 90, 135)
MIN_CLASS_GAP, REL_CLASS_GAP = .008, .12
MIN_SHAPE_GAP, REL_SHAPE_GAP = .004, .10
MAX_TRAIN, MAX_HOLDOUT = .075, .075
CLASSES = ("flat", "paint", "groove", "pocket", "through")
ARMS = ("full", "mask-only", "no-shadow")
NORMALS = np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]], np.float32)
X,Y,Z = np.indices(GRID)
BODY = (X>=6)&(X<30)&(Z>=6)&(Z<30)&(Y>=BOTTOM)&(Y<=TOP)
LOCAL = BODY & ((X+.5-18)**2+(Z+.5-18)**2 <= 10.5**2)
HANDLE = (((X+.5-30.)**2+(Y+.5-8.)**2 <= 4.7**2) &
          ((X+.5-30.)**2+(Y+.5-8.)**2 >= 2.5**2) & (np.abs(Z+.5-18.) <= 1.5))
CENTERS = np.stack([X+.5,Y+.5,Z+.5],axis=-1).reshape(-1,3)
VIEWS = {
    "top": (0.,1.,0.), "east": (1.,.85,0.), "north": (-.35,.85,1.),
    "side_x": (1.,0.,0.), "side_z": (0.,0.,1.),
    "new_diag": (.75,.8,-1.), "new_west": (-1.,.55,-.7),
    "bottom": (.15,-1.,.1),
}
RIGS = {
    "light_a": ((.63,.75,.24),.23,.76),
    "light_b": ((-.67,.50,.55),.29,.67),
    "ambient": ((0.,1.,0.),.62,0.),
}
PROTOCOL = dict(grid=GRID, image=[W,H], thickness=THICKNESS, radii=RADIUS,
                stretch=STRETCH, angles=ANGLES, views=VIEWS, rigs=RIGS,
                thresholds=dict(class_absolute=MIN_CLASS_GAP,class_relative=REL_CLASS_GAP,
                                shape_absolute=MIN_SHAPE_GAP,shape_relative=REL_SHAPE_GAP,
                                train_max=MAX_TRAIN,holdout_max=MAX_HOLDOUT),
                geometry="registered voxel slab, centered opening, optional fixed exterior handle",
                fitting="train only, same fine circle grid and depth grid; two bounded RGB albedos",
                holdout="veto only, frozen parameters and albedos; no reselection",
                arms=ARMS)


@dataclass(frozen=True, order=True)
class Hypothesis:
    kind: str
    radius: float = 0.
    stretch: float = 0.
    angle: int = 0
    depth: int = 0

    def __post_init__(self):
        if self.kind not in CLASSES:
            raise ValueError("unknown kind")
        if not np.isfinite([self.radius,self.stretch,self.angle,self.depth]).all():
            raise ValueError("nonfinite parameter")
        if self.kind == "flat":
            if any([self.radius,self.stretch,self.angle,self.depth]):
                raise ValueError("flat has no opening parameters")
            return
        if not (0 <= self.stretch < self.radius and self.radius+self.stretch <= 10):
            raise ValueError("bad rim")
        if not isinstance(self.angle,(int,np.integer)) or not isinstance(self.depth,(int,np.integer)):
            raise ValueError("angle/depth must be integers")
        d = self.depth
        if not ((self.kind=="paint" and d==0) or (self.kind=="groove" and d in (1,2)) or
                (self.kind=="pocket" and 3<=d<THICKNESS) or (self.kind=="through" and d==THICKNESS)):
            raise ValueError("depth disagrees with class")


def bank():
    """Every rim family gets the same fine radius/depth search, no coarse-circle bias."""
    yield Hypothesis("flat")
    for r in RADIUS:
        shapes=[(0.,0)]+[(s,a) for s in STRETCH for a in ANGLES]
        for stretch, angle in shapes:
            yield Hypothesis("paint",r,stretch,angle,0)
            for d in range(1,THICKNESS+1):
                k="groove" if d<=2 else "pocket" if d<THICKNESS else "through"
                yield Hypothesis(k,r,stretch,angle,d)


def rim(h):
    if h.kind=="flat":
        return np.zeros(GRID,bool)
    a=np.deg2rad(h.angle); x=X+.5-18.;z=Z+.5-18.
    u=x*np.cos(a)+z*np.sin(a);v=-x*np.sin(a)+z*np.cos(a)
    return (u/(h.radius+h.stretch))**2+(v/(h.radius-h.stretch))**2 <= 1


def geometry(h,handle=False):
    """Return occupied voxels and which exposed faces bear the inner material."""
    ring=rim(h)
    remove=BODY & ring & (Y>TOP-h.depth) if h.depth else np.zeros(GRID,bool)
    occ=(BODY | (HANDLE if handle else False)) & ~remove
    inner=np.zeros((N,6),bool)
    if h.kind=="paint":
        inner[:,3]=(BODY & ring & (Y==TOP)).ravel()
    elif h.depth:
        for face,n in enumerate(NORMALS.astype(int)):
            ax=int(np.flatnonzero(n)[0]);step=int(n[ax])
            inner[:,face]=(occ & np.roll(remove,-step,axis=ax)).ravel()
    return occ,inner


def connected_path(empty):
    """6-connected path INSIDE the registered slab, not around it or through a handle."""
    e=np.asarray(empty)
    if e.dtype!=bool or e.shape!=GRID:
        raise ValueError("empty grid must be boolean and registered")
    labs,_=ndimage.label(e & BODY,ndimage.generate_binary_structure(3,1))
    a=np.unique(labs[:,TOP,:]);b=np.unique(labs[:,BOTTOM,:])
    both=np.intersect1d(a[a!=0],b[b!=0])
    return bool(len(both))


def _unit(d):
    d=np.asarray(d,np.float64)
    if d.shape!=(3,) or not np.isfinite(d).all() or np.linalg.norm(d)==0:
        raise ValueError("bad direction")
    return d/np.linalg.norm(d)


def trace(orig,direction):
    """Vectorized exact grid DDA. At a simultaneous edge crossing, advance all tied axes.

    Sentinel N is outside the grid. Face code names the entry face of each visited
    voxel. Zero-length corner touches do not count as traversed cells.
    """
    d=_unit(direction);orig=np.asarray(orig,np.float64).reshape(-1,3)
    nr=len(orig);size=np.array(GRID)
    tlo=np.full((nr,3),-np.inf);thi=np.full((nr,3),np.inf)
    good=np.isfinite(orig).all(1)
    for a in range(3):
        if abs(d[a])<1e-12:
            good &= (orig[:,a]>=0)&(orig[:,a]<size[a])
        else:
            qa=(0-orig[:,a])/d[a];qb=(size[a]-orig[:,a])/d[a]
            tlo[:,a]=np.minimum(qa,qb);thi[:,a]=np.maximum(qa,qb)
    t0=np.maximum(0,tlo.max(1));t1=thi.min(1)
    good &= t1>t0+1e-9
    start=np.where(good,t0,0)
    coord=np.floor(orig+(start[:,None]+1e-8)*d).astype(np.int32)
    face_axis=tlo.argmax(1)
    face=(2*face_axis+(d[face_axis]<0)).astype(np.uint8)
    step=np.sign(np.where(abs(d)>1e-12,d,0)).astype(int)
    maxsteps=sum(GRID)+1
    idx=np.full((nr,maxsteps),N,np.int32);faces=np.zeros((nr,maxsteps),np.uint8)
    for s in range(maxsteps):
        active=good & (coord>=0).all(1)&(coord<size).all(1)
        if not active.any():
            idx=idx[:,:s];faces=faces[:,:s];break
        rows=np.flatnonzero(active);q=coord[rows]
        idx[rows,s]=(q[:,0]*GRID[1]+q[:,1])*GRID[2]+q[:,2];faces[rows,s]=face[rows]
        crossing=np.full((len(rows),3),np.inf)
        for a in range(3):
            if step[a]:
                boundary=q[:,a]+(step[a]>0)
                crossing[:,a]=(boundary-orig[rows,a])/d[a]
        nxt=crossing.min(1);ties=np.abs(crossing-nxt[:,None])<1e-8
        axis=crossing.argmin(1)
        coord[rows]+=ties*step
        face[rows]=(2*axis+(d[axis]<0)).astype(np.uint8)
        good[rows]&=nxt<t1[rows]-1e-9
    return np.ascontiguousarray(idx),np.ascontiguousarray(faces)


@dataclass
class Camera:
    idx: np.ndarray
    face: np.ndarray
    roi: np.ndarray


@lru_cache(None)
def camera(name):
    if name not in VIEWS:
        raise ValueError("unknown view")
    toward=_unit(VIEWS[name]);up=np.array([0.,1.,0.])
    if abs(toward@up)>.95:
        up=np.array([0.,0.,-1.])
    right=_unit(np.cross(up,toward));up=_unit(np.cross(toward,right))
    r,c=np.indices((H,W))
    o=np.array(GRID)/2+70*toward+(c.ravel()[:,None]+.5-W/2)*right-(r.ravel()[:,None]+.5-H/2)*up
    idx,face=trace(o,-toward)
    # Registered local ROI fixed before truth; any ray through local body.
    roi=np.r_[LOCAL.ravel(),False][idx].any(1)
    return Camera(idx,face,roi)


@lru_cache(None)
def illumination(rig):
    if rig not in RIGS:
        raise ValueError("unknown lighting rig")
    d,ambient,direct=RIGS[rig];light=_unit(d)
    # Precompute from face centers, not voxel centers, so wall shadow boundaries
    # are actual occlusion in this discrete model.
    lam=np.maximum(0,NORMALS@light)
    shadows={}
    if direct>0:
        for f,n in enumerate(NORMALS):
            if lam[f]>1e-8:
                rays,_=trace(CENTERS+(0.5+1e-6)*n,light)
                shadows[f]=rays
    return np.float32(ambient),np.float32(direct),lam.astype(np.float32),shadows


@dataclass
class Features:
    mask: np.ndarray
    shade: np.ndarray
    inner: np.ndarray
    roi: np.ndarray


def render_features(h,handle,rig,views,*,cast_shadows=True):
    """Forward image features; albedo is fitted separately to TRAIN RGB."""
    return render_geometry(*geometry(h,handle),rig,views,cast_shadows=cast_shadows)


def render_geometry(occ,inner,rig,views,*,cast_shadows=True):
    """Diagnostic forward renderer for any discrete registered geometry."""
    if occ.shape!=GRID or occ.dtype!=bool or inner.shape!=(N,6) or inner.dtype!=bool:
        raise ValueError("bad registered geometry")
    o=np.r_[occ.ravel(),False]
    ambient,direct,lam,shadow=illumination(rig)
    masks=[];shades=[];parts=[];rois=[]
    # Cache visibility for a face/cell shared by multiple cameras.
    shade_by_face=np.full((N,6),-1,np.float32)
    for name in views:
        cam=camera(name);hit=o[cam.idx];m=hit.any(1);first=hit.argmax(1)
        rows=np.flatnonzero(m);cells=cam.idx[rows,first[rows]];face=cam.face[rows,first[rows]]
        shade=np.zeros(len(m),np.float32);part=np.zeros(len(m),bool)
        for f in np.unique(face):
            chosen=face==f;unique=np.unique(cells[chosen]);missing=unique[shade_by_face[unique,f]<0]
            if len(missing):
                val=np.full(len(missing),ambient,np.float32)
                if f in shadow:
                    blocked=o[shadow[f][missing]].any(1) if cast_shadows else np.zeros(len(missing),bool)
                    val[~blocked]+=direct*lam[f]
                shade_by_face[missing,f]=val
            shade[rows[chosen]]=shade_by_face[cells[chosen],f]
        part[rows]=inner[cells,face]
        masks.append(m);shades.append(shade);parts.append(part);rois.append(cam.roi)
    return Features(np.stack(masks).reshape(-1,H,W),np.stack(shades).reshape(-1,H,W),
                    np.stack(parts).reshape(-1,H,W),np.stack(rois).reshape(-1,H,W))


def rgb_image(f,albedo,background):
    a=np.asarray(albedo,np.float32);bg=np.asarray(background,np.uint8)
    if a.shape!=(2,3) or not np.isfinite(a).all() or (a<0).any() or (a>1).any() or bg.shape!=(3,):
        raise ValueError("invalid colors")
    rgb=np.broadcast_to(bg,f.mask.shape+(3,)).copy()
    rgb[f.mask]=np.clip(np.rint(255*f.shade[f.mask,None]*a[f.inner[f.mask].astype(int)]),0,255).astype(np.uint8)
    return rgb


@dataclass
class Observation:
    rgb: np.ndarray
    mask: np.ndarray
    available: np.ndarray
    views: tuple
    rig: str
    handle: bool

    def __post_init__(self):
        shape=(len(self.views),H,W)
        if not self.views or len(set(self.views))!=len(self.views) or any(v not in VIEWS for v in self.views):
            raise ValueError("invalid view list")
        if self.rig not in RIGS or type(self.handle)!=bool:
            raise ValueError("invalid rig/handle")
        if self.mask.shape!=shape or self.available.shape!=shape or self.rgb.shape!=shape+(3,) or self.mask.dtype!=bool or self.available.dtype!=bool or self.rgb.dtype!=np.uint8:
            raise ValueError("invalid observation arrays")


def observed_empty(obs):
    """Only trusted, available background rays contribute. For this voxel model
    a traversed cell on a background ray cannot be occupied."""
    out=np.zeros(N+1,bool)
    for i,v in enumerate(obs.views):
        labels=mask_labels(obs.mask[i],available=obs.available[i])
        bg=labels.ravel()==PIXEL_BACKGROUND
        out[camera(v).idx[bg].ravel()]=True
    return out[:N].reshape(GRID)


def score_features(f,obs,albedo=None,*,rgb_weight=1.):
    """Fit two RGB albedos on available matched training foreground; compare
    actual masks plus color residual in a fixed local ROI. Frozen albedo can be
    supplied for evaluation, never refitted on holdout.
    """
    common=obs.available & f.mask & obs.mask
    scale=f.shade
    y=obs.rgb.astype(np.float32)/255
    if albedo is None:
        a=np.full((2,3),.5,np.float32)
        for p in (0,1):
            q=common & (f.inner==p)
            z=scale[q];den=float(z@z)
            if den>1e-8:
                a[p]=np.clip((z[:,None]*y[q]).sum(0)/den,0,1)
    else:
        a=np.asarray(albedo,np.float32)
        if a.shape!=(2,3) or not np.isfinite(a).all() or (a<0).any() or (a>1).any():
            raise ValueError("invalid frozen albedo")
    valid=f.roi & obs.available;n=int(valid.sum())
    if not n:
        return None,a
    mismatch=int(((f.mask ^ obs.mask)&valid).sum())
    q=common & valid
    diff=scale[q,None]*a[f.inner[q].astype(int)]-y[q]
    rms=float(np.sqrt((diff*diff).sum()/max(1,n*3)))
    return float(mismatch/n+rgb_weight*rms),a


def _record(h,score,a):
    return dict(hypothesis=asdict(h),score=float(score),albedo=a.tolist())


def fit_group(observations,arm="full"):
    """Train on one rig, view subset and registered exterior; never reads truth or holdout.
    Circle and ellipse search the same radii and depths. A complex rim must earn
    an absolute AND relative improvement over the best equally refined circle.
    """
    if arm not in ARMS:raise ValueError("unknown comparison arm")
    observations=list(observations)
    if not observations:
        return []
    first=observations[0];key=(first.handle,first.rig,first.views)
    if any((o.handle,o.rig,o.views)!=key for o in observations):
        raise ValueError("fit_group requires one acquisition configuration")
    best=[{} for _ in observations]
    path=[connected_path(observed_empty(o)) for o in observations]
    count=0
    for h in bank():
        f=render_features(h,*key,cast_shadows=arm!="no-shadow")
        count+=1
        for j,o in enumerate(observations):
            s,a=score_features(f,o,rgb_weight=float(arm!="mask-only"))
            if s is None:continue
            k=(h.kind,bool(h.stretch))
            old=best[j].get(k)
            if old is None or s<old["score"]-1e-12:
                best[j][k]=_record(h,s,a)
    results=[]
    for j,o in enumerate(observations):
        families={}
        for kind in CLASSES:
            circle=best[j].get((kind,False));ellipse=best[j].get((kind,True))
            if circle is None:continue
            chosen=circle
            if ellipse is not None:
                need=max(MIN_SHAPE_GAP,REL_SHAPE_GAP*circle["score"])
                if circle["score"]-ellipse["score"]>=need:
                    chosen=ellipse
            families[kind]=dict(selected=chosen,circle=circle,ellipse=ellipse)
        if len(families)<2:
            results.append(dict(decision="unknown",reason="no_available_local_rays",path=path[j],tested=count,families=families));continue
        order=sorted(families,key=lambda k:(families[k]["selected"]["score"],k))
        winner=families[order[0]]["selected"];runner=families[order[1]]["selected"]
        gap=runner["score"]-winner["score"]
        label=order[0];reason="train_margin_met"
        if winner["score"]>MAX_TRAIN:label,reason="unknown","poor_train_fit"
        elif gap<max(MIN_CLASS_GAP,REL_CLASS_GAP*runner["score"]):label,reason="unknown","competing_explanations"
        elif order[0]=="through" and not (path[j] and connected_path(~geometry(Hypothesis(**winner["hypothesis"]),o.handle)[0])):label,reason="unknown","no_observed_connected_path"
        elif order[0]!="through" and path[j]:label,reason="unknown","candidate_conflicts_with_connected_path"
        results.append(dict(decision=label,reason=reason,path=path[j],winner=winner,runner=runner,
                            class_gap=gap,tested=count,families=families))
    return results


def holdout_veto(prediction,obs,arm="full"):
    """A holdout can reject, never select, a hypothesis. No fitted albedo changes."""
    if arm not in ARMS:raise ValueError("unknown comparison arm")
    if prediction["decision"]=="unknown":
        return dict(decision="unknown",reason=prediction["reason"],holdout_score=None)
    h=Hypothesis(**prediction["winner"]["hypothesis"])
    if h.kind!=prediction["decision"]:
        raise ValueError("prediction class/winner differs")
    if h.kind=="through" and not (prediction.get("path",False) and connected_path(~geometry(h,obs.handle)[0])):
        raise ValueError("through claim has no frozen observed-path certificate")
    f=render_features(h,obs.handle,obs.rig,obs.views,cast_shadows=arm!="no-shadow")
    s,_=score_features(f,obs,prediction["winner"]["albedo"],rgb_weight=float(arm!="mask-only"))
    if s is None or s>MAX_HOLDOUT:
        return dict(decision="unknown",reason="heldout_veto",holdout_score=s)
    if h.kind!="through" and connected_path(observed_empty(obs)):
        return dict(decision="unknown",reason="heldout_path_conflict",holdout_score=s)
    return dict(decision=h.kind,reason="heldout_confirmed",holdout_score=s)


def canonical(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(obs):
    """No case IDs or answer labels; excludes unavailable observations."""
    h=hashlib.sha256(canonical(dict(views=obs.views,rig=obs.rig,handle=obs.handle)))
    h.update(obs.available.tobytes())
    h.update(obs.mask[obs.available].tobytes())
    h.update(obs.rgb[obs.available].tobytes())
    return h.hexdigest()
