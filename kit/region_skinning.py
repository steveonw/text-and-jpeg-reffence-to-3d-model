"""Explicit landmark-based biped weight pilot. Not an automatic anatomical rig.

All coordinates share a documented +Y up, +Z forward rest frame; +X is the
character's left. All planes, blend widths, joint/end locations and attachments
are supplied by the operator. No geometry edits or learned inference.
"""
from dataclasses import dataclass
import numpy as np

NAMES=('pelvis','spine','chest','neck','head',
       'shoulder.L','elbow.L','wrist.L','shoulder.R','elbow.R','wrist.R',
       'hip.L','knee.L','ankle.L','hip.R','knee.R','ankle.R')
PARENTS=np.array([-1,0,1,2,3,2,5,6,2,8,9,0,11,12,0,14,15],dtype=np.int64)


@dataclass(frozen=True)
class RegionConfig:
    # x distances relative to pelvis x; y/z in the original model coordinates.
    arm_x: tuple
    arm_y_ramp_low: tuple
    arm_y_ramp_high: tuple
    leg_y: tuple
    leg_mid_x: tuple
    leg_mid_y: tuple
    neck_x: tuple
    trunk_widths: tuple   # half widths for spine, chest, neck, head
    arm_widths: tuple     # elbow, wrist along chain
    leg_widths: tuple     # knee, ankle along chain


def _valid_points(v,j,ends):
    v=np.asarray(v,dtype=float);j=np.asarray(j,dtype=float);ends=np.asarray(ends,dtype=float)
    if v.ndim!=2 or v.shape[1:]!=(3,) or not len(v) or j.shape!=(len(NAMES),3) or ends.shape!=(4,3) or not np.isfinite(v).all() or not np.isfinite(j).all() or not np.isfinite(ends).all():
        raise ValueError('finite vertex, joint and four terminal arrays required')
    for i,chain in enumerate(((5,6,7),(8,9,10),(11,12,13),(14,15,16))):
        q=np.vstack([j[list(chain)],ends[i]])
        if np.any(np.linalg.norm(np.diff(q,axis=0),axis=1)<=1e-12):raise ValueError('degenerate limb segment')
    return v,j,ends


def smooth(a,b,x):
    if not np.isfinite([a,b]).all() or not a<b: raise ValueError('invalid transition interval')
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)


def chain_parameter(v, q):
    """Closest arclength on a piecewise linear chain; distal endpoints clamp."""
    delta=np.diff(q,axis=0);length=np.linalg.norm(delta,axis=1);cum=np.r_[0,np.cumsum(length)]
    if (length<=1e-12).any():raise ValueError('degenerate chain')
    d=v[:,None,:]-q[:-1];t=np.clip(np.einsum('nki,ki->nk',d,delta)/(length**2),0,1)
    residual=d-t[:,:,None]*delta;distance=np.einsum('nki,nki->nk',residual,residual)
    nearest=np.argmin(distance,axis=1);idx=np.arange(len(v))
    return cum[nearest]+t[idx,nearest]*length[nearest],cum


def _chain_weights(v,q,widths):
    s,cum=chain_parameter(v,q);w1,w2=widths
    if min(w1,w2)<=0 or w1+w2>=cum[2]-cum[1]:raise ValueError('overlapping or invalid joint transition widths')
    a=smooth(cum[1]-w1,cum[1]+w1,s);b=smooth(cum[2]-w2,cum[2]+w2,s)
    return np.stack([1-a,a*(1-b),b],axis=1)


def _trim(w,max_influences=4):
    # Stable order on ties. Report truncated mass rather than silently limiting.
    order=np.argsort(-w,axis=1,kind='stable');keep=order[:,:max_influences];out=np.zeros_like(w)
    np.put_along_axis(out,keep,np.take_along_axis(w,keep,axis=1),axis=1);s=out.sum(1)
    if (s<=0).any():raise ValueError('no supported influence')
    discarded=np.maximum(0,w.sum(1)-s)
    return out/s[:,None],dict(max_discarded_mass=float(discarded.max()),vertices_truncated=int((discarded>1e-12).sum()))


def region_weights(vertices,joints,ends,cfg,attachment=None):
    """Fixed anatomical partition plus smooth joint windows, no automatic anatomy.

    ends: (left fingertips, right fingertips, left toe, right toe).
    attachment: optional [0,1] chest-attachment membership per vertex. Its
    operator-provided segmentation overrides the general weights to chest.
    """
    v,j,ends=_valid_points(vertices,joints,ends)
    x=v[:,0]-j[0,0]; ax=np.abs(x);y=v[:,1]
    # Five trunk influences partition unity. Protect the narrow neck from
    # shoulder/clothing influence and keep the upper head rigid.
    if not np.all(np.diff(j[:5,1])>0):raise ValueError('trunk heights must increase')
    if len(cfg.trunk_widths)!=4 or not np.isfinite(cfg.trunk_widths).all() or min(cfg.trunk_widths)<=0:raise ValueError('invalid trunk blend widths')
    if np.any(np.array(cfg.trunk_widths[:-1])+np.array(cfg.trunk_widths[1:])>=np.diff(j[1:5,1])):raise ValueError('overlapping trunk windows')
    t=[smooth(j[k,1]-w,j[k,1]+w,y) for k,w in zip(range(1,5),cfg.trunk_widths)]
    neck_gate=(1-smooth(*cfg.neck_x,ax))
    # Head transition overrides the neck-width mask above the collar.
    t[2]*=np.maximum(neck_gate,t[3])
    s0,s1,s2,s3=t
    trunk=np.stack([1-s0,s0*(1-s1),s1*(1-s2),s2*(1-s3),s2*s3],axis=1)
    # Two side-specific limbs, never cross side at lower extremities.
    arm=smooth(*cfg.arm_x,ax)*smooth(*cfg.arm_y_ramp_low,y)*(1-smooth(*cfg.arm_y_ramp_high,y))
    leg=(1-smooth(*cfg.leg_y,y))*(1-smooth(*cfg.leg_mid_y,y)*(1-smooth(*cfg.leg_mid_x,ax)))
    # User supplied arm bands and leg bands may overlap in y; arm x separation
    # resolves this deterministically. No negative or unassigned weights.
    leg*=1-arm
    w=np.zeros((len(v),len(j)),float);w[:,:5]=trunk*(1-arm-leg)[:,None]
    for i,chain in enumerate(((5,6,7),(8,9,10),(11,12,13),(14,15,16))):
        q=np.vstack((j[list(chain)],ends[i]));w0=_chain_weights(v,q,cfg.arm_widths if i<2 else cfg.leg_widths)
        side=(x>=0) if i in (0,2) else (x<0);fraction=(arm if i<2 else leg)*side
        w[:,chain]=w0*fraction[:,None]
    if attachment is not None:
        a=np.asarray(attachment,dtype=float)
        if a.shape!=(len(v),) or not np.isfinite(a).all() or (a<0).any() or (a>1).any():raise ValueError('invalid chest attachment mask')
        w*=1-a[:,None];w[:,2]+=a
    if not np.allclose(w.sum(1),1,atol=1e-10,rtol=0):raise ValueError('partition does not sum to one')
    return _trim(w)


def distance_weights(vertices,joints,ends,softening):
    """Distance-only baseline; not called a validated or optimal skinning method."""
    v,j,ends=_valid_points(vertices,joints,ends)
    if not np.isfinite(softening) or softening<=0:raise ValueError('positive softening required')
    # Representative outgoing segment per pivot, including virtual terminal.
    tail=np.array([j[1],j[2],j[3],j[4],j[4]+(j[4]-j[3])*2,
                   j[6],j[7],ends[0],j[9],j[10],ends[1],
                   j[12],j[13],ends[2],j[15],j[16],ends[3]])
    d=tail-j;den=np.einsum('ji,ji->j',d,d)
    if (den<=1e-24).any():raise ValueError('invalid representative segments')
    p=v[:,None,:]-j;t=np.clip(np.einsum('nji,ji->nj',p,d)/den,0,1);r=p-t[:,:,None]*d
    dist=np.einsum('nji,nji->nj',r,r);score=1/(dist+softening**2)**2
    score/=score.sum(1)[:,None]
    return _trim(score)


def deformation_metrics(rest,posed,faces,weights,skin_matrices):
    """Local deformation risk proxies. Not a self-intersection certification."""
    v=np.asarray(rest,float);p=np.asarray(posed,float);f=np.asarray(faces);w=np.asarray(weights,float);mat=np.asarray(skin_matrices,float)
    if v.shape!=p.shape or v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(p).all():raise ValueError('invalid deformation')
    e=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    a=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1);b=np.linalg.norm(p[e[:,0]]-p[e[:,1]],axis=1)
    if (a<=0).any():raise ValueError('source degenerate edge')
    ratio=b/a
    def cross(x):return np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]])
    aa=cross(v);bb=cross(p);norm=np.linalg.norm(aa,axis=1);nb=np.linalg.norm(bb,axis=1)
    if (norm<=0).any():raise ValueError('source zero-area triangle')
    area=nb/norm
    # Compare to the rest normal rotated by the mean contributing rigid
    # rotations, NOT a true inversion proof. Used to flag local fold risk.
    wf=w[f].mean(1);expect=np.einsum('fj,jab,fb->fa',wf,mat[:,:3,:3],aa,optimize=True);dot=np.einsum('fa,fa->f',expect,bb)
    active=np.max(np.linalg.norm(p[f]-v[f],axis=-1),axis=1)>1e-9
    return dict(edges=len(e),triangles=len(f),moved_vertices=int((np.linalg.norm(p-v,axis=1)>1e-9).sum()),
                max_displacement=float(np.linalg.norm(p-v,axis=1).max()),edge_ratio_p01=float(np.quantile(ratio,.01)),edge_ratio_p99=float(np.quantile(ratio,.99)),
                edges_severe=int(((ratio<.35)|(ratio>2.5)).sum()),area_ratio_p01=float(np.quantile(area,.01)),area_ratio_p99=float(np.quantile(area,.99)),
                triangles_collapsed=int((area<.05).sum()),triangles_severely_stretched=int((area>4).sum()),normal_flip_proxy=int(((dot<0)&active).sum()))


def relax_weights(vertices,faces,weights,*,iterations=12,damping=.65,edge_floor=.001,locked=None):
    """Bounded adjacency smoothing, restricted to each vertex's original support.

    One-hot vertices and caller locked vertices never change. This cannot add a
    new bone to a region; it may reduce tiny-edge weight gradients but does not
    guarantee lower deformation strain or collisions. Return a fresh array.
    """
    from scipy.sparse import coo_matrix
    v=np.asarray(vertices,float);f=np.asarray(faces);w=np.asarray(weights,float)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(v) or w.ndim!=2 or w.shape[0]!=len(v) or not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(1),1,rtol=0,atol=1e-10) or not 0<=iterations<=40 or type(iterations)!=int or not 0<=damping<=1 or not np.isfinite(edge_floor) or edge_floor<=0:raise ValueError('invalid smoothing inputs')
    support=w>0;fixed=support.sum(1)<=1
    if locked is not None:
        l=np.asarray(locked)
        if l.dtype!=bool or l.shape!=(len(v),):raise ValueError('locked mask must be boolean per vertex')
        fixed|=l
    e=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    l=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)
    a=1/np.maximum(l,edge_floor)**2
    adj=coo_matrix((np.r_[a,a],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(v),len(v))).tocsr()
    norm=np.asarray(adj.sum(1)).ravel()
    if (norm<=0).any():raise ValueError('unused vertex')
    out=w.copy()
    for k in range(iterations):
        mean=(adj@out)/norm[:,None];mean*=support;s=mean.sum(1);ok=(~fixed)&(s>0)
        out[ok]=(1-damping)*out[ok]+damping*mean[ok]/s[ok,None]
        out[ok]/=out[ok].sum(1)[:,None]
    if np.any(out[~support]!=0) or not np.array_equal(out[fixed],w[fixed]):raise ValueError('support/anchor guard failed')
    return out,dict(iterations=iterations,damping=float(damping),edge_floor=float(edge_floor),locked=int(fixed.sum()),changed_rows=int(np.any(np.abs(out-w)>1e-12,axis=1).sum()),max_weight_change=float(np.abs(out-w).max()))
