"""Calibrated photometric normals and guarded relative relief.

No source or target normals enter the inverse calculation. Linear intensities
and calibrated lights on a regular registered orthographic grid only. Coherent
shading normals are not proof of geometry, and no result authorizes a repair.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

MISSING, UNCERTIFIED, ILL_CONDITIONED, BAD_FIT, NORMAL_OK = range(5)
NO_DEPTH, NONINTEGRABLE, FLAT, BUMP, DENT, MIXED = range(6)
RANGE_NONE, RANGE_AGREES, RANGE_CONFLICT = range(3)
POINT_NAMES=['missing','uncertified','ill_conditioned','bad_fit','normal_ok']
SHAPE_NAMES=['no_depth','nonintegrable','flat','bump','dent','mixed']
RANGE_NAMES=['none','agrees','conflict']

@dataclass(frozen=True)
class Gates:
    ambient:float=.12
    diffuse:float=.83
    min_observations:int=6
    min_singular:float=.12
    residual_tolerance:float=.008
    ambient_consistency:float=.008
    min_normal_z:float=.65
    min_incidence:float=.025
    curl_rms_limit:float=.10
    gradient_residual_limit:float=.025
    relief_threshold:float=.035
    range_tolerance:float=.014

def unit(v):
    v=np.asarray(v,float);norm=np.linalg.norm(v,axis=-1,keepdims=True)
    if not np.isfinite(v).all() or (norm<=0).any():raise ValueError('bad direction')
    return v/norm

def rim_mask(n):
    m=np.zeros((n,n),bool);m[[0,-1],:]=True;m[:,[0,-1]]=True
    return m

def detrend(z,spacing):
    n=z.shape[0];y,x=np.indices(z.shape);A=np.stack([np.ones_like(x),x*spacing,y*spacing],axis=-1).astype(float)
    m=rim_mask(n);fit=np.linalg.lstsq(A[m],z[m],rcond=None)[0]
    return z-A@fit

def relief_class(z,threshold):
    pos=float(np.max(z))>=threshold;neg=float(np.min(z))<=-threshold
    return MIXED if pos and neg else BUMP if pos else DENT if neg else FLAT

def integrate(p,q,spacing):
    """Least-squares edge integration with one gauge; no missing-node fill."""
    p=np.asarray(p,float);q=np.asarray(q,float)
    if p.shape!=q.shape or p.ndim!=2 or p.shape[0]!=p.shape[1] or p.shape[0]<3 or not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(spacing) or spacing<=0:raise ValueError('invalid complete gradient grid')
    n=p.shape[0];idx=np.arange(n*n).reshape(n,n)
    h=(p[:,:-1]+p[:,1:])/2;v=(q[:-1,:]+q[1:,:])/2
    lhs=np.r_[idx[:,:-1].ravel(),idx[:-1,:].ravel()];rhs=np.r_[idx[:,1:].ravel(),idx[1:,:].ravel()]
    m=len(lhs);rows=np.r_[np.arange(m),np.arange(m),m];cols=np.r_[lhs,rhs,0]
    data=np.r_[-np.ones(m),np.ones(m),1.]
    A=sparse.coo_matrix((data,(rows,cols)),shape=(m+1,n*n)).tocsr()
    b=np.r_[h.ravel()*spacing,v.ravel()*spacing,0.]
    sol=lsqr(A,b,atol=1e-12,btol=1e-12,iter_lim=n*n)
    if sol[1] not in (0,1,2):raise RuntimeError('gradient solver did not converge')
    z=sol[0].reshape(n,n);z-=z[rim_mask(n)].mean()
    residual=(A@sol[0]-b)[:-1]/spacing
    curl=(h[:-1,:]+v[:,1:]-h[1:,:]-v[:,:-1])/spacing
    return z,float(np.sqrt(np.mean(curl**2))),float(np.sqrt(np.mean(residual**2)))

def infer(lights,radiance,valid,spacing,range_z,range_valid,certified,gates=Gates()):
    """Return normal/albedo estimates and complete-patch, unapproved relief evidence."""
    lights=unit(lights);Y=np.asarray(radiance,float);V=np.asarray(valid)
    R=np.asarray(range_z,float);RV=np.asarray(range_valid)
    if lights.ndim!=2 or lights.shape[1]!=3 or Y.ndim!=3 or Y.shape[0]!=len(lights) or Y.shape[1]!=Y.shape[2] or Y.shape[1]<3:raise ValueError('shape')
    if V.shape!=Y.shape or V.dtype!=bool or R.shape!=Y.shape[1:] or RV.shape!=R.shape or RV.dtype!=bool:raise ValueError('masks')
    if not np.isfinite(Y[V]).all() or (Y[V]<0).any() or not np.isfinite(R[RV]).all():raise ValueError('invalid known evidence')
    if not isinstance(certified,(bool,np.bool_)) or not np.isfinite(spacing) or spacing<=0:raise ValueError('invalid metadata')
    vals=[gates.ambient,gates.diffuse,gates.min_singular,gates.residual_tolerance,gates.ambient_consistency,gates.min_normal_z,gates.min_incidence,gates.curl_rms_limit,gates.gradient_residual_limit,gates.relief_threshold,gates.range_tolerance]
    if not np.isfinite(vals).all() or min(vals)<=0 or gates.min_observations<5 or gates.min_normal_z>=1 or gates.min_incidence>=1:raise ValueError('invalid gates')
    n=Y.shape[1];Y=Y.reshape(len(lights),-1);V=V.reshape(len(lights),-1)
    count=n*n;state=np.full(count,MISSING,np.uint8);normal=np.full((count,3),np.nan);albedo=np.full(count,np.nan);maxres=np.full(count,np.nan)
    D=np.column_stack((np.ones(len(lights)),gates.diffuse*lights))
    # Multiple-valued direction IDs never substitute for distinct observations.
    patterns, groups=np.unique(V.T,axis=0,return_inverse=True)
    for i,m in enumerate(patterns):
        ids=np.flatnonzero(groups==i)
        if not m.any():continue
        if not certified:state[ids]=UNCERTIFIED;continue
        if m.sum()<gates.min_observations:continue
        dm=D[m];distinct=len(np.unique(np.round(lights[m],10),axis=0))
        if distinct<gates.min_observations or np.linalg.svd(dm,compute_uv=False)[-1]<gates.min_singular:
            state[ids]=ILL_CONDITIONED;continue
        obs=Y[m][:,ids];fit=np.linalg.lstsq(dm,obs,rcond=None)[0]
        rho=np.linalg.norm(fit[1:],axis=0)
        normals=(fit[1:]/np.maximum(rho,1e-20)).T
        residual=np.max(np.abs(dm@fit-obs),axis=0);maxres[ids]=residual
        ok=(rho>1e-5)&(rho<=1)&(normals[:,2]>=gates.min_normal_z)&(np.min(lights[m]@normals.T,axis=0)>=gates.min_incidence)&(residual<=gates.residual_tolerance)&(np.abs(fit[0]-gates.ambient*rho)<=gates.ambient_consistency)
        state[ids]=BAD_FIT;good=ids[ok];state[good]=NORMAL_OK;normal[good]=normals[ok];albedo[good]=rho[ok]
    state=state.reshape(n,n);normal=normal.reshape(n,n,3);albedo=albedo.reshape(n,n)
    raw=np.full((n,n),np.nan);height=raw.copy();shape=NO_DEPTH;curl=np.nan;res=np.nan;range_status=RANGE_NONE;range_error=np.nan
    if np.all(state==NORMAL_OK):
        p=-normal[...,0]/normal[...,2];q=-normal[...,1]/normal[...,2]
        raw,curl,res=integrate(p,q,float(spacing))
        if curl>gates.curl_rms_limit or res>gates.gradient_residual_limit:shape=NONINTEGRABLE
        else:
            height=raw.copy();shape=relief_class(detrend(height,spacing),gates.relief_threshold)
            # Independent sparse range observations only compare relative height.
            # A single absolute range or a tight cluster cannot corroborate relief.
            rr,cc=np.where(RV)
            if len(rr)>=4 and np.ptp(rr)>=(n-1)/2 and np.ptp(cc)>=(n-1)/2:
                diff=R[RV]-height[RV];range_error=float(np.max(np.abs(diff-np.median(diff))))
                range_status=RANGE_AGREES if range_error<=gates.range_tolerance else RANGE_CONFLICT
    return dict(point_state=state,normal=normal,albedo=albedo,max_residual=maxres.reshape(n,n),
                raw_height=raw,height=height,shape=np.array(shape,np.uint8),curl_rms=np.array(curl),gradient_residual=np.array(res),
                range_state=np.array(range_status,np.uint8),range_error=np.array(range_error),authorized=np.array(False))
