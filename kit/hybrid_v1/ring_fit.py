"""Optional multi-view ring registration for existing loft.Profile / face fields.

Author coordinates: +X right, front -Y, Z up. Rows [z, cx, half_width, y_front, y_back].
An oblique observation [z, yaw_degrees, u_min, u_max, confidence] means projected
u=x*cos(yaw)+y*sin(yaw), in the same local units and origin. Use NaN for an
occluded/unreliable edge. Cameras must be registered beforehand; this does not
calibrate cameras or reconstruct concavities. Only fits convex-ish, single-section
forms. Split branches/occluding parts. Existing loft/carve/export unchanged.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from loft import Profile,build_loft

class Rings:
    def __init__(self,rows,z,front_exp,back_exp):
        rows=np.asarray(rows,float);self.rows=rows
        self.z=rows[:,0];self.geom=PchipInterpolator(self.z,rows[:,1:],axis=0)
        self.front_exp=PchipInterpolator(z,front_exp);self.back_exp=PchipInterpolator(z,back_exp)
    def sample(self,z,n=180):
        z=np.clip(np.atleast_1d(z),self.z[0],self.z[-1])
        cx,w,fy,by=self.geom(z).T;cy=(fy+by)/2;ry=(by-fy)/2
        a=np.arange(n)*2*np.pi/n;cs=np.cos(a);sn=np.sin(a)
        e=np.where(sn[None,:]<0,self.front_exp(z)[:,None],self.back_exp(z)[:,None])
        rad=((abs(cs)[None,:]/w[:,None])**e+(abs(sn)[None,:]/ry[:,None])**e)**(-1/e)
        return np.stack([cx[:,None]+rad*cs,cy[:,None]+rad*sn,np.broadcast_to(z[:,None],rad.shape)],axis=-1)
    def profile(self,nstations=81,n=180):
        z=np.linspace(self.z[0],self.z[-1],nstations);r=self.sample(z,n)
        cx,w,fy,by=self.geom(z).T;c=np.c_[cx,(fy+by)/2]
        return Profile(z,c,np.linalg.norm(r[:,:,:2]-c[:,None,:],axis=2))
    def supports(self,z,yaw):
        z=np.atleast_1d(z);a=np.radians(yaw);cx,w,fy,by=self.geom(z).T
        cy=(fy+by)/2;ry=(by-fy)/2;C=cx*np.cos(a)+cy*np.sin(a)
        ef=self.front_exp(z);eb=self.back_exp(z)
        el=np.where(np.sin(a)>=0,ef,eb);eh=np.where(np.sin(a)>=0,eb,ef)
        def h(e):
            q=e/(e-1);return ((w*abs(np.cos(a)))**q+(ry*abs(np.sin(a)))**q)**(1/q)
        return np.c_[C-h(el),C+h(eh)]

def fit(rows,observations,*,base=2.18,soft=True,regularization=0.02,control_supports=None):
    """Return (Rings, diagnostics). Fit only measured edges; missing values stay NaN.
    Optional control_supports [N,2] are exported baseline mesh projections at the
    same observations. When supplied fit the observed change from that control,
    instead of double-counting local sculpted details. Do not supply if the control
    is unrelated to the base sections. Inputs in a common local coordinate frame.
    """
    rows=np.asarray(rows,float);obs=np.asarray(observations,float).reshape(-1,5).copy()
    if rows.ndim!=2 or rows.shape[1]!=5 or len(rows)<2 or not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0) or np.any(rows[:,2]<=0) or np.any(rows[:,4]<=rows[:,3]):
        raise ValueError("Need increasing finite rows, positive width and depth")
    if len(obs) and (not np.isfinite(obs[:,[0,1,4]]).all() or np.any(obs[:,0]<rows[0,0]) or np.any(obs[:,0]>rows[-1,0]) or np.any(obs[:,4]<0)):
        raise ValueError("Invalid registered observations")
    knots=np.unique(np.r_[rows[0,0],obs[:,0],rows[-1,0]])
    target=obs[:,2:4].copy();neutral=Rings(rows,knots,np.full(len(knots),base),np.full(len(knots),base))
    if control_supports is not None:
        control=np.asarray(control_supports,float)
        if control.shape!=target.shape:raise ValueError("control_supports must have shape [N,2]")
        target=target-control+neutral.supports(obs[:,0],obs[:,1])
    usable=np.isfinite(target)&(obs[:,4,None]>0)
    # Cardinal or nearly cardinal views cannot estimate section curvature.
    usable&=((abs(np.sin(np.radians(obs[:,1]))*np.cos(np.radians(obs[:,1])))>.08)[:,None])
    scale=max(np.median(rows[:,2]),1e-8)
    n=len(knots);basevec=np.full(2*n,base)
    def make(x):return Rings(rows,knots,x[:n],x[n:])
    if usable.any():
        def residual(x):
            r=make(x);e=(r.supports(obs[:,0],obs[:,1])-target)*np.sqrt(obs[:,4,None])/scale
            d1=np.diff(x[:n],2);d2=np.diff(x[n:],2)
            return np.r_[e[usable],regularization*np.r_[d1,d2],.012*(x-basevec)]
        x=least_squares(residual,basevec,bounds=(1.28,4.8)).x
    else:x=basevec
    result=make(x)
    if soft:
        # Smooth in physical height, not station index. Keep most of the
        # measured correction and avoid strongly faceted/pinched quadrants.
        z=np.linspace(rows[0,0],rows[-1,0],401)
        f=base+.78*(gaussian_filter1d(result.front_exp(z),10,mode="nearest")-base)
        b=base+.78*(gaussian_filter1d(result.back_exp(z),10,mode="nearest")-base)
        result=Rings(rows,z,np.clip(f,1.54,3.15),np.clip(b,1.54,3.15))
    pred=result.supports(obs[:,0],obs[:,1]);before=neutral.supports(obs[:,0],obs[:,1])
    return result,{"observed_edges":int(usable.sum()),"base_mae":float(abs(before-target)[usable].mean()) if usable.any() else None,"fit_mae":float(abs(pred-target)[usable].mean()) if usable.any() else None,"soft":soft}

if __name__=="__main__":
    rows=np.array([[0,0,.10,-.16,.12],[.1,0,.2,-.22,.24],[.2,0,.12,-.1,.16]])
    truth=Rings(rows,rows[:,0],np.array([2.2,3.1,2.4]),np.array([2.18,2.7,2.18]))
    z=np.linspace(0,.2,9);yaw=np.full(len(z),40.);target=truth.supports(z,yaw)
    r,report=fit(rows,np.c_[z,yaw,target,np.ones(len(z))])
    q=r.sample(z,180);g=r.geom(z)
    assert np.allclose(q[:,:,0].min(1),g[:,0]-g[:,1])
    assert np.allclose(q[:,:,0].max(1),g[:,0]+g[:,1])
    assert np.allclose(q[:,:,1].min(1),g[:,2])
    assert np.allclose(q[:,:,1].max(1),g[:,3])
    p,f=build_loft(r.profile(),48,72);assert np.isfinite(p).all() and f.max()<len(p)
    assert report["fit_mae"]<report["base_mae"]
    empty,_=fit(rows,[]);assert np.isfinite(empty.sample(z)).all()
    print("Ring registration self-test passed:",report,"triangles",len(f))
