"""Section-defined organic forms and curved elliptical sweeps.
Profile: single star-shaped horizontal section per z. Sweep: curved centerline. Neither solves general branching/concave topology.
"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

class Profile:
    def __init__(self,z,center,radius):
        self.z=np.asarray(z);self.center=np.asarray(center);self.radius=np.asarray(radius)
        self.n=self.radius.shape[1]
        self.cinterp=PchipInterpolator(self.z,self.center,axis=0)
        self.rinterp=PchipInterpolator(self.z,self.radius,axis=0)
    def eval_z(self,z):
        z=np.clip(z,self.z[0],self.z[-1])
        return self.cinterp(z),np.maximum(self.rinterp(z),.0004)
    def rings(self,z,n):
        c,r=self.eval_z(z);u=np.arange(n)*self.n/n;i=np.floor(u).astype(int);a=u-i
        rr=r[:,i]*(1-a)+r[:,(i+1)%self.n]*a
        angle=np.arange(n)*2*np.pi/n
        xy=c[:,None,:]+rr[:,:,None]*np.stack([np.cos(angle),np.sin(angle)],axis=-1)[None,:,:]
        return np.concatenate([xy,np.broadcast_to(z[:,None,None],xy.shape[:2]+(1,))],axis=2)
    def sdf_grid(self,axes):
        x,y,z=axes; c,r=self.eval_z(z)
        # One radial distance field, exact same profile coordinates and angle interpolation as loft.
        dx=x[None,None,:]-c[:,0,None,None];dy=y[None,:,None]-c[:,1,None,None]
        angle=np.mod(np.arctan2(dy,dx),2*np.pi)*(self.n/(2*np.pi))
        i=np.floor(angle).astype(np.int32); frac=angle-i
        idx=np.arange(len(z))[:,None,None]
        rr=r[idx,i]*(1-frac)+r[idx,(i+1)%self.n]*frac
        field=(rr-np.sqrt(dx*dx+dy*dy)).astype('f4')
        return np.minimum(field,np.minimum(z-self.z[0],self.z[-1]-z)[:,None,None]).astype('f4')

def sections_from_meshes(meshes,n=96,nstations=27):
    # Cross-section of each original component; convex hull unifies overlapping components.
    # This deliberately fills sectional concavities and slightly smooths radius along z.
    p=np.concatenate([p for p,f,n,c in meshes]);f=np.concatenate([f+sum(len(m[0]) for m in meshes[:i]) for i,(p,f,n,c) in enumerate(meshes)])
    edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    a=p[edges[:,0]];b=p[edges[:,1]]
    lo,hi=float(p[:,2].min()),float(p[:,2].max())
    # More stations near the tips; avoid the degenerate exact extrema.
    z=lo+(hi-lo)*(.5-.5*np.cos(np.linspace(0,np.pi,nstations)))
    z[0]=lo+.0003;z[-1]=hi-.0003
    angles=np.arange(n)*2*np.pi/n
    dirs=np.column_stack([np.cos(angles),np.sin(angles)])
    centers=[];radii=[]
    for zz in z:
        m=(np.minimum(a[:,2],b[:,2])<=zz)&(np.maximum(a[:,2],b[:,2])>=zz)&(np.abs(a[:,2]-b[:,2])>1e-10)
        aa=a[m];bb=b[m];t=(zz-aa[:,2])/(bb[:,2]-aa[:,2]);xy=aa[:,:2]+t[:,None]*(bb[:,:2]-aa[:,:2])
        hull=ConvexHull(xy);poly=xy[hull.vertices];c=poly.mean(0)
        c[1]=0 # original animal bilateral and local axes known
        normal=hull.equations[:,:2];offset=hull.equations[:,2]
        den=normal@dirs.T;num=-(normal@c+offset)
        rad=np.min(np.where(den>1e-10,num[:,None]/np.maximum(den,1e-10),np.inf),axis=0)
        assert rad.min()>0
        centers.append(c);radii.append(rad)
    c=np.asarray(centers);rr=np.asarray(radii)
    # bounded gentle smoothing; preserve ends. Angular wrap removes polygon source facets.
    rs=gaussian_filter1d(gaussian_filter1d(rr,.65,axis=0,mode='nearest'),.75,axis=1,mode='wrap')
    cs=gaussian_filter1d(c,.55,axis=0,mode='nearest')
    rs[[0,-1]]=rr[[0,-1]];cs[[0,-1]]=c[[0,-1]]
    return Profile(z,cs,rs)

def build_loft(profile,rows=48,n=48):
    # Cosine sampling concentrates rings near extremities, no intermediate holes.
    t=.5-.5*np.cos(np.linspace(0,np.pi,rows))
    z=profile.z[0]+t*(profile.z[-1]-profile.z[0])
    rings=profile.rings(z,n); p=rings.reshape(-1,3)
    a=np.arange((rows-1)*n).reshape(rows-1,n);b=np.roll(a,-1,axis=1);c=a+n;d=b+n
    f=np.concatenate([np.stack([a,b,d],-1).reshape(-1,3),np.stack([a,d,c],-1).reshape(-1,3)])
    # Separate center points on caps: genuine closed solid, no degenerate duplicated poles.
    bot=p[:n].mean(0);top=p[-n:].mean(0);k=len(p);p=np.vstack([p,bot,top])
    j=np.arange(n);jj=np.roll(j,-1);last=(rows-1)*n
    f=np.concatenate([f,np.column_stack([np.full(n,k),jj,j]),np.column_stack([np.full(n,k+1),last+j,last+jj])])
    return p.astype('f4'),f.astype('u4')


from native import unit

def closed_strip(rows):
    nr,n,_=rows.shape; p=rows.reshape(-1,3)
    a=np.arange((nr-1)*n).reshape(nr-1,n);b=np.roll(a,-1,axis=1);c=a+n;d=b+n
    f=np.concatenate([np.stack([a,b,d],axis=-1).reshape(-1,3),np.stack([a,d,c],axis=-1).reshape(-1,3)])
    k=len(p);p=np.vstack([p,p[:n].mean(0),p[-n:].mean(0)])
    j=np.arange(n);jj=np.roll(j,-1);last=(nr-1)*n
    f=np.concatenate([f,np.column_stack([np.full(n,k),jj,j]),np.column_stack([np.full(n,k+1),last+j,last+jj])])
    return p.astype('f4'),f.astype('u4')
class Sweep:
    def __init__(self,points,radii,side=(1,0,0)):
        pts=np.array(points,float);rr=np.array(radii,float)
        if rr.ndim==1:rr=np.column_stack([rr,rr])
        t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))];self.length=t[-1];self.ts=t/t[-1]
        self.pc=PchipInterpolator(self.ts,pts,axis=0);self.rc=PchipInterpolator(self.ts,rr,axis=0);self.side=np.array(side,float)
    def eval(self,t):
        t=np.asarray(t,float);p=self.pc(t);r=np.maximum(self.rc(t),.002);d=unit(self.pc.derivative()(t))
        u=self.side-d*np.sum(d*self.side,axis=-1,keepdims=True)
        alt=np.array([0,1,0])-d*d[...,1,None];bad=np.linalg.norm(u,axis=-1)<.08
        u=np.where(bad[...,None],alt,u);u=unit(u);v=unit(np.cross(d,u))
        return p,r,d,u,v
    def skin(self,rows=64,angles=32,ripple=0):
        t=np.linspace(0,1,rows);p,r,d,u,v=self.eval(t);a=np.arange(angles)*2*np.pi/angles
        wav=1+ripple*(.50*np.sin(5*a[None,:]+t[:,None]*20)+.3*np.cos(9*a[None,:]-t[:,None]*25)+.2*np.sin(3*a[None,:]+t[:,None]*4))
        q=p[:,None,:]+wav[:,:,None]*(u[:,None,:]*r[:,0,None,None]*np.cos(a)[None,:,None]+v[:,None,:]*r[:,1,None,None]*np.sin(a)[None,:,None])
        pts,f=closed_strip(q)
        return pts,f,t,a
    def sample(self,t,angle):
        p,r,d,u,v=self.eval(t)
        out=unit(u*np.cos(angle)+v*np.sin(angle))
        tangent=unit(-u*np.sin(angle)+v*np.cos(angle))
        surf=p+u*r[0]*np.cos(angle)+v*r[1]*np.sin(angle)
        return surf,out,tangent,d,r
