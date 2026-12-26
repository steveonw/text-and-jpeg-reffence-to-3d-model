"""Optional shoulder/waist-supported geometric drape (not cloth dynamics).
Open angular sheet with radial thickness, using actual obstacle triangles.
Author local coordinates: Z up, -Y front, metres. Requires VTK only on this path.
"""
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter


class RadialSupport:
    def __init__(self,vertices,faces,center=(0,0)):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
        p=np.asarray(vertices,float);f=np.asarray(faces,np.int64);c=np.asarray(center,float)
        if p.ndim!=2 or p.shape[1]!=3 or not len(p) or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(p) or c.shape!=(2,) or not np.isfinite(p).all() or not np.isfinite(c).all():
            raise ValueError("finite obstacle vertices, valid triangle indices, and XY center required")
        self.vtk=vtk;self.center=c
        self.far=float(np.linalg.norm(p[:,:2]-c,axis=1).max()+.1)
        pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(np.ascontiguousarray(p),deep=True))
        poly=vtk.vtkPolyData();poly.SetPoints(pts)
        cells=vtk.vtkCellArray()
        cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*(len(f)+1),3,dtype='i8'),deep=True),numpy_to_vtkIdTypeArray(f.ravel(),deep=True))
        poly.SetPolys(cells)
        self.poly=poly;self.loc=vtk.vtkStaticCellLocator();self.loc.SetDataSet(poly);self.loc.BuildLocator()

    def query(self,theta,z):
        theta,z=np.broadcast_arrays(theta,z);out=np.zeros(theta.shape,float);vtk=self.vtk
        if not np.isfinite(theta).all() or not np.isfinite(z).all(): raise ValueError("nonfinite ray")
        for i,(a,h) in enumerate(zip(theta.ravel(),z.ravel())):
            ray=np.array([np.sin(a),-np.cos(a),0]);o=np.array([*self.center,h])
            t=vtk.mutable(0.);hit=[0.,0.,0.];pc=[0.,0.,0.];sub=vtk.mutable(0);cell=vtk.mutable(0)
            if self.loc.IntersectWithLine(tuple(o+ray*self.far),tuple(o),1e-7,t,hit,pc,sub,cell):
                out.flat[i]=np.linalg.norm(np.asarray(hit)[:2]-self.center)
        return out

    def clearance(self,points,tolerance=.0001):
        p=np.asarray(points,float);relative=p[:,:2]-self.center;r=np.linalg.norm(relative,axis=1)
        need=self.query(np.arctan2(relative[:,0],-relative[:,1]),p[:,2]);d=r-need
        return {'samples':len(d),'below_envelope':int((d < -tolerance).sum()),'min_radial_clearance_m':float(d.min()),'p05_radial_clearance_m':float(np.percentile(d,5))}


def panel_faces(nr,nc):
    i=(np.arange(nr-1)[:,None]*nc+np.arange(nc-1)[None,:]).ravel()
    return np.vstack([np.c_[i,i+nc,i+1],np.c_[i+1,i+nc,i+nc+1]])


def build_drape(support, theta,z,minimum_radius,clearance=.010,thickness=.0015,
                inward_relax=.006,fold_amplitude=.006,fold_count=12,
                smoothing=(1.2,1.6),passes=5):
    """Rows go from attachment/top to hem, columns angle from one open edge
    to the other. Supply the design's cut/hem through theta,z arrays, not a
    universal cape recipe. minimum_radius is the authored garment envelope floor.
    Return (vertices, triangles, UVs, outer_grid, inner_grid).
    No-hit rays use minimum_radius; a moving/branched or folded-through cloth
    topology is out of scope. Ensure one open angular interval (<2*pi) per row.
    """
    theta,z=np.asarray(theta,float),np.asarray(z,float)
    if theta.ndim!=2 or theta.shape!=z.shape or min(theta.shape)<3 or not np.isfinite(theta).all() or not np.isfinite(z).all():
        raise ValueError("same finite rows/columns for angle and height")
    minr=np.broadcast_to(minimum_radius,theta.shape).astype(float)
    clr=np.broadcast_to(clearance,theta.shape).astype(float)
    if np.any(np.diff(theta,axis=1)<=0) or np.any(theta[:,-1]-theta[:,0]>=2*np.pi) or np.any(np.diff(z,axis=0)>=0) or not np.isfinite(minr).all() or not np.isfinite(clr).all() or minr.min()<=0 or not 0<thickness<clr.min() or inward_relax<0 or fold_amplitude<0 or fold_count<0 or passes<0:
        raise ValueError("monotone open angles, descending rows, positive envelope and clearance > thickness required")
    nr,nc=theta.shape
    v=np.linspace(0,1,nr)[:,None]
    need=support.query(theta,z)
    # Neighborhood support, relax toward smooth cloth, preserve the measured support constraint.
    supported=maximum_filter(need,size=(3,5),mode='nearest')
    env=np.maximum.reduce([need,minr,gaussian_filter(supported,(1.35,2.),mode='nearest')])
    r=np.maximum(env,np.maximum.accumulate(env,axis=0)-inward_relax*v)+clr
    lower=np.maximum(need,minr)+clr
    for _ in range(passes):
        r=np.maximum(lower,gaussian_filter(r,smoothing,mode='nearest'))
    r+=fold_amplitude*v**1.5*(.5+.35*np.cos(fold_count*theta+.45*np.sin(3*theta)+.8*v)+.15*np.cos((2*fold_count+1)*theta-v))
    def rings(rad):
        return np.stack([support.center[0]+rad*np.sin(theta),support.center[1]-rad*np.cos(theta),z],-1)
    outer=rings(r);inner=rings(r-thickness);N=nr*nc;f=panel_faces(nr,nc)
    edge=np.r_[np.arange(nc),np.arange(1,nr)*nc+nc-1,np.arange(nc-2,-1,-1)+(nr-1)*nc,np.arange(nr-2,0,-1)*nc]
    nxt=np.roll(edge,-1)
    faces=np.vstack([f,f[:,::-1]+N,np.c_[edge,nxt,edge+N],np.c_[nxt,nxt+N,edge+N]])
    p=np.vstack([outer.reshape(-1,3),inner.reshape(-1,3)])
    # Global outward orientation; topology includes both sides and sealed edges.
    a,b,c=p[faces].transpose(1,0,2)
    vol=np.einsum('ij,ij->',np.cross(a,b),c)
    if vol<0:faces=faces[:,::-1]
    u,v=np.meshgrid(np.linspace(0,1,nc),np.linspace(0,1,nr));uv=np.c_[u.ravel(),v.ravel()]
    return p.astype('f4'),faces.astype('u4'),np.vstack([uv,uv]).astype('f4'),outer,inner


def check_drape(support,inner):
    nr,nc=inner.shape[:2];p=inner.reshape(-1,3)
    return support.clearance(np.vstack([p,p[panel_faces(nr,nc)].mean(axis=1)]))


def selftest():
    # Two split obstacle fixtures: capped ellipsoidal tunic and offset shoulders.
    from loft import build_loft,Profile
    P=[];F=[];n=0
    for center,zz,rr in [((0,0),[.1,.4,.6,.72],[.10,.15,.11,.035]),((.12,0),[.32,.48,.58,.62],[.035,.060,.065,.025]),((-.12,0),[.32,.48,.58,.62],[.035,.060,.065,.025])]:
        angles=np.linspace(0,2*np.pi,40,endpoint=False)
        radii=np.asarray(rr)[:,None]*(1-.15*np.sin(angles)**2)[None,:]
        p,f=build_loft(Profile(zz,np.tile(center,(len(zz),1)),radii),rows=35,n=48);P.append(p);F.append(f+n);n+=len(p)
    s=RadialSupport(np.vstack(P),np.vstack(F));u,v=np.meshgrid(np.linspace(0,1,101),np.linspace(0,1,45))
    a=.3+.5*v;theta=a+(2*np.pi-2*a)*u;hem=.34-.025*(.5-.5*np.cos(theta));z=.71+(hem-.71)*v
    p,f,uv,_,inner=build_drape(s,theta,z,.035,clearance=.016,fold_amplitude=.003)
    diag=check_drape(s,inner)
    assert diag['below_envelope']==0,diag
    edges=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1);_,counts=np.unique(edges,axis=0,return_counts=True)
    assert np.all(counts==2) and np.isfinite(p).all() and len(p)==len(uv)
    print('drape fixture: closed shell edges, finite UV and radial clearance',diag)


if __name__=='__main__':selftest()
