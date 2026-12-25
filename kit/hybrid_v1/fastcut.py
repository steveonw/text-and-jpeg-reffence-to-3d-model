"""FastCut 2.5D local geometry; original SDF carving is independent.
Coordinates in author Z-up, plane (x,z), thickness along y.
Layered profiles require system GEOS C API with constrained Delaunay triangulation (GEOS >= 3.10). Row shells do not require GEOS.
"""
import ctypes as ct
import numpy as np
from collections import defaultdict
import math

def row_shell(z, widths, field, nx):
    """Closed shell sampled directly from two single-valued surfaces over a row profile."""
    q=np.linspace(-1.,1.,nx)
    x=widths[:,None]*q[None,:]; zz=np.broadcast_to(z[:,None],x.shape)
    front,back,_=field(x,zz)
    assert np.min(back-front)>0
    lo=np.column_stack([x.ravel(),front.ravel(),zz.ravel()])
    hi=np.column_stack([x.ravel(),back.ravel(),zz.ravel()])
    N=len(lo); p=np.vstack([lo,hi]); nr=len(z)
    a=np.arange(N).reshape(nr,nx)[:-1,:-1].ravel()
    b=a+1;c=a+nx;d=c+1
    tf=np.vstack([np.column_stack([a,b,d]),np.column_stack([a,d,c])])
    # front faces -y (CCW in x,z); back +y
    f=[tf,tf[:,::-1]+N]
    # perimeter CCW in x,z; for side opposite direction along front perimeter
    path=np.r_[np.arange(nx), np.arange(1,nr)*nx+nx-1,
                 np.arange(N-2,N-nx-1,-1), np.arange(nr-2,0,-1)*nx]
    j=np.roll(path,-1); f.extend([np.column_stack([j,path,path+N]),np.column_stack([j,path+N,j+N])])
    return p.astype('f4'),np.concatenate(f).astype('u4')

class GEOS:
    """Minimal owned-object wrapper for system GEOS C API; each operation returns an owned geometry."""
    def __init__(self):
        self.g=g=ct.CDLL('libgeos_c.so.1')
        P=ct.c_void_p; I=ct.c_int; D=ct.c_double; U=ct.c_uint
        def sig(name,ret,*args):
            f=getattr(g,name);f.restype=ret;f.argtypes=args;return f
        sig('initGEOS',None,P,P)(None,None)
        self.read=sig('GEOSGeomFromWKT',P,ct.c_char_p)
        self.destroy=sig('GEOSGeom_destroy',None,P)
        self.intersect=sig('GEOSIntersection',P,P,P)
        self.diff=sig('GEOSDifference',P,P,P)
        self.union=sig('GEOSUnion',P,P,P)
        self.triangulate=sig('GEOSConstrainedDelaunayTriangulation',P,P)
        self.num=sig('GEOSGetNumGeometries',I,P)
        self.elem=sig('GEOSGetGeometryN',P,P,I)
        self.ring=sig('GEOSGetExteriorRing',P,P)
        self.seq=sig('GEOSGeom_getCoordSeq',P,P)
        self.size=sig('GEOSCoordSeq_getSize',I,P,ct.POINTER(U))
        self.x=sig('GEOSCoordSeq_getX',I,P,U,ct.POINTER(D))
        self.y=sig('GEOSCoordSeq_getY',I,P,U,ct.POINTER(D))
        self.empty=sig('GEOSisEmpty',ct.c_byte,P)
        self.valid=sig('GEOSisValid',ct.c_byte,P)
        self.geomtype=sig('GEOSGeomTypeId',I,P)
        self.owned=[]
    def own(self,p):
        if not p:raise RuntimeError('GEOS failed')
        self.owned.append(p);return p
    def polygon(self,coords):
        pts=list(coords);pts.append(pts[0])
        p=self.own(self.read(('POLYGON (('+','.join(f'{x:.12g} {z:.12g}' for x,z in pts)+'))').encode()))
        if not self.valid(p):raise RuntimeError('Invalid profile')
        return p
    def multiunion(self,ps):
        r=ps[0]
        for p in ps[1:]:r=self.own(self.union(r,p))
        return r
    def sub(self,a,b):return self.own(self.diff(a,b))
    def inter(self,a,b):return self.own(self.intersect(a,b))
    def triangles(self,poly):
        if self.empty(poly):return []
        tr=self.own(self.triangulate(poly));out=[]
        for i in range(self.num(tr)):
            p=self.elem(tr,i);s=self.seq(self.ring(p));n=ct.c_uint()
            assert self.size(s,ct.byref(n)) and n.value==4
            t=[]
            for j in range(3):
                x=ct.c_double();z=ct.c_double()
                assert self.x(s,j,ct.byref(x)) and self.y(s,j,ct.byref(z))
                t.append((round(x.value,10),round(z.value,10)))
            a,b,c=np.array(t)
            if (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])<0:t=t[::-1]
            out.append(t)
        return out
    def close(self):
        for p in reversed(self.owned):self.destroy(p)
        self.owned.clear()

def rectangle(x0,x1,z0,z1):return [(x0,z0),(x1,z0),(x1,z1),(x0,z1)]
def circle(x,z,r,n=64):
    a=np.arange(n)*2*np.pi/n
    return list(zip(x+r*np.cos(a),z+r*np.sin(a)))

def layered_profiles(outer,cut_layers,bottom,top):
    """Cut planar regions at specified floor levels. None floor = through-cut.
    Build top and bottom from common constrained planar triangles, and side walls
    only across boundaries whose heights differ. First layer wins (deepest first).
    Cutters may overlap or reach the exterior. All local geometry is real closed surfaces.
    """
    g=GEOS()
    try:
        rem=g.polygon(outer); face=[]
        for shapes,level in cut_layers:
            pu=g.multiunion([g.polygon(a) for a in shapes])
            region=g.inter(rem,pu)
            if level is not None:face.extend((t,level) for t in g.triangles(region))
            rem=g.sub(rem,pu)
        face.extend((t,top) for t in g.triangles(rem))
    finally:g.close()
    # Most GEOS constrained triangulations already share their interface edges.
    # Try direct assembly first; only pay for full edge noding if needed.
    p,f=_assemble_profile_faces(face,bottom)
    e=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    c=np.unique(e[:,0].astype('i8')*len(p)+e[:,1],return_counts=True)[1]
    if (c==2).all():
        return p,f
    # Explicitly split any collinear edges at all planar vertices to prevent T-junctions.
    xy=np.array(sorted({v for t,l in face for v in t})); refined=[]
    for t,l in face:
        poly=[]
        for i,a in enumerate(t):
            a=np.array(a);b=np.array(t[(i+1)%3]);d=b-a;den=d@d
            v=xy-a;u=v@d/den
            dist=np.abs(v[:,0]*d[1]-v[:,1]*d[0])/np.sqrt(den)
            sel=np.where((u>=-1e-8)&(u<1-1e-8)&(dist<2e-9))[0]
            poly.extend(tuple(xy[j]) for j in sel[np.argsort(u[sel])])
        if len(poly)==3:refined.append((poly,l))
        else:
            c=tuple(np.round(np.mean(t,axis=0),10))
            refined.extend(([poly[i],poly[(i+1)%len(poly)],c],l) for i in range(len(poly)))
    return _assemble_profile_faces(refined,bottom)

def _assemble_profile_faces(refined,bottom):
    """Join common top/bottom triangle layout and depth discontinuity walls."""
    pts=[];idx={}; F=[]
    def v(a,h):
        x,z=a;k=(round(x,10),round(h,10),round(z,10))
        if k not in idx:idx[k]=len(pts);pts.append(k)
        return idx[k]
    edges=defaultdict(list);levels=defaultdict(set)
    for t,h in refined:
        F.append([v(a,bottom) for a in t]);F.append([v(a,h) for a in t[::-1]])
        for i,a in enumerate(t):
            b=t[(i+1)%3];levels[a].update((bottom,h));levels[b].update((bottom,h))
            edges[tuple(sorted((a,b)))].append((a,b,h))
    for e,adj in edges.items():
        if len(adj)>2:raise RuntimeError('Nonmanifold planar subdivision')
        a,b,h=max(adj,key=lambda x:x[2]);l=min(x[2] for x in adj) if len(adj)==2 else bottom
        if abs(h-l)<1e-10:continue
        # include any intermediate vertex levels at junctions of pocket walls
        ya=sorted({l,h}|{z for z in levels[a] if l<z<h})
        yb=sorted({l,h}|{z for z in levels[b] if l<z<h},reverse=True)
        poly=[v(a,y) for y in ya]+[v(b,y) for y in yb]
        if len(poly)==4:F.extend(([poly[0],poly[1],poly[2]],[poly[0],poly[2],poly[3]]))
        else:
            m=((a[0]+b[0])/2,(a[1]+b[1])/2);c=v(m,(l+h)/2)
            F.extend([poly[i],poly[(i+1)%len(poly)],c] for i in range(len(poly)))
    return np.asarray(pts,'f4'),np.asarray(F,'u4')
