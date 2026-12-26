"""Optional hair helper: broad traced locks over a filling, plus woven braids. Not a fifth geometry engine and not strand simulation.
Author space: Z up, front -Y, metres. Needs NumPy and SciPy; filling() also uses carve.py (VTK).
Order of work: volume -> locks -> braid -> filling -> gaps. Every function returns plain arrays.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def unit(a): return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def spow(a,e): return np.sign(a)*np.abs(a)**e


class HairVolume:
    """Outer shape of the hair, measured from the pictures row by row.
    rows: (z, x_left, x_right, y_front, y_back). Locks are laid on this shape."""
    def __init__(self,rows,power=2.25):
        r=np.array(sorted(rows),float)
        if r.ndim!=2 or r.shape[1]!=5 or len(r)<3 or not np.isfinite(r).all() or np.any(np.diff(r[:,0])<=0) or np.any(r[:,2]<=r[:,1]) or np.any(r[:,4]<=r[:,3]):
            raise ValueError("rows need increasing z, left<right and front<back")
        self.lo,self.hi=r[0,0],r[-1,0];self.power=power
        self.f=[PchipInterpolator(r[:,0],v) for v in ((r[:,1]+r[:,2])/2,(r[:,3]+r[:,4])/2,(r[:,2]-r[:,1])/2,(r[:,4]-r[:,3])/2)]
        self.scale=float(max((r[:,2]-r[:,1]).max(),(r[:,4]-r[:,3]).max()))/2
    def field(self,p):
        """below 0 inside, above 0 outside (relative, not metres)"""
        p=np.asarray(p,float);z=np.clip(p[...,2],self.lo,self.hi);cx,cy,a,b=(g(z) for g in self.f)
        v=((abs(p[...,0]-cx)/a)**self.power+(abs(p[...,1]-cy)/b)**self.power)**(1/self.power)-1
        return np.where((p[...,2]>self.hi)|(p[...,2]<self.lo),np.maximum(v,.02),v)
    def normal(self,p):
        e=self.scale*1e-3;g=np.stack([self.field(p+np.eye(3)[k]*e)-self.field(p-np.eye(3)[k]*e) for k in range(3)],-1)/(2*e)*self.scale
        g[...,2]=np.clip(g[...,2],-8,8);return unit(g)
    def hit(self,view,a,z):
        """3D point under a traced picture point. view front/back: a is world x. view left/right (her side): a is world y."""
        if view not in ('front','back','left','right'): raise ValueError("view: front, back, left or right")
        s=np.linspace(-3,3,4001)*self.scale;o=np.zeros((len(s),3));o[:,2]=z
        if view in ('front','back'): o[:,0]=a;o[:,1]=s if view=='front' else -s
        else: o[:,1]=a;o[:,0]=-s if view=='left' else s
        v=self.field(o);i=np.flatnonzero(v<0);return o[i[0]] if len(i) else o[np.argmin(v)]


def tube_mesh(rows,uv):
    """rows: M rings x N points. Repeats the last column so the texture has its own edge; closes both ends."""
    M,N=rows.shape[:2];P=np.concatenate([rows,rows[:,:1]],1);p=P.reshape(-1,3);n=N+1
    i,j=(q.ravel() for q in np.meshgrid(np.arange(M-1),np.arange(N),indexing='ij'));a=i*n+j;f=np.concatenate([np.c_[a,a+1,a+n+1],np.c_[a,a+n+1,a+n]])
    k=np.arange(N);e=(M-1)*n;m=len(p);p=np.vstack([p,rows[0].mean(0),rows[-1].mean(0)]);t=uv.reshape(-1,2);t=np.vstack([t,[.5,uv[0,0,1]],[.5,uv[-1,0,1]]])
    f=np.concatenate([f,np.c_[k+1,k,0*k+m],np.c_[e+k,e+k+1,0*k+m+1]]);x,y,z=(p-p.mean(0))[f].transpose(1,0,2)
    return p,(f if np.einsum('ij,ij',np.cross(x,y),z)>0 else f[:,::-1]),t


def _path(points,step):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<3 or not np.isfinite(p).all(): raise ValueError("need at least 3 finite 3D points")
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if np.any(np.diff(d)<=0): raise ValueError("repeated path points")
    t=np.linspace(0,d[-1],max(24,int(d[-1]/step)));c=CubicSpline(d,p,axis=0,bc_type='natural')(t);return gaussian_filter1d(c,4,axis=0,mode='nearest'),t


def lock(volume,points,width,profile=(.4,.7,.9,1,1,1,.9,.7,.3),depth=.55,lift=0.,flat_start=.3,ridges=5,ridge=.05,out=None,sides=48,step=.0022,texture_length=.12):
    """One broad lock lying on the volume.
    points: 3D path from the parting or hairline to the tip (use volume.hit). width: widest full width, metres.
    profile: width along the path, 0..1, spread evenly from start to tip. depth: thickness as a share of width.
    lift: metres above the volume; later, upper locks need more. flat_start: thin where the lock leaves the skin.
    Returns dict(p,f,uv,core). core feeds filling()."""
    if width<=0 or depth<=0: raise ValueError("positive width and depth required")
    c,t=_path(points,step);s=t/t[-1];nrm=volume.normal(c) if out is None else np.repeat([unit(np.asarray(out,float))],len(c),0)
    T=unit(np.gradient(c,axis=0));nrm=gaussian_filter1d(nrm,8,axis=0,mode='nearest');nrm=unit(nrm-T*(nrm*T).sum(1,keepdims=True));b=np.cross(T,nrm)
    w=width/2*gaussian_filter1d(np.interp(s,np.linspace(0,1,len(profile)),profile),max(1,len(c)/22),mode='nearest')
    # a wide lock on a tight bend folds over itself: never wider than the bend allows
    bend=np.abs((np.gradient(T,axis=0)*b).sum(1))/np.maximum(np.gradient(t),1e-9);w=np.minimum(w,.80/np.maximum(gaussian_filter1d(bend,3),1e-6));w=gaussian_filter1d(w,3,mode='nearest')
    end=np.sqrt(np.clip(1-(1-np.clip(s/.03,0,1))**2,.02,1))*np.sqrt(np.clip(1-(1-np.clip((1-s)/.04,0,1))**2,.02,1));q=np.clip(s/.32,0,1);w=w*end;e=w*depth*(flat_start+(1-flat_start)*q*q*(3-2*q))
    c=c+nrm*(lift-e*.5)[:,None];a=np.linspace(0,2*np.pi,sides,endpoint=False)-np.pi/2;ca,sa=np.cos(a),spow(np.sin(a),.9);g=1+ridge*np.cos(ridges*a+1.5*np.sin(3*s[:,None]))*np.clip(sa,0,1)
    R=c[:,None]+b[:,None]*(w[:,None]*g*ca)[...,None]+nrm[:,None]*(e[:,None]*g*sa)[...,None];u,v=np.meshgrid(np.linspace(0,1,sides+1),t/texture_length)
    p,f,uv=tube_mesh(R,np.stack([u,v],-1));i=slice(int(.05*len(t)),int(.95*len(t)),3);r=np.minimum(w,.022)[i]
    return dict(p=p,f=f,uv=uv,core=(c[i]-nrm[i]*(r-e[i]*.45)[:,None],r))


def mirror(k):
    """same lock on the other side (x -> -x)"""
    return dict(p=k['p']*[-1,1,1],f=k['f'][:,::-1],uv=k['uv']+[0,.37],core=(k['core'][0]*[-1,1,1],k['core'][1]))


def braid(centre,half_width,spacing=1.0,side=(1,0,0),phase=.6,ridges=5,ridge=.05,sides=48,step=.0016,texture_length=.12):
    """Three strands that really weave past each other.
    centre: 3D path from top to tie. half_width: braid half width at each centre point, metres.
    spacing: distance between neighbouring crossings on one side, as a share of the half width. 1.0 is a fat braid, 0.8 a tight one.
    Returns a list of 3 dicts like lock()."""
    p=np.asarray(centre,float);h=np.asarray(half_width,float)
    if h.shape!=(len(p),) or np.any(h<=0) or spacing<=0: raise ValueError("one positive half width per centre point")
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];t=np.linspace(0,d[-1],max(120,int(d[-1]/step)));c=PchipInterpolator(d,p)(t);H=PchipInterpolator(d,h)(t)
    T=unit(np.gradient(c,axis=0));S=np.asarray(side,float);S=unit(S-T*(T@S)[:,None]);O=np.cross(S,T);turn=phase+np.r_[0,np.cumsum(np.diff(t)/(3*spacing*H[:-1]))]*2*np.pi;res=[]
    for k in range(3):
        a=turn+k*2*np.pi/3;q=c+S*(.50*H*np.sin(a))[:,None]+O*(.27*H*np.sin(2*a))[:,None];tn=unit(np.gradient(q,axis=0));n=unit(O-tn*(O*tn).sum(1,keepdims=True));b=np.cross(tn,n)
        w=.52*H*np.clip(t/(.25*H[0]),.3,1);e=w*.82;g=np.linspace(0,2*np.pi,sides,endpoint=False)-np.pi/2;m=1+ridge*np.cos(ridges*g)
        R=q[:,None]+b[:,None]*(w[:,None]*m*np.cos(g))[...,None]+n[:,None]*(e[:,None]*m*np.sin(g))[...,None];l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))];u,v=np.meshgrid(np.linspace(0,1,sides+1),l/texture_length+k*.31)
        P,f,uv=tube_mesh(R,np.stack([u,v],-1));res.append(dict(p=P,f=f,uv=uv,core=(q[::4]-n[::4]*(w[::4]*.12)[:,None],w[::4]*.58)))
    return res


def tail(centre,radius,ridges=9,ridge=.04,sides=60,rows=70,texture_length=.12):
    """tuft below the tie; radius goes to almost 0 at the tip"""
    p=np.asarray(centre,float);r=np.asarray(radius,float);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];t=np.linspace(0,d[-1],rows);c=PchipInterpolator(d,p)(t);R=np.maximum(PchipInterpolator(d,r)(t),2e-4)
    T=unit(np.gradient(c,axis=0));S=np.array([1.,0,0]);S=unit(S-T*(T@S)[:,None]);O=np.cross(S,T);a=np.linspace(0,2*np.pi,sides,endpoint=False)-np.pi/2;m=1+ridge*np.cos(ridges*a);G=c[:,None]+S[:,None]*(R[:,None]*m*np.cos(a))[...,None]+O[:,None]*(R[:,None]*m*np.sin(a))[...,None]
    u,v=np.meshgrid(np.linspace(0,1,sides+1),t/texture_length);P,f,uv=tube_mesh(G,np.stack([u,v],-1));return dict(p=P,f=f,uv=uv,core=(c,R*.8))


def tie(centre,axis,radius,rings=3,thickness=.0055,sides=56):
    """hair tie: a few stacked rings around a braid"""
    ax=unit(np.asarray(axis,float));S=unit(np.cross(ax,[0,1.,0]) if abs(ax[1])<.9 else np.cross(ax,[1.,0,0]));O=np.cross(ax,S);res=[]
    a=np.linspace(0,2*np.pi,sides,endpoint=False);b=np.linspace(0,2*np.pi,14,endpoint=False);D=np.cos(a)[:,None]*S+np.sin(a)[:,None]*O
    for k in range(rings):
        c=np.asarray(centre,float)+ax*(k-(rings-1)/2)*thickness*.95;R=c+D[:,None]*(radius+np.cos(b)*thickness/2)[None,:,None]+ax*(np.sin(b)*thickness/2)[None,:,None]
        i,j=(q.ravel() for q in np.meshgrid(np.arange(sides),np.arange(14),indexing='ij'));g=lambda i,j:(i%sides)*14+j%14;f=np.concatenate([np.c_[g(i,j),g(i,j+1),g(i+1,j+1)],np.c_[g(i,j),g(i+1,j+1),g(i+1,j)]]);p=R.reshape(-1,3);x,y,z=(p-p.mean(0))[f].transpose(1,0,2)
        res.append((p,f if np.einsum('ij,ij',np.cross(x,y),z)>0 else f[:,::-1]))
    return res


def filling(pieces,scalp,keep,bounds,step=.0024,join=.008):
    """Closed mass under the locks, grown from the locks themselves, so no skin or daylight shows between them.
    pieces: dicts from lock() and braid(). scalp(x,y,z): positive inside a thin layer over the skull.
    keep(x,y,z): positive where hair is allowed; cut away the face and the neck here.
    bounds: ((x0,x1),(y0,y1),(z0,z1)); the box may cut through a braid, the cut is closed flat."""
    import carve
    axes,xyz=carve.grid(bounds,step);C=np.concatenate([k['core'][0] for k in pieces]);W=np.concatenate([k['core'][1] for k in pieces]);G=np.stack(np.broadcast_arrays(*xyz),-1).reshape(-1,3);f=np.full(len(G),-1.)
    for lo,hi in ((0,.008),(.008,.014),(.014,9)):   # groups of similar size, because the nearest centre is not always the thickest lock
        q=(W>=lo)&(W<hi)
        if q.any(): d,i=cKDTree(C[q]).query(G,k=4,distance_upper_bound=.05);f=np.maximum(f,np.where(np.isfinite(d),np.r_[W[q],0][i]-d,-1.).max(1))
    shape=tuple(len(a) for a in axes[::-1]);s=carve.smooth_union(np.broadcast_to(scalp(*xyz),shape),f.reshape(shape),join);s=np.minimum(s,np.broadcast_to(keep(*xyz),shape)).copy()
    for i in range(3):                                  # close it where the box cuts through, for example at the nape
        for q in (0,1,2,-1,-2,-3): np.moveaxis(s,i,0)[q]=np.minimum(np.moveaxis(s,i,0)[q],-step)
    p,t,info=carve.carve(s,[],axes,smooth=1.);x,y,z=(p-p.mean(0))[t].transpose(1,0,2)
    return p,(t if np.einsum('ij,ij',np.cross(x,y),z)>0 else t[:,::-1]),info


def gaps(volume,pieces,keep,reach=.007,count=6000):
    """Looks outward from the middle of the head in all directions and finds those with no lock in the way.
    Returns (share uncovered, [(centre point, number of directions)] for the largest holes). Aim for about 2% or less.
    It finds missing hair, not flat or badly placed locks: still look at the back and the top."""
    k=np.arange(count)+.5;u=1-2*k/count;g=np.pi*(1+5**.5)*k;D=np.stack([np.sqrt(1-u*u)*np.cos(g),np.sqrt(1-u*u)*np.sin(g),u],1);zc=(volume.lo+volume.hi)/2;o=np.array([float(volume.f[0](zc)),float(volume.f[1](zc)),zc]);s=np.linspace(0,2.5,500)*volume.scale
    P=o+D[:,None]*s[None,:,None];n=np.clip((volume.field(P)<0).cumprod(1).sum(1)-1,0,499);p=P[np.arange(count),n];ok=(np.asarray(keep(p[:,0],p[:,1],p[:,2]))>0)&(p[:,2]>volume.lo+.004);p=p[ok]
    if not len(p): raise ValueError("keep() leaves no hair area to test")
    q=np.concatenate([k['p'] for k in pieces])-o;d,_=cKDTree(unit(q)).query(D[ok]);bad=p[d*np.linalg.norm(p-o,axis=1)>reach];share=len(bad)/len(p);holes=[]
    while len(bad) and len(holes)<8:
        t=cKDTree(bad);m=[len(x) for x in t.query_ball_point(bad,.02)];i=int(np.argmax(m));j=t.query_ball_point(bad[i],.02);holes.append((bad[j].mean(0).round(3).tolist(),len(j)));bad=np.delete(bad,j,0)
    return share,holes


def strand_image(base=(178,170,165),streak=.06,dark=.5,width=512,height=1024,seed=5):
    """Repeating strand texture. u goes round the lock (0.5 is the outside), v runs along it. Keep streak low: it must look almost too weak."""
    from scipy.ndimage import gaussian_filter
    r=np.random.default_rng(seed);n=np.zeros((height,width))
    for s,k in ((1.,.7),(2.4,.9),(6,.8)): l=gaussian_filter(r.standard_normal((height,width)),(height/6,s),mode='wrap');n+=k*l/l.std()
    n/=n.std();o=np.sin(np.pi*(np.arange(width)+.5)/width);q=np.clip((o-.35)/.6,0,1);return np.clip(np.array(base,float)*((dark+(1-dark)*q*q*(3-2*q))[None]*(1+streak*n))[...,None],0,255).astype('u1')


def vertex_colors(uv,image):
    """same texture as one color per point, for parts.py, which cannot store pictures (streaks get softer)"""
    H,W=image.shape[:2];return image[(np.floor(uv[:,1]*H).astype(int))%H,np.clip((uv[:,0]*W).astype(int),0,W-1)].astype('f4')


def selftest(out=None):
    v=HairVolume([(1.36,-.10,.10,.00,.10),(1.42,-.125,.125,-.05,.125),(1.50,-.125,.125,-.10,.125),(1.56,-.10,.10,-.09,.10),(1.60,-.045,.045,-.03,.05)])
    H=lambda *q:v.hit(*q);skull=lambda x,y,z:(1-np.sqrt((x/.105)**2+((y-.005)/.112)**2+((z-1.47)/.125)**2))*.105
    keep=lambda x,y,z:np.maximum(y+.035,z-1.545)
    one=[[(.012,-.080,1.555),H('front',.022,1.588),(.028,.0,1.60),H('back',.034,1.565),H('back',.030,1.50),H('back',.012,1.42)],[(.028,-.084,1.55),H('front',.055,1.575),H('left',.0,1.57),H('back',.075,1.53),H('back',.05,1.47),H('back',.016,1.41)],
         [(.044,-.086,1.545),H('front',.088,1.55),H('left',-.01,1.53),H('left',.06,1.49),H('back',.07,1.45),H('back',.02,1.40)],[(.058,-.082,1.535),H('left',-.060,1.505),H('left',.0,1.465),H('left',.06,1.43),H('back',.06,1.40),H('back',.02,1.385)]]
    L=[lock(v,q,.085,lift=.002*i) for i,q in enumerate(one)];L+=[mirror(k) for k in L];z=np.linspace(1.42,1.12,7);c=np.c_[0*z,.115+.02*np.linspace(0,1,7),z];B=braid(c,np.linspace(.044,.019,7));A=L+B
    for k in A:
        e=np.sort(np.vstack([k['f'][:,[0,1]],k['f'][:,[1,2]],k['f'][:,[2,0]]]),1);assert np.isfinite(k['p']).all() and np.isfinite(k['uv']).all() and k['f'].max()<len(k['p'])
        _,i=np.unique(np.round(k['p'],7),axis=0,return_inverse=True);e=np.sort(i.ravel()[e],1);e=e[e[:,0]!=e[:,1]];assert np.unique(e,axis=0,return_counts=True)[1].min()>=2,"open edge"
    x=[np.sign(k['core'][0][:,0]) for k in B];assert all((np.diff(q)!=0).sum()>=2 for q in x),"strands must cross the middle"
    share,holes=gaps(v,L,keep);bare,_=gaps(v,L[:1],keep);assert bare>share
    msg=f'hair locks: closed meshes, weaving braid, gap finder ({100*share:.0f}% uncovered, {100*bare:.0f}% with one lock) passed'
    try: p,f,info=filling(A,skull,keep,((-.17,.17),(-.16,.18),(1.08,1.64)),.004)
    except ImportError: print(msg+'; filling skipped (no VTK)');return
    assert info['boundary_edges']==0 and len(f)>1000;print(msg+'; filling closed')
    if out:
        import parts;parts.reset();im=strand_image();parts.grp('Head');parts.ellipsoid((0,.005,1.47),(.10,.107,.12),(202,139,101));parts.grp('Hair filling');parts.add(p,f,(100,94,91))
        for i,k in enumerate(A):parts.grp(f'Hair {i+1}');parts.add(k['p'],k['f'],vertex_colors(k['uv'],im))
        parts.grp('Hair tie');[parts.add(a,b,(92,54,40)) for a,b in tie(c[-1],c[-1]-c[-2],.012)];t=np.array([0,.02,.05,.08]);parts.grp('Hair tail');k=tail(c[-1]+np.c_[0*t,0*t,-t],[.010,.017,.013,.0004]);parts.add(k['p'],k['f'],vertex_colors(k['uv'],im));print(parts.export(out)['triangles'],'triangles ->',out)


if __name__=='__main__':
    import sys;selftest(sys.argv[1] if len(sys.argv)>1 else None)
