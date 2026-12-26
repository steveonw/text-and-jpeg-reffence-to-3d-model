"""One stock face that is shaped by numbers. Every face has the same mesh and the same UVs, so one skin picture or one expression fits all.
Units while shaping: head about 2 high, x = character's left positive, front -Y, Z up. Needs NumPy, SciPy, Pillow and textured.py."""
import numpy as np,functools
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay,cKDTree
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter,map_coordinates

EYE=(.40,.16,.19,.13);MOUTH=(0.,-.56,.30,.075)      # place and size of the openings on the flat map (radians from the front)
ZERO=dict(
 # head outline: half widths from top to bottom, then depths
 top=.70,forehead=.80,temple=.84,cheek=.82,jaw=.66,chin=.36,height=1.,low=1.,crown_round=.55,chin_round=.34,square=2.3,
 depth_front=.80,depth_back=.92,brow=.03,chin_out=.04,cheek_puff=.0,double_chin=0.,
 # eyes
 eye_x=.33,eye_z=.06,eye_r=.20,eye_tall=1.,eye_out=.05,eye_w=.86,upper=.62,lower=.50,eye_tilt=0.,lid_slant=0.,lid_flat=2.2,blink_left=0.,blink_right=0.,gaze_x=0.,gaze_z=0.,iris=.46,pupil=.5,lash=0.,bags=0.,
 # nose
 nose_z=-.26,nose_out=.22,nose_w=.085,nose_tip=.10,nose_wing=.065,nose_drop=0.,nose_bridge=.5,nose_hump=0.,
 # mouth
 mouth_z=-.54,mouth_w=.27,smile=0.,open_up=0.,open_down=0.,mouth_x=0.,lip_up=.045,lip_low=.06,lip_out=.03,teeth=1.,teeth_low=0.,tongue=1.,skew=0.,
 # brows, ears, neck, lines
 brow_z=.30,brow_len=.25,brow_thick=.045,brow_tilt=0.,brow_arch=.05,brow_in=0.,ear=.24,ear_z=-.04,ear_out=.5,neck=.34,folds=0.,frown=0.,wrinkles=0.)


# ---------------------------------------------------------------- the mesh, made once
def _polar(q,spec):
    """0 centre, 1 edge of the opening; and the angle"""
    x,z,a,b=spec;d=(q-[x,z])/[a,b];return np.hypot(*d.T),np.arctan2(d[:,1],d[:,0])
@functools.lru_cache(1)
def base():
    r=np.random.default_rng(3);P=[];kind=[];ring=[];ang=[]
    specs=[(EYE,1),((-EYE[0],)+EYE[1:],2),(MOUTH,3)];RH=[.8,.9,1.,1.07,1.15,1.25,1.37,1.52,1.7]
    M=[.7,.85,1.,1.18,1.4,1.65,1.95,2.3]
    for s,k in specs:
        for h in (M if k==3 else RH):
            n=112 if k==3 else 88;a=np.arange(n)*2*np.pi/n
            if k==2:a=np.pi-a
            # rings become rounder outwards
            g=max(h-1,0)*.09;P.append(np.c_[s[0]+(s[2]*min(h,1+(h-1)*.55)+0*g)*np.cos(a),s[1]+(s[3]*h+g*.4)*np.sin(a)]);kind+=[k]*n;ring+=[h]*n;ang+=list(np.arctan2(np.sin(a),np.cos(a)))
    P=np.vstack(P);nr=len(P)
    # free points: dense at nose, mouth and eyes, coarse at the back
    def space(q):
        f=np.hypot(*q.T);n=np.hypot(q[:,0]/.8,(q[:,1]+.16)/1.3);return np.clip(.0092+.030*np.maximum(n-.24,0)+.022*np.maximum(f-.9,0),.0092,.055)
    c=r.uniform(-2.95,2.95,(900000,2));c=c[np.hypot(*c.T)<2.95];c=c[c[:,0]>=0];c=c[r.random(len(c))<(.0092/space(c))**2*3.5]
    near=cKDTree(P);keep=[];cell={}
    inside=np.zeros(len(c),bool)
    for s,k in specs[::2]:
        h=1.7 if k==1 else 2.3;g=(h-1)*.09*.4;inside|=np.hypot((c[:,0]-s[0])/(s[2]*(1+(h-1)*.55)),(c[:,1]-s[1])/(s[3]*h+g))<1
    c=c[~inside];s0=space(c);c,s0=c[near.query(c)[0]>s0*.75],s0[near.query(c)[0]>s0*.75]
    for q,s in zip(c,s0):
        if 0<q[0]<s*.5:continue
        i,j=int(q[0]/.07),int((q[1]+3)/.07);ok=True
        for a in range(i-1,i+2):
            for b in range(j-1,j+2):
                for w in cell.get((a,b),()):
                    if (w[0]-q[0])**2+(w[1]-q[1])**2<s*s:ok=False;break
                if not ok:break
            if not ok:break
        if ok:cell.setdefault((i,j),[]).append(q);keep.append(q)
    k=np.array(keep);z=[];v=-2.95
    while v<2.95:
        if not -.56-.21<v<-.56+.21:z.append((0,v))
        v+=float(space(np.array([[0,v]]))[0])*.95
    a=np.arange(130)*2*np.pi/130;Q=np.vstack([P,z,k,k*[-1,1],np.c_[3.0*np.cos(a),3.0*np.sin(a)]]);T=Delaunay(Q).simplices;c=Q[T].mean(1)
    hole=np.zeros(len(T),bool)
    for s,kk in specs:
        h=.7 if kk==3 else .8;hole|=_polar(c,(s[0],s[1],s[2]*(1+(h-1)*(1. if h<1 else .55)),s[3]*h))[0]<.995
    # no sliver triangles along the outer rim
    T=T[~hole];A=Q[T];u,v=A[:,1]-A[:,0],A[:,2]-A[:,0];T=T[abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])>1e-9]
    nQ=len(Q);rim=np.arange(nQ-130,nQ);T=np.vstack([T,np.c_[rim,np.roll(rim,-1),np.full(130,nQ)]]);Q=np.vstack([Q,[[np.pi,0]]])
    f=np.hypot(*Q.T);u=Q/np.maximum(f,1e-9)[:,None];D=np.c_[np.sin(f)*u[:,0],-np.cos(f),np.sin(f)*u[:,1]];D[-1]=[0,1,0]
    a,b,c=D[T].transpose(1,0,2);T=np.where((np.einsum('ij,ij->i',np.cross(b-a,c-a),a)<0)[:,None],T[:,::-1],T)
    a,b,c=D[T].transpose(1,0,2);W=sp.lil_matrix((nQ+1,nQ+1)).tocsr();I=[];J=[];V=[]
    for i,j,k in ((0,1,2),(1,2,0),(2,0,1)):
        e,g=D[T[:,i]]-D[T[:,k]],D[T[:,j]]-D[T[:,k]];ct=np.einsum('ij,ij->i',e,g)/np.maximum(np.linalg.norm(np.cross(e,g),axis=1),1e-12);ct=np.clip(ct,.05,4)/2;I+=[T[:,i],T[:,j]];J+=[T[:,j],T[:,i]];V+=[ct,ct]
    W=sp.csr_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),shape=(nQ+1,nQ+1));L=sp.diags(1/np.asarray(W.sum(1)).ravel())@W
    kind=np.r_[kind,np.zeros(nQ+1-nr)].astype(int);ring=np.r_[ring,np.zeros(nQ+1-nr)];ang=np.r_[ang,np.zeros(nQ+1-nr)]
    fix=((kind>0)&(kind<3)&(ring<=1.))|((kind==3)&(ring<=1.401))
    area=np.zeros(nQ+1);ar=np.linalg.norm(np.cross(b-a,c-a),axis=1)/6;[np.add.at(area,T[:,i],ar) for i in range(3)]
    Bi=sp.identity(nQ+1)-L;S=Bi.T@sp.diags(1/np.maximum(area,1e-9))@Bi*1e-4+sp.diags(area)*2e-3
    S=S.tocsr();fr=np.flatnonzero(~fix);fx=np.flatnonzero(fix);lu=splu(S[fr][:,fr].tocsc())
    return dict(q=Q,d=D,f=T,L=L,kind=kind,ring=ring,ang=ang,fix=fix,fr=fr,fx=fx,lu=lu,C=S[fr][:,fx])


# ---------------------------------------------------------------- shape fields (negative inside)
def _ell(p,c,r):
    r=np.asarray(r,float);k=(p-c)/r;a=np.linalg.norm(k,axis=1);b=np.linalg.norm(k/r,axis=1);return a*(a-1)/np.maximum(b,1e-9)
def _cone(p,a,b,ra,rb):
    a,b=np.asarray(a,float),np.asarray(b,float);v=b-a;t=((p-a)@v/(v@v)).clip(0,1);return np.linalg.norm(p-a-t[:,None]*v,axis=1)-(ra+(rb-ra)*t)
def _join(a,b,k):
    h=np.maximum(k-abs(a-b),0)/k;return np.minimum(a,b)-h*h*k/4


class Skull:
    """head outline from rows of widths and depths, stored as distance from the centre in every direction"""
    def __init__(s,P):
        jaw=P['open_down']*.75;s.top=P['height'];s.bot=-(P['low']+jaw);z0=np.array([1,.78,.45,.12,-.18,-.55,-.86,-1.]);z=np.where(z0>0,z0*s.top,z0*-s.bot)
        w=PchipInterpolator(z[::-1],np.array([P['top']*.9,P['top'],P['forehead'],P['temple'],P['cheek'],P['jaw'],P['chin'],P['chin']*.85])[::-1]);F=P['depth_front']
        f=PchipInterpolator(z[::-1],np.array([F*.80,F*.90,F*.99,F,F*.98,F*.96,F*.93,F*.86])[::-1]);b=PchipInterpolator(z[::-1],np.array([.8,.92,1,1,.92,.5,.18,.08])[::-1]*P['depth_back'])
        e=P['square'];na,ne=180,121;az=np.arange(na)*2*np.pi/na;el=np.linspace(-np.pi/2,np.pi/2,ne);A,E=np.meshgrid(az,el);d=np.stack([np.sin(A)*np.cos(E),-np.cos(A)*np.cos(E),np.sin(E)],-1).reshape(-1,3);lo=np.zeros(len(d));hi=np.full(len(d),4.)
        for _ in range(24):
            m=(lo+hi)/2;p=d*m[:,None];q=p[:,2].clip(s.bot,s.top);cr=P['crown_round']*(s.top-s.bot)/2;cb=P['chin_round']*(s.top-s.bot)/2
            cap=np.sqrt(np.maximum(1-((q-(s.top-cr))/cr).clip(0)**2,0))*np.sqrt(np.maximum(1-(((s.bot+cb)-q)/cb).clip(0)**2,0));cap=np.maximum(cap,1e-6)
            g=(abs(p[:,0])/(w(q)*cap))**e+(abs(p[:,1])/(np.where(p[:,1]<0,f(q),b(q))*cap))**e;ins=(g<1)&(p[:,2]<s.top)&(p[:,2]>s.bot);lo=np.where(ins,m,lo);hi=np.where(ins,hi,m)
        R=lo.reshape(ne,na);pad=np.vstack([np.roll(R[1:20][::-1],na//2,1),R,np.roll(R[-20:-1][::-1],na//2,1)]);R=gaussian_filter(pad,(2.,2.),mode=('nearest','wrap'));R[:20]=R[:20];s.R=np.hstack([R[:,-6:],R,R[:,:7]]);s.na,s.ne=na,ne
    def r(s,d):
        a=np.arctan2(d[:,0],-d[:,1])%(2*np.pi);e=np.arcsin(d[:,2].clip(-1,1));return map_coordinates(s.R,[(e/np.pi+.5)*(s.ne-1)+19,a/(2*np.pi)*s.na+6],order=1)
    def sdf(s,p):
        l=np.maximum(np.linalg.norm(p,axis=1),1e-9);return (l-s.r(p/l[:,None]))*.93
    def front(s,x,z):
        x,z=np.broadcast_arrays(np.atleast_1d(np.asarray(x,float)),np.atleast_1d(np.asarray(z,float)));lo=np.zeros(len(x));hi=np.full(len(x),2.5)
        for _ in range(26):
            m=(lo+hi)/2;i=s.sdf(np.c_[x,-m,z])<0;lo=np.where(i,m,lo);hi=np.where(i,hi,m)
        return -lo


class Face:
    def __init__(s,**k):
        bad=set(k)-set(ZERO)
        if bad: raise ValueError(f'unknown sliders: {sorted(bad)}')
        s.P=P=dict(ZERO,**k);B=s.B=base();s.skull=S=Skull(P);jaw=P['open_down']*.18
        # eyes
        s.eyes=[]
        for g in (1,-1):
            r=P['eye_r'];c=np.array([g*P['eye_x'],0,P['eye_z']]);c[1]=S.front(c[0],c[2])[0]+r-P['eye_out'];s.eyes.append((c,np.array([r,r,r*P['eye_tall']])))
        # the two openings and the lips are placed exactly; everything else follows smoothly
        T=np.zeros((len(B['q']),2));K,R,A=B['kind'],B['ring'],B['ang']
        for i,g in ((1,1),(2,-1)):
            m=(K==i)&(R<=1.);a=A[m];cx=np.cos(a)*g;x=np.cos(a);T[m]=s.lid(x,np.sin(a),g)*np.interp(R[m],[.8,.9,1],[.965,.985,1])[:,None]+s.eyes[i-1][0][[0,2]]
        m=(K==3)&(R<=1.401);T[m]=s.lip(np.cos(A[m]),np.sin(A[m]),R[m]);s.T=T
        fx=B['fx'];t=T[fx];y=S.front(t[:,0],t[:,1]);p=np.c_[t[:,0],y,t[:,1]];d=p/np.linalg.norm(p,axis=1,keepdims=True);D=B['d'];U=np.zeros_like(D);U[fx]=d-D[fx];U[B['fr']]=B['lu'].solve(-(B['C']@U[fx]));d=D+U;d/=np.linalg.norm(d,axis=1,keepdims=True)
        p=d*S.r(d)[:,None];n=12;eye=(K>0)&(K<3)&(R<=1.);mo=(K==3)&(R<=1.401);free=~(eye|mo)
        for i in range(n+6):
            t=min((i+1)/n,1)
            for _ in range(2):
                f,g=s.grad(p,t);p=p-np.where(free[:,None],(f.clip(-.05,.05)/np.maximum((g*g).sum(1),.2))[:,None]*g,0)
                i2=mo;p[i2,1]-=(f[i2]/np.where(abs(g[i2,1])>.3,g[i2,1],-1)).clip(-.05,.05)
            q=B['L']@p-p;f,g=s.grad(p,t);g/=np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-9);q-=(q*g).sum(1)[:,None]*g;p=p+np.where(free[:,None],.6*q,0)
        f,g=s.grad(p,1.);p=p-np.where(free[:,None],f[:,None]*g,0)
        # lid edges sit on the eyeball
        for i,(c,r) in enumerate(s.eyes):
            m=(K==i+1)&(R<=1.);h=np.interp(R[m],[.8,.9,1],[-.004,.010,.022]);x=(T[m]-c[[0,2]])/(r[[0,2]]+h[:,None]);y=np.sqrt(np.maximum(1-(x*x).sum(1),0));p[m]=np.c_[T[m][:,0],c[1]-y*(r[1]+h),T[m][:,1]]
        s.raw=p.copy();s.p=s.detail(p)
    def lid(s,x,v,g):
        """x runs from -1 to 1 across the eye, v>0 is the upper lid, g=1 for the left eye"""
        P=s.P;r=P['eye_r'];w=r*P['eye_w']
        up=np.maximum(1-abs(x)**P['lid_flat'],0)*P['upper']*r*P['eye_tall'];lo=np.maximum(1-abs(x)**2.2,0)*P['lower']*r*P['eye_tall'];X=x*w;bl=P['blink_left' if g>0 else 'blink_right'];up=up+(-lo-up)*bl
        o=x*g;z=np.where(v>=0,up*(1-P['lid_slant']*o*(1-bl)),-lo)+P['eye_tilt']*o*r;return np.c_[X,z]
    def lip(s,x,v,R):
        P=s.P;w=P['mouth_w'];c=np.maximum(1-x*x,0);mid=P['mouth_z']+P['smile']*(x*x-.35)+P['skew']*x;sh=c**.55
        up=np.where(v>=0,1,-1);X=P['mouth_x']+x*w;edge=np.where(up>0,P['open_up']*sh+.002*sh,-P['open_down']*sh-.002*sh);bow=1-.28*np.exp(-(x/.16)**2);th=np.where(up>0,P['lip_up']*c**.6*bow,-P['lip_low']*c**.6)
        k=((R-1)/.4).clip(0);X=X*1.+np.sign(x)*abs(x)**6*.035*k;z=mid+edge+th*k;m=R<1;z=np.where(m,mid+edge*np.interp(R,[.7,1],[1.05,1]),z);return np.c_[X,z]
    def prims(s,t):
        P=s.P;S=s.skull;x0=P['mouth_x'];tz=P['nose_z'];bz=P['eye_z']+.10;y0=S.front(0,tz)[0];yb=S.front(0,bz)[0];o=P['nose_out']*t;tip=np.array([0,y0-o+P['nose_tip']*.75,tz-P['nose_drop']*t]);b0=np.array([0,yb+.06-.05*P['nose_bridge']*t,bz]);w=P['nose_w']
        mid=(tip+b0)/2+[0,-P['nose_hump']*t,0];L=[]
        L+=[(lambda p:_join(_cone(p,b0,mid,w*.62,w*.8),_cone(p,mid,tip,w*.8,P['nose_tip']*.9),.05),.13),(lambda p:_ell(p,tip,[P['nose_tip']]*3),.07)]
        q=np.array([P['nose_tip']*.62+P['nose_wing']*.45,y0-o*.32,tz-P['nose_drop']*t*.45-.01])
        for g in (1,-1):
            L.append((lambda p,c=q*[g,1,1]:_ell(p,c,np.array([.9,1.25,.85])*P['nose_wing']*max(t,.2)),.05))
        for c,r in s.eyes:L.append((lambda p,c=c,r=r:_ell(p,c+[0,(1-t)*.12,0],r+.022),.06))
        bz=P['brow_z']+P['eye_z'];
        for g in (1,-1):
            a=[g*.10,S.front(.1,bz)[0]+.11-P['brow']*t,bz-.02];b=[g*(P['eye_x']+.18),S.front(P['eye_x']+.18,bz)[0]+.12-P['brow']*t,bz-.03];L.append((lambda p,a=a,b=b:_cone(p,a,b,.10,.08),.12))
            cz=P['mouth_z']*.55+P['smile']*.5;cx=.56*P['cheek'];k=P['cheek_puff']+max(P['smile'],0)*.35;L.append((lambda p,c=[g*cx*.92,S.front(cx*.8,cz)[0]+.36-k*t*1.05,cz]:_ell(p,c,[.26,.24,.23]),.18))
        cz=S.bot+.20;L.append((lambda p:_ell(p,[0,S.front(0,cz)[0]+.17-P['chin_out']*t,cz],[min(.20,P['chin']*.75+.03),.18,.16]),.13))
        L.append((lambda p:_ell(p,[x0,S.front(0,P['mouth_z'])[0]+.17-.035*t,P['mouth_z']],[P['mouth_w']*1.1,.18,.20+P['open_down']*.6]),.15))
        if P['double_chin']>0:L.append((lambda p:_ell(p,[0,-.16,S.bot+.24-.20*P['double_chin']*t],[P['jaw']*.80,P['depth_front']*.66,.24]),.16))
        return L
    def field(s,p,t=1.):
        if getattr(s,'_t',None)!=t:s._t=t;s._L=s.prims(t)
        d=s.skull.sdf(p)
        for f,k in s._L:d=_join(d,f(p),k)
        return d
    def grad(s,p,t):
        h=2e-3;f=s.field(p,t);return f,np.stack([(s.field(p+e,t)-s.field(p-e,t))/(2*h) for e in np.eye(3)*h],1)
    def normals(s,p):
        f=s.B['f'];a,b,c=p[f].transpose(1,0,2);n=np.zeros_like(p);q=np.cross(b-a,c-a);[np.add.at(n,f[:,i],q) for i in range(3)];return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    def detail(s,p):
        """lips, creases and lines: small moves along the surface direction"""
        P,B=s.P,s.B;K,R,A=B['kind'],B['ring'],B['ang'];n=s.normals(p);h=np.zeros(len(p));m=(K==3)&(R>=1);e=np.interp(R[m],[1,1.18,1.4,1.65,1.95],[.35,1,.12,-.10,0]);side=np.maximum(1-np.cos(A[m])**2,0)**.35;h[m]=P['lip_out']*e*side
        for i in (1,2):
            m=(K==i)&(R>1);u=np.sin(A[m]);h[m]+=-.012*np.exp(-((R[m]-1.42)/.10)**2)*u.clip(0)+P['bags']*.05*np.exp(-((R[m]-1.45)/.12)**2)*(-u).clip(0)-P['bags']*.05*np.exp(-((R[m]-1.68)/.08)**2)*(-u).clip(0)
        xz=p[:,[0,2]];fr=p[:,1]<-.05
        def groove(pts,w,d):
            q=np.array(pts,float);t=np.linspace(0,1,60);q=np.c_[PchipInterpolator(np.linspace(0,1,len(q)),q[:,0])(t),PchipInterpolator(np.linspace(0,1,len(q)),q[:,1])(t)];l,i=cKDTree(q).query(xz);f=np.sin(np.pi*(t[i]*.9+.05))**.7;return -d*f*np.exp(-(l/w)**2)*fr
        fo=P['folds']+max(P['smile'],0)*2.2
        if fo>0:
            for g in (1,-1):h+=groove([(g*(P['nose_tip']+P['nose_wing']*1.1),P['nose_z']+.03),(g*(P['mouth_w']*.85+.05),P['mouth_z']+.14),(g*(P['mouth_w']+.09),P['mouth_z']-.03+P['smile']*.5)],.022,.030*min(fo,1.3))
        if P['frown']>0:
            for g in (1,-1):h+=groove([(g*.045,P['eye_z']+.12),(g*.055,P['eye_z']+.36)],.02,.03*P['frown'])
        if P['wrinkles']>0:
            for z in (.50,.61,.72):h+=groove([(-.36,z-.02),(-.12,z+.02),(.12,z+.01),(.36,z-.02)],.018,.018*P['wrinkles'])
        q=p+n*h[:,None];m=(K==3)&(R<1);q[m,1]+=np.interp(R[m],[.7,.85,1],[.10,.035,0]);return q
    def on(s,x,z,lift=0.):
        """points on the finished surface seen from the front"""
        x,z=np.asarray(x,float),np.asarray(z,float);lo=np.full(len(x),-2.2);y=lo.copy()
        for _ in range(60):y=y+np.maximum(s.field(np.c_[x,y,z]),0)*.8
        q=np.c_[x,y,z];_,g=s.grad(q,1.);return q+g/np.linalg.norm(g,axis=1,keepdims=True)*lift,g/np.linalg.norm(g,axis=1,keepdims=True)


# ---------------------------------------------------------------- skin picture (painted once on the flat map, fits every face)
def flat_uv(q):
    f=np.hypot(*q.T);k=f/(f+1.2)/(np.pi/(np.pi+1.2))*.49;return np.c_[.5+q[:,0]/np.maximum(f,1e-9)*k,.5-q[:,1]/np.maximum(f,1e-9)*k]
@functools.lru_cache(2)
def _map(n):
    y,x=np.mgrid[0:n,0:n];a=(x+.5)/n-.5;b=.5-(y+.5)/n;k=np.hypot(a,b)/.49*(np.pi/(np.pi+1.2));f=1.2*k/np.maximum(1-k,.05);u=np.maximum(np.hypot(a,b),1e-9);q=np.stack([a/u*f,b/u*f],-1).astype('f4');return q
def _open(q,spec,big):
    """ring number on the flat map, matching base()"""
    x,z,a,b=spec;d=q-np.array([x,z],'f4');h=np.full(d.shape[:-1],1.,'f4')
    for _ in range(12):
        A=a*np.where(h<1,h,1+(h-1)*.55);C=b*h+np.maximum(h-1,0)*.09*.4;h=h*np.sqrt((d[...,0]/np.maximum(A,1e-3))**2+(d[...,1]/np.maximum(C,1e-3))**2).clip(.6,1.6)
    return h
def skin(color,lips=None,blush=.25,freckles=0,stubble=0.,nose_red=.2,shadow=None,scalp=None,age=0.,n=2048,seed=1):
    r=np.random.default_rng(seed);q=_map(n);x,z=q[...,0],q[...,1];g=lambda cx,cz,a,b:np.exp(-((x-cx)/a)**2-((z-cz)/b)**2);im=np.empty((n,n,3),'f4');im[:]=color
    def mix(c,k):
        nonlocal im;im+=(np.asarray(c,'f4')-im)*np.clip(k,0,1)[...,None]
    c=np.array(color,float);red=c*[1.02,.62,.56];dark=c*[.62,.50,.46];noise=gaussian_filter(r.standard_normal((n//4,n//4)).astype('f4'),6);noise=np.kron(noise/noise.std(),np.ones((4,4),'f4'));im*=(1+.012*noise)[...,None]
    mix(red,blush*(g(.55,-.26,.26,.20)+g(-.55,-.26,.26,.20)));mix(red,nose_red*g(0,-.27,.16,.13));e=np.minimum(_open(q,EYE,0),_open(q,(-EYE[0],)+EYE[1:],0));m=_open(q,MOUTH,1);mix(dark,.30*np.exp(-((e-1.0)/.10)**2)+.16*np.exp(-((e-1.42)/.07)**2)*(z>EYE[1]))
    if shadow is not None:mix(shadow,.75*np.clip((1.55-e)/.2,0,1)*(z>EYE[1]-.02))
    if age>0:mix(dark,age*.35*np.exp(-((e-1.62)/.12)**2)*(z<EYE[1]))
    mix(dark,.10*g(0,-1.12,.5,.10))
    if freckles:
        k=np.zeros((n,n),'f4');P=np.c_[r.normal(0,.42,freckles),r.normal(-.20,.14,freckles)];u=flat_uv(P)*n
        for (a,b),w in zip(u,r.uniform(.45,1,freckles)):
            i,j=int(b),int(a);R=int(n/2048*(5+6*w))+1;yy,xx=np.mgrid[-R:R+1,-R:R+1];k[i-R:i+R+1,j-R:j+R+1]=np.maximum(k[i-R:i+R+1,j-R:j+R+1],w*np.clip(1.2-np.hypot(xx,yy)/(R*.75),0,1))
        mix(c*[.72,.46,.32],.62*k)
    if stubble>0:
        w=np.clip((-.40-z-.25*np.abs(x))/.12,0,1)*np.clip((1.05-np.abs(x))/.2,0,1)*np.clip((1.75+z)/.3,0,1);w=np.maximum(w,np.clip((-.33-z)/.05,0,1)*np.clip((.42-np.abs(x))/.08,0,1)*(z>-.6));s=gaussian_filter(r.standard_normal((n,n)).astype('f4'),1.1);s/=s.std();mix(c*.45,stubble*w*(.30+.45*np.clip(s,0,2)))
    lp=np.array(lips if lips is not None else c*[.86,.60,.56],float);mix(lp,np.clip((1.40-m)/.035,0,1));mix(lp*.5,np.clip((.99-m)/.06,0,1));mix(lp*.6,.5*np.exp(-((m-1.)/.05)**2))
    if scalp is not None:mix(scalp,np.clip((hairline(q)+.02)/.05,0,1)*.85)
    return im.clip(0,255).astype('u1')
def hairline(q,front=.80,side=1.18,back=2.25):
    """positive where hair grows, on the flat map"""
    x,z=q[...,0],q[...,1];f=np.hypot(x,z);a=np.arctan2(abs(x),z);lim=np.interp(a,[0,.5,.95,1.35,1.75,2.2,np.pi],[front,front+.02,front+.10,side-.08,side+.28,back-.15,back]);return f-lim


# ---------------------------------------------------------------- the other parts
def tube(pts,rad,flat=1.,up=None,N=14,n=40):
    """smooth tapered strand through points; flat<1 squashes it along `up`"""
    P=np.asarray(pts,float);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];t/=t[-1];u=np.linspace(0,1,n);C=np.stack([PchipInterpolator(t,P[:,i])(u) for i in range(3)],1) if len(P)>2 else P[0]+u[:,None]*(P[1]-P[0]);R=PchipInterpolator(np.linspace(0,1,len(rad)),rad)(u);T=np.gradient(C,axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True)
    U=np.broadcast_to(np.asarray([0,-1,0] if up is None else up,float),C.shape).copy();U-=(U*T).sum(1)[:,None]*T;l=np.linalg.norm(U,axis=1,keepdims=True);U=np.where(l>.05,U/np.maximum(l,1e-9),np.cross(T,[1,0,0]));V=np.cross(T,U);a=np.arange(N)*2*np.pi/N;p=(C[:,None]+R[:,None,None]*(np.cos(a)[:,None]*V[:,None]+flat*np.sin(a)[:,None]*U[:,None])).reshape(-1,3);p=np.vstack([p,C[0],C[-1]])
    i,j=(w.ravel() for w in np.meshgrid(np.arange(n-1),np.arange(N),indexing='ij'));k=lambda i,j:i*N+j%N;j2=np.arange(N);f=np.r_[np.c_[k(i,j),k(i+1,j+1),k(i+1,j)],np.c_[k(i,j),k(i,j+1),k(i+1,j+1)],np.c_[0*j2+n*N,(j2+1)%N,j2],np.c_[0*j2+n*N+1,(n-1)*N+j2,(n-1)*N+(j2+1)%N]]
    uv=np.vstack([np.c_[np.tile(np.arange(N)/N,n),np.repeat(u,N)],[[0,0],[0,1]]]);a,b,c=p[f].transpose(1,0,2);f=f if np.einsum('ij,ij',np.cross(a-C.mean(0),b-C.mean(0)),c-C.mean(0))>0 else f[:,::-1];return p,f,uv
def _ball(n=40):
    """unit ball, pole at the front (-Y); the picture is centred on the pole"""
    t=np.linspace(0,np.pi,n);a=np.arange(2*n)*np.pi/n;p=np.array([[np.sin(u)*np.cos(v),-np.cos(u),np.sin(u)*np.sin(v)] for u in t for v in a]);i,j=(w.ravel() for w in np.meshgrid(np.arange(n-1),np.arange(2*n),indexing='ij'));k=lambda i,j:i*2*n+j%(2*n);f=np.r_[np.c_[k(i,j),k(i,j+1),k(i+1,j+1)],np.c_[k(i,j),k(i+1,j+1),k(i+1,j)]];uv=np.array([[.5+.49*u/np.pi*np.cos(v),.5-.49*u/np.pi*np.sin(v)] for u in t for v in a]);x,y,z=p[f].transpose(1,0,2);bad=np.einsum('ij,ij->i',np.cross(y-x,z-x),x+y+z)<0;f=np.where(bad[:,None],f[:,::-1],f);return p,f,uv
def eye_picture(iris,size,pupil,n=768,white=(248,246,240)):
    y,x=np.mgrid[0:n,0:n];a=(x+.5)/n-.5;b=.5-(y+.5)/n;r=np.hypot(a,b)/.49*np.pi;t=np.arctan2(b,a);im=np.empty((n,n,3));im[:]=white;c=np.array(iris,float);R=np.arcsin(min(size,.95));w=1.6*np.pi/n*2
    def mix(col,k):
        nonlocal im;im=im+(np.asarray(col,float)-im)*np.clip(k,0,1)[...,None]
    mix(c,(R-r)/w);mix(c*1.35,(R-r>0)*np.clip((r/R-.35),0,1)*(.45+.35*np.sin(t*23)*np.sin(t*7+1))*(b<.02));mix(c*.32,np.exp(-((r-R*.97)/(R*.09))**2)*(r<R+w));mix((18,14,14),(R*pupil-r)/w);h=np.hypot(a+.049*R*2.0,b-.049*R*2.6)/.49*np.pi;mix((255,255,255),(R*.24-h)/w);return im.clip(0,255).astype('u1')
def ear(F,g):
    P=F.P;s=P['ear'];z0=P['ear_z'];d=np.array([[g,.12,z0]]);d/=np.linalg.norm(d);b=(d*F.skull.r(d)[:,None])[0];t=np.radians(12+52*P['ear_out']);out=np.array([g*1.,0,0]);back=np.array([0,1.,0]);U=np.cos(t)*back+np.sin(t)*out;N=np.cos(t)*out-np.sin(t)*back;V=np.array([0,-.12,1.]);V/=np.linalg.norm(V)
    n,m=72,30;a=np.arange(n)*2*np.pi/n;R=np.linspace(0,1,m);o=1+.10*np.sin(a)-.10*np.sin(a*2-.4)*1.;o*=np.where(np.sin(a)<0,1-.16*np.sin(a)**2,1);Q=np.concatenate([R,R[::-1]]);h=np.interp(R,[0,.18,.40,.52,.62,.70,.80,.90,.97,1],[-.13,-.13,-.07,.02,.045,-.005,.03,.085,.06,0]);h=gaussian_filter(h,.8);H=np.r_[h,(-.16*np.sqrt(1-R**2)-.05)[::-1]]
    rr,aa=np.meshgrid(Q,a,indexing='ij');u=.60*rr*np.cos(aa)*o+.40;v=.92*rr*np.sin(aa)*o;hh=np.repeat(H[:,None],n,1);front=np.arange(len(Q))[:,None]<m;hh=np.where(front&(np.cos(aa)<-.5),hh*np.clip(1-(rr-.4)*1.2,.2,1),hh);p=b-out*.05+s*((u[...,None])*U+v[...,None]*V+hh[...,None]*N);p=p.reshape(-1,3)
    i,j=(w.ravel() for w in np.meshgrid(np.arange(2*m-1),np.arange(n),indexing='ij'));k=lambda i,j:i*n+j%n;f=np.r_[np.c_[k(i,j),k(i+1,j),k(i+1,j+1)],np.c_[k(i,j),k(i+1,j+1),k(i,j+1)]];uv=np.c_[(aa/(2*np.pi)).ravel(),np.where(front,rr*.5,1-rr*.5).ravel()];x,y,z=p[f].transpose(1,0,2);f=f if np.einsum('ij,ij',np.cross(x-p.mean(0),y-p.mean(0)),z-p.mean(0))>0 else f[:,::-1];return p,f,uv
def ear_picture(color,n=256):
    c=np.array(color,float);v=(np.arange(n)+.5)/n;k=np.interp(v,[0,.2,.27,.34,.40,.46,.55,1],[.75,.6,.15,.45,.25,0,0,.1]);return np.repeat((c+(c*[.92,.60,.52]-c)*k[:,None])[:,None],n,1).clip(0,255).astype('u1')


def build(F,look,T=None,scale=.12,at=(0,0,0),name=''):
    """adds one finished face to a Textured scene. look: colours and extras, see LOOK"""
    from textured import Textured
    L=dict(skin=(238,186,150),lips=None,iris=(96,70,48),brow=(70,46,34),blush=.25,freckles=0,stubble=0.,nose_red=.2,shadow=None,scalp=None,age=0.,neck_len=1.,mouth_parts=False);bad=set(look)-set(L)-{'hair'}
    if bad: raise ValueError(f'unknown look: {sorted(bad)}')
    L.update(look);T=T or Textured();P,B=F.P,F.B;at=np.asarray(at,float);X=lambda p:p*scale+at;N=lambda k:name+k;put=lambda k,p,f,uv,im,**e:T.add(N(k),X(p),f,uv,N(im),**e)
    T.image(N('skin'),skin(L['skin'],L['lips'],L['blush'],L['freckles'],L['stubble'],L['nose_red'],L['shadow'],L['scalp'],L['age']),'clamp');put('Face',F.p,B['f'],flat_uv(B['q']),'skin',rough=.6)
    T.image(N('iris'),eye_picture(L['iris'],P['iris'],P['pupil']),'clamp');b,bf,buv=_ball()
    for i,(c,r) in enumerate(F.eyes):
        gx,gz=P['gaze_x'],P['gaze_z'];cx,sx,cz,sz=np.cos(gx),np.sin(gx),np.cos(gz),np.sin(gz);M=np.array([[cx,sx,0],[-sx,cx,0],[0,0,1.]]).T@np.array([[1,0,0],[0,cz,sz],[0,-sz,cz]]).T;put(('Eye left','Eye right')[i],b@M.T*r+c,bf,buv,'iris',rough=.2)
    flat=lambda k,c:T.image(N(k),np.full((4,4,3),c,'u1'))
    # mouth: dark inside, teeth, tongue
    K,R=B['kind'],B['ring'];m=np.flatnonzero((K==3)&(R==.7));m=m[np.argsort(B['ang'][m])];l=F.p[m];n=len(m);c=l.mean(0);bag=np.concatenate([c+(l-c)*k+[0,y,0] for k,y in ((1.03,-.01),(1.12,.08),(1.1,.22),(.7,.34),(.0,.38))]);i,j=(w.ravel() for w in np.meshgrid(np.arange(4),np.arange(n),indexing='ij'));k=lambda i,j:i*n+j%n;flat('mouth inside',(74,24,26));put('Mouth inside',bag,np.r_[np.c_[k(i,j),k(i+1,j+1),k(i+1,j)],np.c_[k(i,j),k(i,j+1),k(i+1,j+1)]],bag[:,:2]*0,'mouth inside')
    gap=P['open_up']+P['open_down']
    if gap>.05 or L['mouth_parts']:
        x=np.linspace(-1,1,41);w=P['mouth_w']*.93;mid=P['mouth_z']+P['smile']*(x*x-.35)+P['skew']*x;yy=np.interp(x*w,l[np.argsort(l[:,0]),0],l[np.argsort(l[:,0]),1]);yy=F.skull.front(x*w,mid*0+P['mouth_z']+P['open_up'])+.05;t=np.full((256,512,3),(250,246,234),'u1');u=np.abs(((np.arange(512)+.5)/64)%1-.5);t[:]=np.where(u[None,:,None]>.465,np.array([206,192,176]),np.array([250,246,234]));
        T.image(N('teeth'),t,'clamp')
        def row(a,b,nm):
            p=np.concatenate([np.c_[x*w*k,yy+o,z] for z,o,k in ((a,.0,1.),(b,.0,.97),(b,.045,.95),(a,.045,.98))]);q=np.arange(40);f=np.concatenate([np.r_[np.c_[s*41+q,e*41+q,e*41+q+1],np.c_[s*41+q,e*41+q+1,s*41+q+1]] for s,e in ((0,1),(1,2),(2,3),(3,0))]);uv=np.c_[np.tile((x+1)/2,4),np.repeat([0,1,1,0],41)];put(nm,p,f,uv,'teeth',rough=.3)
        c2=np.maximum(1-x*x,0)**.55;top=mid+P['open_up']*c2+.03
        if P['teeth']>0:row(top,mid+P['open_up']*c2-np.minimum(.095*P['teeth'],gap*(.5 if P['teeth_low'] else .8))*(.55+.45*(1-x**4)),'Teeth upper')
        if P['teeth_low']>0:row(mid-P['open_down']*c2-.03,mid-P['open_down']*c2+np.minimum(.085*P['teeth_low'],gap*.47)*(.55+.45*(1-x**4)),'Teeth lower')
        if P['tongue']>0 and (P['open_down']>.12 or L['mouth_parts']):flat('tongue',(206,96,98));put('Tongue',b*[P['mouth_w']*.62,.16,.075+P['open_down']*.16]+[P['mouth_x'],F.skull.front(0,P['mouth_z'])[0]+.21,P['mouth_z']-P['open_down']*.80-P['smile']*.2],bf,buv,'tongue',rough=.4)
    # brows and lashes lie on the finished skin
    flat('brow',L['brow']);flat('lash',(38,26,24))
    for g in (1,-1):
        e=P['brow_len'];bx=g*(P['eye_x']+np.array([-.86,-.45,0,.5,1.])*e+.01);bz=P['eye_z']+P['brow_z']+P['brow_tilt']*np.array([-1,-.5,0,.5,1])*e+P['brow_arch']*np.array([-.35,.45,1,.55,-1.3])+P['brow_in']*np.array([1,.5,0,0,0]);w,n0=F.on(bx,bz,.004);t=P['brow_thick'];p,f,uv=tube(w,[t*.72,t,t*.95,t*.7,t*.12],.55,n0.mean(0));put('Brow left' if g>0 else 'Brow right',p,f,uv,'brow')
        if P['lash']>0:
            i=1 if g>0 else 2;m=np.flatnonzero((K==i)&(R==1.)&(np.sin(B['ang'])>-.02));o=np.argsort(F.p[m,0]*g);q=F.p[m[o]][::3];d=q-F.eyes[i-1][0];q=q+d/np.linalg.norm(d,axis=1,keepdims=True)*.004;q=np.vstack([q,q[-1]+np.array([g*.07,.03,.045])*P['lash']]);p,f,uv=tube(q,[.004,.010*P['lash'],.017*P['lash'],.018*P['lash'],.003],1.,n=60);put('Lashes left' if g>0 else 'Lashes right',p,f,uv,'lash')
        T.image(N('ear'),ear_picture(L['skin']));p,f,uv=ear(F,g);put('Ear left' if g>0 else 'Ear right',p,f,uv,'ear',rough=.6)
    if L['neck_len']>0:p,f,uv=tube([(0,.18,-.30),(0,.22,F.skull.bot*.8),(0,.30,F.skull.bot-.55*L['neck_len'])],[P['neck']*.95,P['neck']*.92,P['neck']*1.05],1.,N=48);put('Neck',p,f,uv*0+[.5,.505-.17],'skin',rough=.6)
    if look.get('hair'):look['hair'](F,T,put,N)
    return T


# ---------------------------------------------------------------- simple hair for tests (use hair_locks.py for real hairstyles)
def cap(F,put,thick=.10,rough=.0,wave=0,seed=1,line={}):
    B=F.B;q=B['q'];h=hairline(q,**line);r=np.random.default_rng(seed);n=F.normals(F.raw);k=np.clip(h/.22,0,1);lift=-.05+(.05+thick)*k**.5;a=np.arctan2(q[:,0],q[:,1]);lift+=wave*k*np.sin(a*26+3*np.sin(q[:,1]*4))+rough*k*r.standard_normal(len(q));f=B['f'];f=f[(h[f]>-.05).all(1)];put('Hair cap',F.raw+n*lift[:,None],f,flat_uv(q),'hair')
def curls(F,put,count=120,size=.13,thick=.045,out=.10,turns=1.4,seed=1,line={},name='Hair curls',places=None):
    B=F.B;r=np.random.default_rng(seed);h=hairline(B['q'],**line);n=F.normals(F.raw);c=r.permutation(np.flatnonzero(h>.02));keep=[]
    gap=np.sqrt(9./count)*.62
    ex=np.array([[g*F.P['temple']*1.0,.16,F.P['ear_z']] for g in (1,-1)])
    for i in c:
        if min(np.linalg.norm((F.raw[i]-e)*[.6,1,.9]) for e in ex)<F.P['ear']*.80:continue
        if all(np.linalg.norm(F.raw[i]-F.raw[j])>gap for j in keep):keep.append(i)
        if len(keep)>=count:break
    if places is not None:                        # pass the same list again to keep every curl in its place while the face moves
        if places:keep=list(places)
        else:places.extend(keep)
    A=[];G=[];U=[];o=0
    for i in keep:
        N0=n[i];a=np.cross(N0,[r.normal(),r.normal(),r.normal()]);a/=np.linalg.norm(a);b=np.cross(N0,a);t=np.linspace(0,turns*2*np.pi,16);s=size*r.uniform(.75,1.25);R=s*np.linspace(1,.35,16);C=F.raw[i]+N0*(out*r.uniform(.6,1.2))+np.outer(np.cos(t)*R,a)+np.outer(np.sin(t)*R,b*.75+N0*.55)+np.outer(np.linspace(-.3,.5,16)*s,N0);p,f,uv=tube(C,[thick*.6,thick,thick,thick*.8,thick*.2],1.,N=8,n=26);A.append(p);G.append(f+o);U.append(uv);o+=len(p)
    put(name,np.vstack(A),np.vstack(G),np.vstack(U),'hair')


def between(a,b,t):
    """sliders part of the way from one face to another; use it for animation"""
    a,b=dict(ZERO,**a),dict(ZERO,**b);return {k:a[k]+(b[k]-a[k])*t for k in ZERO}


if __name__=='__main__':
    import sys
    A=Face();C=Face(blink_left=1.,open_down=.25,smile=.1);assert A.p.shape==C.p.shape and np.isfinite(A.p).all() and np.isfinite(C.p).all()
    f=base()['f'];e=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1);u,n=np.unique(e,axis=0,return_counts=True);b=u[n==1];assert n.max()==2 and (base()['ring'][b]>0).all() and (base()['ring'][b]<1).all(),'only the two eyes and the mouth may be open'
    m=lambda F,i,up:F.p[(F.B['kind']==i)&(F.B['ring']==1.)&(np.sin(F.B['ang'])*up>.9)][:,2].mean();assert abs(m(C,1,1)-m(C,1,-1))<.02<m(C,2,1)-m(C,2,-1),'the wink must close one eye only'
    r=build(Face(open_down=.2,smile=.1),{}).export(sys.argv[1]) if len(sys.argv)>1 else ''
    print('face kit: one mesh of',len(f),'triangles, openings, wink and file: passed',r)
