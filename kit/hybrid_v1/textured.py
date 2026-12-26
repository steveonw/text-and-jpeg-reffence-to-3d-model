"""Optional textures for the parts workflow: UV helpers, repeating material images, a stretch check and a GLB writer with embedded pictures.
parts.py is unchanged; its vertex-colored modules and textured modules go into the same file. Author space: Z up, front -Y, metres.
Needs NumPy, SciPy and Pillow. Self-test and demo:  python textured.py demo.glb   then   python preview_uv.py demo.glb --out look
"""
import io,json,struct
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


# ---------- directions and UVs ----------
def outward(p,f):
    a,b,c=(p-p.mean(0))[f].transpose(1,0,2);return f if np.einsum('ij,ij',np.cross(a,b),c)>=0 else f[:,::-1]


def smooth_normals(p,f):
    """points at the same place share one direction, so a texture edge does not show as a crease"""
    _,i,k=np.unique(np.round(p,7),axis=0,return_index=True,return_inverse=True);k=k.ravel();a,b,c=p[f].transpose(1,0,2);q=np.cross(b-a,c-a);n=np.zeros((len(i),3))
    for j in range(3):np.add.at(n,k[f[:,j]],q)
    n=n[k];return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)


def split_charts(p,f,chart,n=None):
    """gives every chart its own points. Returns p, f, n, index of the old point, chart of each new point"""
    n=smooth_normals(p,f) if n is None else n;I=[];F=[];K=[];o=0
    for c in np.unique(chart):
        u,q=np.unique(f[chart==c],return_inverse=True);I.append(u);F.append(q.reshape(-1,3)+o);K.append(np.full(len(u),c));o+=len(u)
    I=np.concatenate(I);return p[I],np.vstack(F),n[I],I,np.concatenate(K)


def box_uv(p,f,size,n=None):
    """For anything irregular: boots, rocks, bags, crates. Side, front and top each get a flat chart, so nothing stretches much.
    size: metres covered by one repeat of the image. Best with even materials; a strong pattern shows where charts meet."""
    p=np.asarray(p,float);f=np.asarray(f,np.int64);n=smooth_normals(p,f) if n is None else n;a,b,c=p[f].transpose(1,0,2);k=np.argmax(abs(np.cross(b-a,c-a))*[1,1,.85],1)
    P,F,N,_,K=split_charts(p,f,k,n);ax=np.array([(1,2),(0,2),(0,1)])[K];i=np.arange(len(P));return P,F,N,np.c_[P[i,ax[:,0]],-P[i,ax[:,1]]]/size+K[:,None]*.37


def around_uv(p,f,size,centre=(0,0),n=None,repeats=None):
    """For round upright things: sleeves, trousers, barrels, pots. u runs round, v runs down. The seam is at the back.
    Flat ends (a lid, a floor) get their own flat chart, because the round one would smear there.
    repeats: whole number of images round the shape; chosen from size when left out, so the pattern meets itself."""
    p=np.asarray(p,float);f=np.asarray(f,np.int64);n=smooth_normals(p,f) if n is None else n;q=p[:,:2]-centre;a=np.arctan2(q[:,0],-q[:,1])/(2*np.pi)+.5;r=float(np.median(np.linalg.norm(q,axis=1)));m=repeats or max(1,round(2*np.pi*r/size))
    x,y,z=p[f].transpose(1,0,2);g=np.cross(y-x,z-x);end=abs(g[:,2])>.8*np.linalg.norm(g,axis=1);cross=np.ptp(a[f],axis=1)>.5;P,F,N,I,K=split_charts(p,f,np.where(end,2,cross),n);u=a[I].copy();u[(K==1)&(u<.5)]+=1
    return P,F,N,np.where((K==2)[:,None],P[:,:2]/size,np.c_[u*m,-P[:,2]/size])


def front_chart(p,f,rect,back_from=0.,n=None):
    """For a face, a sign or a label seen from the front. rect: (x left, x right, z top, z bottom) covered by the image, metres.
    Triangles behind y=back_from read only the image corner, so the picture never appears on the back. Paint the corner in the plain base color,
    fade the picture into that color at its border, and use wrap='clamp'."""
    p=np.asarray(p,float);f=np.asarray(f,np.int64);l,r,t,b=rect
    if not (r>l and t>b): raise ValueError('rect needs left<right and top>bottom')
    P,F,N,_,K=split_charts(p,f,(p[f].mean(1)[:,1]>back_from).astype(int),n);uv=np.c_[(P[:,0]-l)/(r-l),(t-P[:,2])/(t-b)].clip(.002,.998);uv[K==1]=.002;return P,F,N,uv


def uv_report(p,f,uv,pixels,repeat=True):
    """Finds texture faults before you look. pixels: image (width, height). Returns pixels per metre, stretch and suspicious triangles."""
    p,uv=np.asarray(p,float),np.asarray(uv,float)*pixels;a,b,c=p[f].transpose(1,0,2);A,B,C=uv[f].transpose(1,0,2);e1,e2=b-a,c-a;L=np.maximum(np.linalg.norm(e1,axis=1),1e-12);x=e1/L[:,None];x2=np.einsum('ij,ij->i',e2,x);y2=np.maximum(np.linalg.norm(e2-x2[:,None]*x,axis=1),1e-12);area=L*y2/2
    d1=(B-A)/L[:,None];d2=((C-A)-d1*x2[:,None])/y2[:,None];s=np.linalg.svd(np.stack([d1,d2],-1),compute_uv=False);ok=area>np.median(area)*1e-3;w=area*ok;flat=(s[:,0]<1e-6);use=ok&~flat
    if not use.any(): return dict(pixels_per_metre=0,stretched_share=0.,jumping_triangles=0)
    m=float(np.median(s[use].mean(1)));ratio=s[:,0]/np.maximum(s[:,1],1e-9);return dict(pixels_per_metre=round(m),stretched_share=round(float(w[use&(ratio>4)].sum()/w[use].sum()),4),jumping_triangles=int((use&(s[:,0]>12*m)).sum()))


# ---------- repeating images; every one joins up with itself at the edges ----------
def _noise(r,h,w,s):
    a=gaussian_filter(r.standard_normal((h,w)),s,mode='wrap');return a/a.std()
def _color(c,k): return np.clip(np.asarray(c,float)*(1+k)[...,None],0,255).astype('u1')


def cloth(color,strength=.14,threads=64,size=512,seed=1):
    """woven cloth. One image is about threads x 1.2 mm for coarse cloth."""
    r=np.random.default_rng(seed);q=(np.arange(size)+.5)/size;u,v=np.meshgrid(q,q);over=(np.floor(u*threads)+np.floor(v*threads))%2;t=np.where(over>0,np.sin(np.pi*threads*u)**2,np.sin(np.pi*threads*v)**2)-.5
    return _color(color,strength*t+.25*strength*(_noise(r,size,size,(.8,9))+_noise(r,size,size,(9,.8)))+.25*strength*_noise(r,size,size,size/40))
def wool(color,strength=.10,size=1024,seed=2):
    r=np.random.default_rng(seed);a=_noise(r,size,size,4.5);return _color(color,strength*(.28*_noise(r,size,size,3.2)+.25*_noise(r,size,size,1.3)-.75*np.exp(-(a/.45)**2)+.25*_noise(r,size,size,size/34)+.2))
def leather(color,strength=.16,size=512,seed=3):
    r=np.random.default_rng(seed);a=np.clip(abs(_noise(r,size,size,2.2))/2,0,1);return _color(color,strength*(1.1*(a-.35)+.5*_noise(r,size,size,size/24)+.12*_noise(r,size,size,6)))
def wood(color,strength=.16,rings=7,size=1024,seed=4):
    """grain runs along v (down the image)"""
    r=np.random.default_rng(seed);u=(np.arange(size)+.5)/size;w=.35*gaussian_filter(r.standard_normal((size,size)),(size/5,size/16),mode='wrap');w/=w.std();g=np.sin(2*np.pi*(rings*u[None]+.32*w));return _color(color,strength*(.55*np.where(g>0,g**3,g*.35)+.35*_noise(r,size,size,(size/14,1.1))+.3*w*.5))
def metal(color,strength=.12,size=512,seed=5):
    """worn, not shiny: blotches and fine scratches. Set metal=1 in add() for programs that can show reflections."""
    r=np.random.default_rng(seed);return _color(color,strength*(.8*_noise(r,size,size,size/20)+.35*_noise(r,size,size,3)+.3*_noise(r,size,size,(.7,14))))


def edges_join(im):
    """compares the jump over the image border with the strongest jumps inside; up to about 1.2 is seamless"""
    a=np.asarray(im,float);r=[]
    for b in (a,a.transpose(1,0,2)):q=np.abs(b-np.roll(b,1,0)).mean((1,2));r.append(q[0]/max(np.percentile(q[1:],99),1e-9))
    return float(max(r))


# ---------- file ----------
class Textured:
    WRAP=dict(clamp=33071,repeat=10497,mirror=33648)
    def __init__(s): s.items=[];s.images={}
    def image(s,key,picture,wrap='repeat'):
        """picture: height x width x 3 array 0..255, or a PIL image. Use clamp for faces and labels, repeat for materials."""
        s.images[key]=((picture if isinstance(picture,Image.Image) else Image.fromarray(np.asarray(picture).astype('u1'))).convert('RGB'),s.WRAP[wrap]);return key
    def add(s,name,p,f,uv,image,n=None,rough=.8,metal=0.,tint=(255,255,255)):
        """one named module. uv: one (u,v) per point, v=0 at the top of the image"""
        p=np.asarray(p,float);f=np.asarray(f,np.int64);uv=np.asarray(uv,float)
        if image not in s.images: raise ValueError(f'unknown image {image!r}; call image() first')
        if uv.shape!=(len(p),2) or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(p) or not all(np.isfinite(v).all() for v in (p,uv)): raise ValueError('need finite points, valid triangles and one uv per point')
        s.items.append(dict(name=name,p=p,f=f,uv=uv,image=image,n=smooth_normals(p,f) if n is None else np.asarray(n,float),rough=rough,metal=metal,tint=tint))
    def export(s,path,groups=None):
        """groups: parts.GROUPS, to keep the vertex-colored modules made with parts.py in the same file"""
        lin=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4);turn=lambda a:np.stack([a[:,0],a[:,2],-a[:,1]],1).astype('<f4');buf=bytearray();J=dict(asset=dict(version='2.0',generator='CPU3D textured parts'),scene=0,scenes=[dict(nodes=[])],nodes=[],meshes=[],materials=[],accessors=[],bufferViews=[],buffers=[{}]);T={};count=0
        def view(b,t=None):
            buf.extend(b'\0'*(-len(buf)%4));J['bufferViews'].append(dict(buffer=0,byteOffset=len(buf),byteLength=len(b),**(dict(target=t) if t else {})));buf.extend(b);return len(J['bufferViews'])-1
        def acc(a,kind,box=False):
            i=kind=='SCALAR';J['accessors'].append(dict(bufferView=view(a.tobytes(),34963 if i else 34962),componentType=5125 if i else 5126,count=len(a),type=kind,**(dict(min=a.min(0).tolist(),max=a.max(0).tolist()) if box else {})));return len(J['accessors'])-1
        def module(name,p,f,n,mat,**extra):
            nonlocal count
            p32=p.astype('f4');a,b,c=p32[f].transpose(1,0,2);f=f[np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-13];use,k=np.unique(f,return_inverse=True)      # no empty triangles, no unused points
            if not len(f):return
            n=n[use];l=np.linalg.norm(n,axis=1);n=np.where((l>.5)[:,None],n/np.maximum(l,1e-9)[:,None],[0,0,1.]);at=dict(POSITION=acc(turn(p[use]),'VEC3',True),NORMAL=acc(turn(n),'VEC3'));at.update({q:acc(v[use].astype('<f4'),t) for q,(v,t) in extra.items()});J['materials'].append(dict(name=name,doubleSided=True,pbrMetallicRoughness=mat))
            J['meshes'].append(dict(name=name,primitives=[dict(attributes=at,indices=acc(k.ravel().astype('<u4'),'SCALAR'),material=len(J['materials'])-1)]));J['nodes'].append(dict(name=name,mesh=len(J['meshes'])-1));J['scenes'][0]['nodes'].append(len(J['nodes'])-1);count+=len(f)
        for key in dict.fromkeys(q['image'] for q in s.items):
            im,w=s.images[key];o=io.BytesIO();im.save(o,'PNG');J.setdefault('images',[]).append(dict(name=str(key),mimeType='image/png',bufferView=view(o.getvalue())));J.setdefault('samplers',[]).append(dict(magFilter=9729,minFilter=9987,wrapS=w,wrapT=w));J.setdefault('textures',[]).append(dict(source=len(J['images'])-1,sampler=len(J['samplers'])-1));T[key]=len(J['textures'])-1
        for name,items in (groups or {}).items():
            if items:
                o=np.cumsum([0]+[len(a[0]) for a in items]);module(name,np.concatenate([a[0] for a in items]).astype(float),np.concatenate([a[1]+k for a,k in zip(items,o)]).astype(np.int64),np.concatenate([a[2] for a in items]).astype(float),dict(metallicFactor=0,roughnessFactor=.8),COLOR_0=(lin(np.concatenate([a[3] for a in items])/255.),'VEC3'))
        for q in s.items:
            m=dict(metallicFactor=q['metal'],roughnessFactor=q['rough'],baseColorTexture=dict(index=T[q['image']]))
            if tuple(q['tint'])!=(255,255,255):m['baseColorFactor']=lin(np.array(q['tint'])/255.).tolist()+[1.]
            module(q['name'],q['p'],q['f'],q['n'],m,TEXCOORD_0=(q['uv'],'VEC2'))
        if not J['meshes']: raise ValueError('nothing to export')
        buf.extend(b'\0'*(-len(buf)%4));J['buffers'][0]['byteLength']=len(buf);j=json.dumps(J,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
        with open(path,'wb') as o:o.write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
        return dict(modules=len(J['nodes']),triangles=count,textures=len(T))


def _demo(path):
    """crate, barrel, leather ball, a sign with a picture, and a plain parts.py ball, together in one file"""
    import parts
    T=Textured();T.image('wood',wood((176,124,78)));T.image('dark wood',wood((128,84,54),seed=9));T.image('leather',leather((150,88,54)));T.image('cloth',cloth((62,96,120)));parts.reset();rep={}
    def turned(prof,N=96):
        a=np.arange(N)*2*np.pi/N;z=np.array([q[1] for q in prof]);r=np.array([q[0] for q in prof]);p=np.stack([r[:,None]*np.cos(a),r[:,None]*np.sin(a),np.repeat(z[:,None],N,1)],-1).reshape(-1,3);i,j=(q.ravel() for q in np.meshgrid(np.arange(len(r)-1),np.arange(N),indexing='ij'));k=lambda i,j:i*N+j%N
        f=np.concatenate([np.c_[k(i,j),k(i,j+1),k(i+1,j+1)],np.c_[k(i,j),k(i+1,j+1),k(i+1,j)]]);m=len(p);j=np.arange(N);e=(len(r)-1)*N;p=np.vstack([p,[0,0,z[0]],[0,0,z[-1]]]);f=np.concatenate([f,np.c_[0*j+m,(j+1)%N,j],np.c_[0*j+m+1,e+j,e+(j+1)%N]]);return p,outward(p,f)
    c=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],float)*.2+[-.52,0,.2];q=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]);p=c[q].reshape(-1,3);f=np.vstack([[k,k+1,k+2] for k in range(0,24,4)]+[[k,k+2,k+3] for k in range(0,24,4)]);f=outward(p,f)
    a,b,d=p[f].transpose(1,0,2);n=np.cross(b-a,d-a);n/=np.linalg.norm(n,axis=1,keepdims=True);nn=np.zeros_like(p);nn[f.ravel()]=np.repeat(n,3,0);P,F,N,uv=box_uv(p,f,.45,nn);T.add('Crate',P,F,uv,'wood',N);rep['crate']=uv_report(P,F,uv,(1024,1024))
    t=np.linspace(0,1,24);p,f=turned([(.17+.045*np.sin(np.pi*k),.5*k) for k in t]);P,F,N,uv=around_uv(p,f,.45);T.add('Barrel',P,F,uv,'dark wood',N);rep['barrel']=uv_report(P,F,uv,(1024,1024))
    t=np.linspace(.02,np.pi-.02,40);p,f=turned([(.15*np.sin(k),.15-.15*np.cos(k)) for k in t]);p=p+[.42,-.16,0];P,F,N,uv=box_uv(p,f,.16);T.add('Leather ball',P,F,uv,'leather',N,rough=.5);rep['ball']=uv_report(P,F,uv,(512,512))
    h,w=320,640;y,x=np.mgrid[0:h,0:w];im=np.full((h,w,3),(236,222,190),float);g=np.minimum.reduce([x,y,w-1-x,h-1-y]);im[(g>16)&(g<26)]=(150,70,50)
    for k,cx in enumerate(range(110,w-60,105)):r=np.hypot(x-cx,y-h/2);im[r<42]=((190,70,52),(222,150,50),(80,140,90),(60,110,170),(130,80,150))[k];im[r<16]=(236,222,190)
    im[:4]=im[-4:]=im[:,:4]=im[:,-4:]=(236,222,190);T.image('sign',im,'clamp');xs=np.linspace(-.3,.3,3);p=np.array([[a,b,c] for b in (-.24,-.215) for c in (.62,.92) for a in (-.3,.3)]);f=outward(p,np.array([[0,1,3],[0,3,2],[4,7,5],[4,6,7],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]))
    q=p[f].reshape(-1,3);F0=np.arange(len(q)).reshape(-1,3);a,b,d=q[F0].transpose(1,0,2);n=np.cross(b-a,d-a);n/=np.linalg.norm(n,axis=1,keepdims=True);P,F,N,uv=front_chart(q,F0,(-.3,.3,.92,.62),-.235,np.repeat(n,3,0));T.add('Sign',P,F,uv,'sign',N)
    parts.grp('Sign posts');[parts.tube([(x,-.21,0),(x,-.21,.92)],[.018,.016],(110,78,54),N=16) for x in (-.24,.24)];parts.grp('Plain ball (parts.py)');parts.ellipsoid((.66,.1,.11),(.11,.11,.11),(70,130,150))
    t=np.linspace(0,1,12);p,f=turned([(.42+.02*np.sin(np.pi*k)-.3*0,.0-.03*(1-k)) for k in t]);P,F,N,uv=box_uv(p*[2,1.15,1],f,.08*4);T.add('Rug',P,F,uv,'cloth',N);return T.export(path,parts.GROUPS),rep


def selftest(path=None):
    import tempfile,os
    for f in (cloth,wool,leather,wood,metal): e=edges_join(f((150,120,90)));assert e<1.3,(f.__name__,e)
    g=np.tile(np.linspace(0,255,64)[:,None,None],(1,64,3));assert edges_join(g)>5,'the check must see a border that does not join'
    a=np.linspace(0,2*np.pi,48,endpoint=False);z=np.linspace(0,.4,12);p=np.array([[.1*np.cos(t),.1*np.sin(t),h] for h in z for t in a]);i,j=(q.ravel() for q in np.meshgrid(np.arange(11),np.arange(48),indexing='ij'));k=lambda i,j:i*48+j%48;f=np.concatenate([np.c_[k(i,j),k(i,j+1),k(i+1,j+1)],np.c_[k(i,j),k(i+1,j+1),k(i+1,j)]])
    for g in (box_uv,around_uv):
        P,F,N,uv=g(p,f,.1);r=uv_report(P,F,uv,(512,512));assert r['jumping_triangles']==0 and r['stretched_share']<.02 and len(F)==len(f) and np.allclose(np.sort(P[F].mean(1),0),np.sort(p[f].mean(1),0)),r
    c=np.linspace(0,.1,6);q=np.array([[x*np.cos(t),x*np.sin(t),.4] for x in c[1:] for t in a]);g=np.concatenate([np.c_[k(i,j),k(i,j+1),k(i+1,j+1)] for i,j in [(i[i<4],j[i<4])]]);P,F,N,uv=around_uv(q,g,.1);assert uv_report(P,F,uv,(512,512))['stretched_share']<.02,'flat ends need their own chart'
    bad=np.c_[np.arctan2(p[:,0],-p[:,1])/(2*np.pi)*6,-p[:,2]/.1];assert uv_report(p,f,bad,(512,512))['jumping_triangles']>0,'the check must see a broken seam'
    P,F,N,uv=front_chart(p,f,(-.1,.1,.4,0));back=P[F].mean(1)[:,1]>0;assert (uv[F][back]==.002).all()
    with tempfile.TemporaryDirectory() as d:
        o=path or os.path.join(d,'t.glb');r,rep=_demo(o);from preview_uv import load;q=load(o);assert len(q[5])==r['triangles'] and len(q[7])==r['textures']==5 and abs(np.linalg.norm(q[1],axis=1)-1).max()<1e-3 and len(q[6])==r['modules']
    print('textured parts: seamless images, UV helpers, seam check, export and read back passed',r,rep)


if __name__=='__main__':
    import sys;selftest(sys.argv[1] if len(sys.argv)>1 else None)
