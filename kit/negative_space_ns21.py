"""Read-only paired-rim discovery from calibrated axial reference pixels.
No target range, depth hypothesis, mesh generation or authority to edit.
Opposite orthographic views constitute ONE direction, never independent votes.
"""
import numpy as np
from scipy.ndimage import label,binary_dilation
from negative_space_ns11 import sha
from negative_space_ns12 import need,arr,frame,ids,disk,digest,cross2,EPS
from negative_space_ns13 import clear_prism
from negative_space_ns17 import Source
from negative_space_ns20 import MAX_PATCH,MAX_SCOPE,MAX_SOURCE,MARGIN

BG,FG,UNKNOWN=0,1,2
SCHEMA={'schema','source_sha256','origin','basis','scale','viewport','shape','lineage','protected_faces','image_sha256'}
MAX_PIXELS=256*256
MAX_RASTER_WORK=8_000_000
MAX_COMPONENTS=16
MIN_PIXELS=24
MIN_FACE_PIXELS=4
FACE_FRACTION=.85
MIN_IOU=.95
STRUCT=np.ones((3,3),bool)

def image_digest(a,b,g):
    return digest([dict(shape=list(x.shape),dtype=x.dtype.str,sha256=sha(x.tobytes())) for x in (a,b,g)])

def packet(s,origin,basis,scale,viewport,upper,lower_native,gray,lineage,protected_faces=None):
    return dict(schema='ns21-packet-v1',source_sha256=s.source_sha256,origin=origin,basis=basis,scale=scale,
        viewport=viewport,shape=list(upper.shape),lineage=lineage,
        protected_faces=[] if protected_faces is None else protected_faces,image_sha256=image_digest(upper,lower_native,gray))

def grid(p):
    h,w=p['shape'];x0,y0,x1,y1=p['viewport']
    return x0+(np.arange(w)+.5)*(x1-x0)/w,y0+(np.arange(h)+.5)*(y1-y0)/h

def contract(s,p,a,b,g):
    need(isinstance(p,dict) and set(p)==SCHEMA and p['schema']=='ns21-packet-v1','packet schema')
    need(p['source_sha256']==s.source_sha256,'source pin')
    need(isinstance(p['shape'],list) and len(p['shape'])==2 and all(type(n)is int and 8<=n<=256 for n in p['shape']) and np.prod(p['shape'])<=MAX_PIXELS,'image budget')
    need(all(isinstance(x,np.ndarray) and x.dtype==np.uint8 and list(x.shape)==p['shape'] for x in (a,b,g)),'image shape or dtype')
    need((a<=UNKNOWN).all() and (b<=UNKNOWN).all(),'mask state')
    need(p['image_sha256']==image_digest(a,b,g),'image pin')
    need(isinstance(p['lineage'],str) and 0<len(p['lineage'])<=80,'one calibrated lineage')
    o,B=frame(p);v=arr(p['viewport'],(4,),'viewport');need((v[2:]>v[:2]).all() and np.max(abs(v))<1e5 and np.min(v[2:]-v[:2])>=1e-3,'viewport bounds')
    scale=p['scale'];need(type(scale) in (int,float) and np.isfinite(scale) and 1e-8<=scale<=1e5,'scale bounds')
    need(len(s.faces)<=MAX_SOURCE and len(s.positions)<=MAX_SOURCE,'source budget')
    idx=Source(s);need(idx.valid,'invalid source indexed topology')
    q=(s.positions-o)@B/scale;need(np.isfinite(q).all() and np.max(abs(q))<1e5,'frame bounds')
    protected=ids(p['protected_faces'],len(s.faces),'protected faces')
    return q,idx,protected

def raster(q,f,x,y):
    """Pixel-center full-scene first/last source triangle IDs. No depth crop.
    Projected grazing triangles near pixel centers are unavailable. Shared
    triangle edges sample deterministically; candidate geometry checked later.
    """
    h,w=len(y),len(x);hi=np.full((h,w),-np.inf);lo=-hi.copy()
    top=np.full((h,w),-1,np.int64);bottom=top.copy();grazing=np.zeros((h,w),bool)
    tr=q[f];mn=tr[:,:,:2].min(1)-EPS;mx=tr[:,:,:2].max(1)+EPS
    ix=np.searchsorted(x,mn[:,0]);jx=np.searchsorted(x,mx[:,0],side='right')
    iy=np.searchsorted(y,mn[:,1]);jy=np.searchsorted(y,mx[:,1],side='right')
    use=np.flatnonzero((jx>ix)&(jy>iy));work=int(((jx-ix)*(jy-iy)).sum())
    need(work<=MAX_RASTER_WORK,'source raster work cap')
    for i in use:
        u,v=slice(iy[i],jy[i]),slice(ix[i],jx[i]);t=tr[i];e=t[1,:2]-t[0,:2];k=t[2,:2]-t[0,:2];det=cross2(e,k)
        xx,yy=np.meshgrid(x[v],y[u]);d=np.stack([xx-t[0,0],yy-t[0,1]],axis=-1)
        if abs(det)<EPS:
            grazing[u,v]=True;continue
        a=cross2(d,k)/det;b=cross2(e,d)/det
        inside=(a>=-1e-9)&(b>=-1e-9)&(a+b<=1+1e-9);z=t[0,2]+a*(t[1,2]-t[0,2])+b*(t[2,2]-t[0,2])
        above=inside&(z>hi[u,v]);below=inside&(z<lo[u,v])
        hi[u,v][above]=z[above];lo[u,v][below]=z[below]
        top[u,v][above]=i;bottom[u,v][below]=i
    return top,bottom,grazing,work

def polygon_pixels(poly,x,y):
    xx,yy=np.meshgrid(x,y);xy=np.stack([xx,yy],axis=-1)
    out=np.ones(xx.shape,bool)
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):out&=cross2(b-a,xy-a)>=-EPS
    return out

def choose(im,c,n):
    visible=np.bincount(im[im>=0],minlength=n)
    yes=np.bincount(im[c&(im>=0)],minlength=n)
    return np.flatnonzero((yes>=MIN_FACE_PIXELS)&(yes>=FACE_FRACTION*visible))

def interface(s,q,idx,protected,top,bot,comp,x,y,scale):
    up=choose(top,comp,len(s.faces));dn=choose(bot,comp,len(s.faces))
    need(0<len(up)<=MAX_PATCH and 0<len(dn)<=MAX_PATCH,'unsampled or oversized source patch')
    need(not np.intersect1d(up,dn).size,'overlapping source patches')
    u,ul,_,poly,dv,ln=disk(q,s.faces,up)
    l,ll,*_=disk(q*np.array([1.,-1.,-1.]),s.faces,dn)
    need(not np.intersect1d(u,l).size and len(ul)==len(ll),'unmatched interface count')
    dxy=np.linalg.norm(q[ul,None,:2]-q[ll][None,:,:2],axis=2)
    j=np.argmin(dxy,axis=1)
    need(len(np.unique(j))==len(ll) and (dxy[np.arange(len(ul)),j]<EPS/8).all(),'unmatched projected interface')
    need(np.all((np.roll(j,-1)-j)%len(ll)==len(ll)-1),'unmatched cyclic interface winding')
    ll=ll[j];p=polygon_pixels(poly,x,y);iou=float((p&comp).sum()/(p|comp).sum())
    need(iou>=MIN_IOU,'cue/rim pixel disagreement')
    need(np.isin(top[p],up).all() and np.isin(bot[p],dn).all(),'occluded or undersampled interface')
    need(np.max(np.ptp(poly,axis=0))<=4. and q[u,2].max()-q[l,2].min()<=2. and q[u,2].min()-q[l,2].max()>2*MARGIN,'separation or extent bounds')
    used=np.r_[u,l];touched=np.r_[up,dn]
    # Complete incident scope is derived, never granted authority.
    scope=np.flatnonzero(np.isin(s.faces,used).any(1))
    need(len(scope)<=MAX_SCOPE and not np.isin(scope,protected).any(),'protected or oversized normal halo')
    for i,near in zip(used,idx.tree.query_ball_point(s.positions[used],EPS*scale)):
        need(all(j==i for j in near),'coincident or near-coincident seam')
    clear=clear_prism(q,s.faces,touched,used,np.r_[ul,ll],poly,dv,ln,q)
    return dict(upper_faces=up.tolist(),lower_faces=dn.tolist(),upper_loop=ul.tolist(),paired_lower_loop=ll.tolist(),
        proposed_normal_scope=scope.tolist(),rim_xy=poly.tolist(),component_rim_iou=iou,clearance_candidates=clear,
        # Geometry bounds are NOT target range/depth.
        source_upper_z=[float(q[u,2].min()),float(q[u,2].max())],source_lower_z=[float(q[l,2].min()),float(q[l,2].max())])

def discover(s,p,upper,lower_native,gray):
    q,idx,protected=contract(s,p,upper,lower_native,gray);x,y=grid(p)
    lower=lower_native[:,::-1] # explicit opposite-camera horizontal mirror
    top,bot,grazing,work=raster(q,s.faces,x,y);occupied=(top>=0)&(bot>=0)
    known_source=occupied&~grazing
    unknown=(upper==UNKNOWN)|(lower==UNKNOWN)|grazing
    contradiction=((upper==BG)&(lower==FG))|((upper==FG)&(lower==BG))
    bg=occupied&((upper==BG)|(lower==BG))
    # Only a priority signal. Relative darkness is never a foreground mask.
    fg=upper==FG;med=float(np.median(gray[fg])) if fg.any() else None
    dark=occupied&fg&(gray<=min(100.,med-45)) if med is not None else np.zeros(upper.shape,bool)
    dark &= ~bg
    records=[];status='inspected'
    lab,n=label(bg|dark,structure=STRUCT)
    if n>MAX_COMPONENTS:status='component_budget_withheld'
    else:
        for j in range(1,n+1):
            c=lab==j;halo=binary_dilation(c,structure=STRUCT);yy,xx=np.where(c)
            kind='background_supported_candidate' if (c&bg).any() else 'appearance_only'
            r=dict(index=j,kind=kind,pixels=np.flatnonzero(c).tolist(),bounds=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],
                pixel_count=int(c.sum()),paired_background_pixels=int((c&(upper==BG)&(lower==BG)).sum()),dark_pixels=int((c&dark).sum()),
                status='unresolved',reason=None,interface=None)
            try:
                need(c.sum()>=MIN_PIXELS,'cue below pixel budget')
                need(not (c[0].any() or c[-1].any() or c[:,0].any() or c[:,-1].any()),'cue meets viewport edge')
                need(known_source[halo].all(),'cue meets source silhouette or grazing projection')
                need(not unknown[halo].any(),'reference or source pixels unavailable')
                need(not contradiction[halo].any(),'opposite mask disagreement')
                if kind=='background_supported_candidate':
                    need(((upper[c]==BG)&(lower[c]==BG)).all(),'mixed background and appearance cue')
                else:need(((upper[c]==FG)&(lower[c]==FG)).all(),'appearance cue not on paired foreground')
                r['interface']=interface(s,q,idx,protected,top,bot,c,x,y,p['scale'])
                r['status']='paired_rim_candidate';r['reason']='independent target observations still required'
            except ValueError as e:r['reason']=str(e)
            records.append(r)
    rec=dict(schema='ns21-discovery-v1',source_sha256=s.source_sha256,packet_sha256=digest(p),
        status=status,source_faces=len(s.faces),source_raster_pixels=int(occupied.sum()),source_grazing_pixels=int(grazing.sum()),raster_work=work,
        lineage=p['lineage'],independent_directions=1,unknown_pixels=int(unknown.sum()),opposite_conflict_pixels=int(contradiction.sum()),
        foreground_without_source_pixels=int(((upper==FG)&~occupied&~grazing).sum()),background_discrepancy_pixels=int(bg.sum()),
        median_foreground_gray=med,components_detected=n,components=records,preview_count=0,
        target_depth=None,physical_evidence=False,authorized=False)
    return rec|dict(sha256=digest(rec))

def verify(s,p,a,b,g,receipt,expected):
    need(receipt.get('sha256')==expected,'external discovery receipt pin')
    need(discover(s,p,a,b,g)==receipt,'discovery replay mismatch')
    return True
