"""Optional local inverse landmark UV transfer. Not a global unwrap or 3D reconstruction."""
import numpy as np
from scipy.spatial import Delaunay
from scipy.ndimage import map_coordinates, distance_transform_edt

def warp_map(U,V,uv,xy):
    """Return source pixel x/y and a validity mask for existing UV chart queries."""
    U,V,uv,xy=map(lambda v: np.asarray(v,float),(U,V,uv,xy))
    if U.shape!=V.shape or uv.ndim!=2 or uv.shape[1]!=2 or xy.shape!=uv.shape or len(uv)<3 or not all(np.isfinite(x).all() for x in (U,V,uv,xy)):
        raise ValueError("finite corresponding UV/source points and same-shaped queries required")
    if len(np.unique(uv,axis=0))!=len(uv) or np.linalg.matrix_rank(uv-uv.mean(0))<2:
        raise ValueError("UV landmarks must be distinct and non-collinear")
    tri=Delaunay(uv)
    q=np.column_stack((U.ravel(),V.ravel()));idx=tri.find_simplex(q)
    valid=idx>=0;tr=tri.transform[idx[valid]]
    b=np.einsum("nij,nj->ni",tr[:,:2,:],q[valid]-tr[:,2,:])
    weights=np.column_stack((b,1-b.sum(1)))
    out=np.zeros((len(q),2))
    out[valid]=np.einsum("nki,nk->ni",xy[tri.simplices[idx[valid]]],weights)
    return out[:,0].reshape(U.shape),out[:,1].reshape(U.shape),valid.reshape(U.shape)

def smooth(a):
    a=np.clip(a,0,1);return a*a*(3-2*a)

def texture_chart(rgb,uv,xy,mask,base,width=640,height=640,feather=18):
    """Top-left chart coordinates in [0,1]; source x/y in pixels.
    Mask is a source foreground bool array; base is RGB or a matching chart.
    Returns uint8 RGB. Preserve geometry, UV topology and source separately.
    """
    rgb=np.asarray(rgb,float);mask=np.asarray(mask,bool);base=np.asarray(base,float)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or mask.shape!=rgb.shape[:2] or not np.isfinite(rgb).all() or not np.isfinite(base).all():
        raise ValueError("finite RGB and matching source mask required")
    if width<1 or height<1 or feather<=0 or not np.isfinite(feather) or base.shape not in ((3,),(height,width,3)):
        raise ValueError("positive chart dimensions/feather and matching RGB base required")
    U,V=np.meshgrid((np.arange(width)+.5)/width,(np.arange(height)+.5)/height)
    x,y,valid=warp_map(U,V,uv,xy)
    valid &= (x>=0)&(x<=rgb.shape[1]-1)&(y>=0)&(y<=rgb.shape[0]-1)
    # Pad with false pixels so a full foreground mask still feathers at image edges.
    dist=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    alpha=smooth(map_coordinates(dist,[y,x],order=1,mode="constant",cval=0)/feather)*valid
    # Feather the chart's covered region too; leave uncovered areas at base.
    chart_dist=distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
    alpha*=smooth(chart_dist/feather)
    sample=np.stack([map_coordinates(rgb[...,k],[y,x],order=1,mode="nearest",prefilter=False) for k in range(3)],axis=-1)
    return np.clip(base+(sample-base)*alpha[...,None],0,255).astype(np.uint8)

def selftest():
    uv=np.array([[.1,.1],[.9,.1],[.9,.9],[.1,.9]])
    xy=uv@np.array([[30.,2.],[3.,40.]])+[5,6]
    U,V=np.meshgrid(np.linspace(0,1,41),np.linspace(0,1,41))
    x,y,valid=warp_map(U,V,uv,xy)
    q=np.stack([U,V],-1)@np.array([[30.,2.],[3.,40.]])+[5,6]
    assert np.allclose(x[valid],q[...,0][valid]) and np.allclose(y[valid],q[...,1][valid])
    src=np.zeros((64,64,3));src[...,0]=240
    result=texture_chart(src,uv,xy,np.ones((64,64),bool),[10,20,30],64,64,3)
    assert (result[0,0]==[10,20,30]).all() and (result[32,32]==[240,0,0]).all()
    try: warp_map(U,V,[uv[0],uv[0],uv[2]],xy[:3])
    except ValueError: pass
    else: raise AssertionError("duplicate UV accepted")
    print("UV self-test: affine mapping, valid coverage, mask blend and invalid landmarks passed")

if __name__=="__main__": selftest()
