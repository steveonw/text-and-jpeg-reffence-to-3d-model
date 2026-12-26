"""Optional parameterized character refinements; author local frame, metres.
Positive-inside distance-like fields, not metric distances, topology or rigging certificates.
No global remeshing or default EDT. Keep the existing four construction methods.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, map_coordinates
from scipy.spatial.transform import Rotation
from orientation import basis, frame, node_transform


def compact(a,b=0):
    """C2 compact polynomial; zero outside elliptical support."""
    return np.maximum(1-np.asarray(a)**2-np.asarray(b)**2,0)**3


def front_relief(theta,z,features):
    """Physical radial offsets for angular loft rings. theta=0 is front (-Y).
    Each (theta0, height, half_angle, half_height, offset_m) is design-specific.
    Signed offset: positive relief, negative recess; angular wrap supported.
    Use paired features only when the design calls for symmetry.
    """
    theta,z=np.broadcast_arrays(theta,z)
    result=np.zeros(theta.shape,float)
    for t,h,a,b,amp in features:
        if not np.isfinite([t,h,a,b,amp]).all() or min(a,b)<=0 or a>np.pi:
            raise ValueError("invalid compact relief support")
        d=(theta-t+np.pi)%(2*np.pi)-np.pi
        result+=amp*compact(d/a,(z-h)/b)
    return result


def shaped_palm_top(x,y,base,lobes,depth_center=0,depth_scale=.015,dorsal_bias=.2):
    """Shape the distal palm endpoint; z grows toward the fingers; +Y dorsal.
    lobes=(x_center, half_width, rise_m), deliberately separated valleys.
    Do not add bulky balls around each knuckle or blend neighboring shafts.
    """
    if depth_scale<=0 or not 0<=dorsal_bias<=1:
        raise ValueError("positive depth scale and bias in [0,1]")
    x,y=np.broadcast_arrays(x,y)
    lift=np.zeros(x.shape,float)
    for c,w,h in lobes:
        if w<=0 or h<0: raise ValueError("positive lobe width and nonnegative rise")
        lift=np.maximum(lift,h*compact((x-c)/w))
    dorsal=np.clip(.5+(y-depth_center)/depth_scale,0,1)
    return base+lift*((1-dorsal_bias)+dorsal_bias*dorsal)


def quintic(a):
    a=np.clip(a,0,1)
    return a*a*a*(10+a*(-15+6*a))


def cubic_union(a,b,k):
    """Positive-inside cubic smooth union with scalar/array strength; hard max at k=0."""
    a,b,k=np.broadcast_arrays(a,b,k)
    if np.any(k<0): raise ValueError("blend widths must be nonnegative")
    q=np.maximum(k-np.abs(a-b),0)/np.maximum(k,1e-20)
    return np.maximum(a,b)+k*q**3/6


def digit_root_union(palm,digits,xyz):
    """Combine each digit with the unchanged palm, not with other digits.
    digits: iterable (positive_inside_field, root_xyz, direction_xyz,
                     root_blend_width_m, support_length_m, transition_length_m).
    Construct each digit's tapered sections/joints separately; use one padded local grid.
    The max of pair-local fillets preserves shaft separation IF the authored fields do.
    """
    result=np.asarray(palm).copy()
    for field,root,direction,k,end,fade in digits:
        root,direction=np.asarray(root,float),np.asarray(direction,float)
        length=np.linalg.norm(direction)
        if root.shape!=(3,) or direction.shape!=(3,) or not np.isfinite([*root,*direction,k,end,fade]).all() or length<=0 or k<0 or end<=0 or not 0<fade<=end:
            raise ValueError("invalid digit anchor or support")
        unit=direction/length
        along=sum((x-c)*d for x,c,d in zip(xyz,root,unit))
        strength=k*quintic((end-along)/fade)
        result=np.maximum(result,cubic_union(palm,field,strength))
    return result


def wrist_roll(points,angle_deg):
    """Return proper rotation and pivot-compensated translation in points' coordinate space.
    O/F/U: wrist, palm direction point, finger direction point. For an already
    baked mesh use transform_points or node_transform ONLY when node space matches.
    For a neutral mesh roll the target frame, then use orientation.rigid_transform.
    """
    p=np.asarray(points,float);B=basis(p)
    o=p[0];R=Rotation.from_rotvec(B[:,1]*np.radians(angle_deg)).as_matrix()
    T=o-R@o
    return R,T


def roll_frame(points,angle_deg):
    p=np.asarray(points,float);R,T=wrist_roll(p,angle_deg)
    return p@R.T+T


def feathered_face(rgb,mask,x,y,base,angular_weight=1.,shade_correction=0.,feather_px=16.,blur_px=15.):
    """Sample an already aligned inverse chart (x,y in source pixels).
    Mask only valid skin, not hair, background or clothing. Use landmark
    alignment before this step (e.g., uv_local.warp_map); set angular_weight=0
    for uncovered pixels. Remove a controlled fraction of mask-normalized
    low-frequency source color, strongest at sides; hold eye/nose/mouth landmarks.
    RGB and base are sRGB 0..255; output uint8. No inferred back-face projection.
    """
    rgb,x,y,base=map(lambda a:np.asarray(a,float),(rgb,x,y,base))
    mask=np.asarray(mask,bool)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or mask.shape!=rgb.shape[:2] or x.shape!=y.shape or base.shape not in ((3,),x.shape+(3,)) or min(feather_px,blur_px)<=0 or not all(np.isfinite(v).all() for v in (rgb,x,y,base,angular_weight,shade_correction)):
        raise ValueError("valid RGB, source mask, paired chart and positive feather/blur required")
    w,c=np.broadcast_to(angular_weight,x.shape),np.broadcast_to(shade_correction,x.shape)
    if np.any((w<0)|(w>1)|(c<0)|(c>1)): raise ValueError("weights must be in [0,1]")
    def sample(im):
        return map_coordinates(im,[y,x],order=1,mode='constant',cval=0,prefilter=False)
    dist=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    a=np.clip(sample(dist)/feather_px,0,1);a=a*a*(3-2*a)*w
    denom=gaussian_filter(mask.astype(float),blur_px,mode='constant')
    low=np.stack([sample(gaussian_filter(rgb[...,j]*mask,blur_px,mode='constant')/np.maximum(denom,1e-8)) for j in range(3)],-1)
    raw=np.stack([sample(rgb[...,j]) for j in range(3)],-1)
    corrected=raw+c[...,None]*(base-low)
    return np.clip(base+a[...,None]*(corrected-base),0,255).astype('u1')


def selftest():
    assert compact(0,0)==1 and compact(1,0)==0 and compact(2,0)==0
    assert np.allclose(front_relief([0,.3,1],.15,[(0,.15,.4,.02,.005)])[2],0)
    top=shaped_palm_top(np.array([-.02,0,.02]),np.zeros(3),.07,[(-.02,.009,.01),(.02,.009,.01)])
    assert top[1]==.07 and top[0]>top[1] and top[2]>top[1]
    x,y,z=np.meshgrid(np.linspace(-.05,.05,91),np.linspace(-.02,.02,37),np.linspace(0,.16,115),indexing='ij',sparse=True)
    palm=np.minimum(.037-np.sqrt(x*x+y*y),.070-z)
    a=.008-np.sqrt((x-.015)**2+y*y+np.maximum(z-.14,0)**2+np.maximum(.052-z,0)**2)
    b=.008-np.sqrt((x+.015)**2+y*y+np.maximum(z-.14,0)**2+np.maximum(.052-z,0)**2)
    result=digit_root_union(palm,[(a,(.015,0,.052),(0,0,1),.010,.036,.022),(b,(-.015,0,.052),(0,0,1),.010,.036,.022)],(x,y,z))
    far=z.ravel()>.10
    assert np.allclose(result[:,:,far],np.maximum.reduce([palm[:,:,far],a[:,:,far],b[:,:,far]]))
    assert (result[len(x)//2,len(y.ravel())//2,far]<0).all()
    f=frame([.28,.94,.02],[0,0,1],[.15,-.99,0]);R,T=wrist_roll(f,68);q=roll_frame(f,68)
    assert np.allclose(q[0],f[0]) and np.allclose(q[2],f[2])
    assert np.allclose(basis(q)[:,2],R@basis(f)[:,2]) and np.linalg.det(R)>.9999
    assert np.allclose(node_transform(R,T)['translation'],T)
    rgb=np.tile([180.,120,80],(32,32,1));rgb[10:22,10:22]=[210,140,100];mask=np.ones((32,32),bool);mask[:4]=False
    X,Y=np.meshgrid(np.arange(32),np.arange(32))
    a=feathered_face(rgb,mask,X,Y,[170,110,75],1,.4,4,3)
    assert a.shape==rgb.shape and np.all(a[0]==[170,110,75]) and a[16,16,0]>170
    print('character refinements: compact support, palm valleys, shaft separation, wrist pivot and texture feather passed')


if __name__=='__main__': selftest()
