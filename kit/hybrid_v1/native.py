"""Original Studio camera basis and C++ raster wrapper."""
import ctypes as ct, tempfile, subprocess
from pathlib import Path
import numpy as np

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)

def basis(yaw,pitch=0):
    t,p=np.radians([yaw,pitch])
    c,s=np.cos(t),np.sin(t)
    b,h=np.cos(p),np.sin(p)
    return np.array([[c,0,s],[-s*h,-b,c*h],[-s*b,h,c*b]],np.float32)

class Raster:
    def __init__(self):
        src=Path(__file__).resolve().with_name('raster.cpp')
        with tempfile.TemporaryDirectory() as tmp:
            lib=Path(tmp)/'raster.so'
            subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(lib)],check=True)
            self.draw=ct.CDLL(str(lib)).draw
            ptr=ct.c_void_p
            self.draw.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ct.c_int,ptr,ptr,ptr]
            self.draw.restype=None

    def __call__(self,q,faces,shape,colors=None):
        q=np.ascontiguousarray(q,np.float32)
        faces=np.ascontiguousarray(faces,np.uint32)
        if q.ndim!=2 or q.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3 or faces.max()>=len(q):
            raise ValueError("Invalid mesh indices")
        if not np.isfinite(q).all() or np.abs(q).max()>1e8:
            raise ValueError('Invalid projected coordinates. Check scale and units.')
        z=np.full(shape,-np.inf,np.float32)
        colorptr=imageptr=None
        if colors is not None:
            col=np.ascontiguousarray(colors,np.float32)
            if col.shape!=q.shape: raise ValueError('Vertex colors do not match geometry')
            im=np.full((*shape,3),230,np.uint8)
            colorptr,imageptr=col.ctypes.data,im.ctypes.data
        self.draw(shape[1],shape[0],q.ctypes.data,faces.ctypes.data,len(faces),z.ctypes.data,colorptr,imageptr)
        return z if colors is None else im

