"""Local positive-inside signed-field carving. Coordinates are Z-up."""
import numpy as np
from scipy.ndimage import gaussian_filter

def grid(bounds, step):
    axes = [np.arange(lo,hi+step*.25,step,dtype='f4') for lo,hi in bounds]
    z,y,x = np.meshgrid(axes[2],axes[1],axes[0],indexing='ij',sparse=True)
    return axes, (x,y,z)

def ellipsoid(xyz, center, radius):
    return (1-np.sqrt(sum(((x-c)/r)**2 for x,c,r in zip(xyz,center,radius))))*min(radius)

def smooth_union(a,b,k):
    if k<=0: return np.maximum(a,b)
    h=np.maximum(k-np.abs(a-b),0)/k
    return np.maximum(a,b)+h*h*k*.25

def carve(stock, cutters, axes, smooth=.52):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    field=np.asarray(stock,dtype='f4').copy()
    if field.shape != tuple(len(a) for a in axes[::-1]): raise ValueError("Field shape does not match grid")
    n=int((field>0).sum())
    for cut in cutters: field=np.minimum(field,-np.asarray(cut,dtype='f4'))
    removed=n-int((field>0).sum())
    if smooth: field=gaussian_filter(field,smooth)
    if not np.isfinite(field).all() or not (field>0).any(): raise ValueError("Invalid or empty local stock")
    if any((np.take(field,[0,-1],axis=i)>=0).any() for i in range(3)):
        raise ValueError("Pad the grid: stock touches a boundary")
    cube=vtk.vtkImageData()
    cube.SetDimensions(*field.shape[::-1]);cube.SetOrigin(*[float(a[0]) for a in axes])
    cube.SetSpacing(*[float(a[1]-a[0]) for a in axes])
    cube.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(field).ravel(),deep=True))
    mc=vtk.vtkFlyingEdges3D();mc.SetInputData(cube);mc.SetValue(0,0);mc.Update()
    cl=vtk.vtkCleanPolyData();cl.SetInputConnection(mc.GetOutputPort());cl.Update()
    mesh=cl.GetOutput()
    if not mesh.GetNumberOfPolys(): raise ValueError("No carved surface")
    p=vtk_to_numpy(mesh.GetPoints().GetData()).copy()
    f=vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1,3).copy()
    e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);e.sort(1)
    cc=np.unique(e[:,0].astype('i8')*len(p)+e[:,1],return_counts=True)[1]
    return p,f,dict(stock_samples=n,removed_samples=removed,triangles=len(f),boundary_edges=int((cc==1).sum()),nonmanifold_edges=int((cc>2).sum()))
