"""Optional right-handed rigid frame helper; coordinates are explicit, not inferred."""
import numpy as np
from scipy.spatial.transform import Rotation

def _points(points):
    p = np.asarray(points, dtype=float)
    if p.shape != (3,3) or not np.isfinite(p).all():
        raise ValueError("expected finite O,F,U points of shape (3,3)")
    return p

def basis(points):
    o, f, u = _points(points)
    f, u = f-o, u-o
    lf, lu = np.linalg.norm(f), np.linalg.norm(u)
    if min(lf, lu) <= 1e-12:
        raise ValueError("coincident orientation points")
    f = f/lf
    u = u - f*np.dot(u,f)
    if np.linalg.norm(u) <= 1e-6*lu:
        raise ValueError("collinear or nearly collinear orientation points")
    u /= np.linalg.norm(u)
    return np.column_stack((np.cross(u,f),u,f))

def frame(origin, front=(0,0,1), up=(0,1,0), span=.12):
    o,f,u = _points([origin,front,up])
    if not np.isfinite(span) or span <= 0:
        raise ValueError("span must be positive and finite")
    if min(np.linalg.norm(f),np.linalg.norm(u)) <= 1e-12:
        raise ValueError("zero direction")
    p = np.array([o,o+span*f/np.linalg.norm(f),o+span*u/np.linalg.norm(u)])
    basis(p)
    return p

def rigid_transform(source,target):
    s,d = _points(source),_points(target)
    r = basis(d) @ basis(s).T
    return r, d[0]-r@s[0]

def transform_points(points,r,t):
    return np.asarray(points,dtype=float) @ np.asarray(r).T + np.asarray(t)

def author_to_gltf(points):
    return np.asarray(points)[...,[0,2,1]]*np.array([1,1,-1])

def gltf_to_author(points):
    return np.asarray(points)[...,[0,2,1]]*np.array([1,-1,1])

def metadata(points,space,units="m"):
    p = _points(points); basis(p)
    if not space or not units: raise ValueError("space and units required")
    return {"version":1,"space":space,"units":units,
            "origin":p[0].tolist(),"front":p[1].tolist(),"up":p[2].tolist()}

def node_transform(r,t):
    r,t = np.asarray(r,float),np.asarray(t,float)
    if r.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(r).all() or not np.isfinite(t).all() or not np.allclose(r.T@r,np.eye(3),atol=1e-9) or not np.isclose(np.linalg.det(r),1,atol=1e-9):
        raise ValueError("not a proper finite rigid transform")
    return {"rotation":Rotation.from_matrix(r).as_quat().tolist(),"translation":t.tolist()}

def selftest():
    rng=np.random.default_rng(14)
    for _ in range(800):
        p=frame(rng.normal(size=3),rng.normal(size=3),rng.normal(size=3))
        r=Rotation.random(random_state=rng).as_matrix();t=rng.normal(size=3)
        d=transform_points(p,r,t)
        a,b=rigid_transform(p,d)
        assert np.allclose(a,r,atol=1e-10) and np.allclose(b,t,atol=1e-10)
        assert np.allclose(Rotation.from_quat(node_transform(a,b)["rotation"]).as_matrix(),r)
        assert np.allclose(gltf_to_author(author_to_gltf(p)),p)
    for p in ([[0,0,0],[0,0,0],[0,1,0]],[[0,0,0],[0,0,1],[0,0,2]]):
        try: basis(p)
        except ValueError: pass
        else: raise AssertionError("invalid points accepted")
    print("orientation self-test: 800 exact rigid transforms + invalid anchors passed")

if __name__=="__main__": selftest()
