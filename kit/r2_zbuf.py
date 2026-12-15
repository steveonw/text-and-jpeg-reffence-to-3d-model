import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import numpy as np
from scipy import ndimage
def mesh_points(V, F, n=3):
    """Dense samples on every triangle (barycentric grid, n steps per edge), so a z-buffer needs no widening."""
    pts = [V]
    for i in range(n + 1):
        for j in range(n + 1 - i):
            if (i, j) in [(0, 0), (n, 0), (0, n)]: continue
            a, b = i / n, j / n; pts.append(V[F[:, 0]] * (1 - a - b) + V[F[:, 1]] * a + V[F[:, 2]] * b)
    return np.concatenate(pts)
def zbuffer(P, cam, shape=(1280, 1280)):
    o, r, d, t = [np.array(cam[n], float) for n in ("origin", "right", "down", "toward_camera")]
    s = cam["pixels_per_unit"]; cx, cy = cam["centre_px"]
    u = np.floor(cx + s * ((P - o) @ r)).astype(int); v = np.floor(cy + s * ((P - o) @ d)).astype(int); z = (P - o) @ t
    ok = (u >= 0) & (v >= 0) & (u < shape[1]) & (v < shape[0])
    zb = np.full(shape, -np.inf); np.maximum.at(zb, (v[ok], u[ok]), z[ok])
    hole = ~np.isfinite(zb) & ndimage.binary_closing(np.isfinite(zb), iterations=1)   # pinholes only
    zb[hole] = ndimage.maximum_filter(zb, 3)[hole]
    return zb
