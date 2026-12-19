"""Geometry-locked RGB previews for a narrow rigid, packed RGBA GLB contract.

No geometry inference, image registration, target depth, or repair authorization.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import struct
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from controlled_skinning_glb import _read, _rigid, _access


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ColorSource:
    raw: bytes
    rgba: np.ndarray
    positions: np.ndarray
    faces: np.ndarray
    offset: int

    @property
    def rgb(self):
        return self.rgba[:, :3]

    @property
    def sha256(self):
        return digest(self.raw)


def _extensions(value):
    if isinstance(value, dict):
        return bool({'extensions', 'extensionsUsed', 'extensionsRequired'} & value.keys()) or any(_extensions(v) for v in value.values())
    if isinstance(value, list):
        return any(_extensions(v) for v in value)
    return False


def load_color(path, expected_sha256=None):
    d, binary, raw = _read(path)
    require(expected_sha256 is None or digest(raw) == expected_sha256, 'source SHA mismatch')
    require(not _extensions(d) and not any(d.get(k) for k in ('materials', 'textures', 'images')), 'unsupported material or extension')
    pos, faces, attrs = _rigid(d, binary)
    require('COLOR_0' in attrs, 'no color accessor')
    ai = attrs['COLOR_0']
    a = d['accessors'][ai]
    b = d['bufferViews'][a['bufferView']]
    rgba = _access(d, binary, ai, kind=('VEC4',), components=(5121,), normalized=True)
    require(a.get('normalized') is True and len(rgba) == len(pos), 'packed normalized RGBA required')
    off, size = b.get('byteOffset', 0), b['byteLength']
    require(a.get('byteOffset', 0) == 0 and b.get('byteStride', 4) == 4 and size == 4*len(pos), 'dedicated packed color view required')
    require(sum(x.get('bufferView') == a['bufferView'] for x in d['accessors']) == 1, 'aliased accessor')
    for j, v in enumerate(d['bufferViews']):
        if j != a['bufferView']:
            start = v.get('byteOffset', 0)
            require(start + v['byteLength'] <= off or start >= off + size, 'overlapping color view')
    require(np.all(rgba[:, 3] == 255), 'opaque RGBA required')
    for key, values in [('min', rgba.min(0)), ('max', rgba.max(0))]:
        require(key not in a or a[key] == values.tolist(), 'stale color extrema')
    for ar in (rgba, pos, faces):
        ar.flags.writeable = False
    return ColorSource(raw, rgba, pos, faces, 28+struct.unpack_from('<I', raw, 12)[0]+off)


def scope_array(scope, n):
    s = np.asarray(scope)
    require(s.dtype == np.bool_ and s.shape == (n,), 'boolean vertex scope required')
    return s


def protect_extrema(rgb, scope):
    s = scope_array(scope, len(rgb)).copy()
    s[np.r_[rgb.argmin(0), rgb.argmax(0)]] = False
    return s


def candidate_bytes(source, rgb, editable):
    rgb = np.asarray(rgb)
    s = scope_array(editable, len(source.rgb))
    require(rgb.shape == source.rgb.shape and rgb.dtype == np.uint8, 'matching uint8 RGB required')
    require(np.array_equal(rgb[~s], source.rgb[~s]), 'out-of-scope RGB edit')
    require(np.array_equal(rgb.min(0), source.rgb.min(0)) and np.array_equal(rgb.max(0), source.rgb.max(0)), 'changed RGB extrema')
    rgba = source.rgba.copy()
    rgba[:, :3] = rgb
    out = bytearray(source.raw)
    out[source.offset:source.offset+rgba.size] = rgba.tobytes()
    return bytes(out)


def audit_candidate(source, path, editable):
    other = load_color(path)
    require(other.raw == candidate_bytes(source, other.rgb, editable), 'non-RGB or metadata changed')
    return {'vertices': len(source.rgb), 'triangles': len(source.faces),
            'rgb_vertices_changed': int(np.any(other.rgb != source.rgb, axis=1).sum()),
            'rgb_bytes_changed': int((other.rgb != source.rgb).sum()),
            'non_rgb_bytes_changed': 0, 'geometry_locked': True,
            'source_sha256': source.sha256, 'candidate_sha256': other.sha256,
            'authorized': False}


def export(source, rgb, editable, path):
    with Path(path).open('xb') as f:
        f.write(candidate_bytes(source, rgb, editable))
    return audit_candidate(source, path, editable)


def fit_colors(original, ids, bary, target, weight, editable, mode='ridge', ridge=.35):
    """Fit residuals from explicitly supplied visible-source correspondences.

    A mass-lumped diagonal proposal or regularized least-squares proposal.
    Neither invents colors on unsupported vertices.
    """
    c, i, b, t, w = map(np.asarray, (original, ids, bary, target, weight))
    require(c.ndim == 2 and c.shape[1] == 3 and c.dtype == np.uint8, 'bad source colors')
    s = protect_extrema(c, editable)
    require(i.ndim == 2 and i.shape[1] == 3 and i.dtype.kind in 'iu' and np.all((i>=0)&(i<len(c))), 'bad triangle IDs')
    require(b.shape == i.shape and t.shape == (len(i),3) and w.shape == (len(i),), 'bad sample shape')
    require(all(np.isfinite(x).all() for x in (b,t,w)) and np.all(b >= -1.1e-5) and np.allclose(b.sum(1),1,atol=3e-5) and np.all((t>=0)&(t<=255)) and np.all(w>=0), 'bad sample values')
    require(mode in ('diagonal','ridge') and np.isfinite(ridge) and ridge>0, 'bad recipe')
    b = np.maximum(b.astype(float),0)
    b /= b.sum(1)[:,None]
    # Only editable columns of the fixed barycentric operator participate.
    valid = s[i] & (b>0) & (w[:,None]>0)
    support = np.unique(i[valid])
    if not len(support):
        return c.copy()
    mapped = np.full(len(c),-1,dtype=np.int64)
    mapped[support] = np.arange(len(support))
    row, col = np.where(valid)
    a = coo_matrix((b[row,col], (row,mapped[i[row,col]])), shape=(len(i),len(support))).tocsr()
    residual = t - np.sum(b[:,:,None]*c[i],axis=1)
    mass = np.asarray(a.T @ w).ravel()
    rhs = a.T @ (w[:,None]*residual)
    if mode == 'diagonal':
        delta = rhs / ((1+ridge)*mass[:,None])
    else:
        lhs = a.T @ a.multiply(w[:,None]) + diags(ridge*mass)
        delta = spsolve(lhs.tocsc(),rhs)
    require(np.isfinite(delta).all(), 'nonfinite solution')
    out = c.copy()
    out[support] = np.clip(np.rint(c[support].astype(float)+delta),c.min(0),c.max(0)).astype(np.uint8)
    return out


def assess_region(baseline, candidate, minimum_gain=.05, max_view_regression=.75):
    require(baseline.keys()==candidate.keys() and bool(baseline), 'view mismatch or empty evaluation')
    require(np.isfinite(minimum_gain) and minimum_gain>=0 and np.isfinite(max_view_regression) and max_view_regression>=0, 'bad gate')
    for k,(n,m) in baseline.items():
        n2,m2 = candidate[k]
        require(type(n) is int and n>0 and n==n2 and np.isfinite([m,m2]).all() and 0<=m<=255 and 0<=m2<=255, 'bad fixed evaluation support')
    total = sum(n for n,m in baseline.values())
    a = sum(n*m for n,m in baseline.values())/total
    b = sum(n*m for n,m in candidate.values())/total
    gain = (a-b)/a if a else 0.
    worst = max(candidate[k][1]-baseline[k][1] for k in baseline)
    return dict(pixels=total,baseline_mae=a,candidate_mae=b,relative_gain=gain,
                worst_view_regression=worst,passes=bool(gain>=minimum_gain and worst<=max_view_regression),authorized=False)
