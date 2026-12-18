"""Append a controlled translation-only rest skeleton and quaternion clips to a rigid GLB.

Deliberately a narrow export contract, not an arbitrary glTF converter. Source
geometry accessors, views, index order, mesh attributes and original BIN bytes
are preserved. The output is a fresh GLB; the original is never overwritten.
No mesh processing, inferred articulation, or retopology takes place here.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


_DTYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=0):
    _need(type(value) is int and value >= minimum, f'{name}: invalid integer')
    return value


def _get(items, index, label):
    _need(isinstance(items, list), f'{label}: missing list')
    _need(type(index) is int and 0 <= index < len(items), f'{label}: index out of range')
    return items[index]


def _read(path):
    """Parse two-chunk GLB v2; reject external buffers and unsupported chunks."""
    raw = Path(path).read_bytes()
    _need(len(raw) >= 28, 'truncated GLB')
    magic, version, length = struct.unpack_from('<4sII', raw)
    _need((magic, version, length) == (b'glTF', 2, len(raw)), 'invalid GLB v2 header')
    n, t = struct.unpack_from('<I4s', raw, 12)
    _need(t == b'JSON' and n % 4 == 0 and 28+n <= len(raw), 'invalid GLB JSON chunk')
    try:
        def strict_constant(value):
            raise ValueError(f'invalid JSON constant {value}')
        d = json.loads(raw[20:20+n], parse_constant=strict_constant)
    except (ValueError, UnicodeError) as e:
        raise ValueError('invalid GLB JSON') from e
    _need(isinstance(d, dict) and isinstance(d.get('asset'), dict)
          and d['asset'].get('version') == '2.0', 'not glTF 2.0')
    for label in ('nodes', 'scenes', 'meshes', 'accessors', 'buffers', 'bufferViews', 'skins', 'animations'):
        if label in d:
            _need(isinstance(d[label], list) and all(isinstance(item, dict) for item in d[label]),
                  f'{label}: expected array of objects')
    m, t = struct.unpack_from('<I4s', raw, 20+n)
    _need(t == b'BIN\0' and m % 4 == 0 and 28+n+m == len(raw), 'expected one GLB BIN chunk')
    binary = raw[28+n:]
    buffers = d.get('buffers')
    _need(isinstance(buffers, list) and len(buffers) == 1, 'expected one embedded buffer')
    buffer = buffers[0]
    _need('uri' not in buffer, 'external buffer unsupported')
    declared = _integer(buffer.get('byteLength'), 'buffer byteLength', 1)
    _need(0 <= len(binary)-declared <= 3, 'GLB buffer length mismatch')
    _need(not any(binary[declared:]), 'nonzero BIN padding')
    _need(not d.get('extensionsRequired'), 'required glTF extensions unsupported')
    return d, binary, raw


def _access(d, binary, index, *, kind=None, components=None, normalized=False):
    """Read raw accessor bytes with independent range and stride checks."""
    a = _get(d.get('accessors'), index, 'accessor')
    _need(isinstance(a, dict) and 'sparse' not in a and 'extensions' not in a,
          'sparse or extended accessor unsupported')
    k, c = a.get('type'), a.get('componentType')
    _need(isinstance(k, str) and type(c) is int and k in _WIDTHS and c in _DTYPES,
          'unsupported accessor type')
    _need(kind is None or k in kind, 'unexpected accessor shape')
    _need(components is None or c in components, 'unexpected accessor component type')
    norm = a.get('normalized', False)
    _need(type(norm) is bool and (normalized or not norm) and not (norm and c == 5126),
          'unexpected normalized accessor')
    if k == 'MAT4':
        _need(c == 5126, 'only float MAT4 supported')
    count = _integer(a.get('count'), 'accessor count', 1)
    v = _get(d.get('bufferViews'), a.get('bufferView'), 'bufferView')
    _need(isinstance(v, dict) and v.get('buffer') == 0 and 'extensions' not in v,
          'unsupported bufferView')
    offset = _integer(v.get('byteOffset', 0), 'bufferView byteOffset')
    length = _integer(v.get('byteLength'), 'bufferView byteLength', 1)
    extra = _integer(a.get('byteOffset', 0), 'accessor byteOffset')
    _need(offset+length <= d['buffers'][0]['byteLength'], 'bufferView outside buffer')
    dtype = np.dtype(_DTYPES[c]); width = _WIDTHS[k]; packed = dtype.itemsize * width
    stride = _integer(v.get('byteStride', packed), 'bufferView byteStride', 1)
    _need(stride >= packed and stride % dtype.itemsize == 0 and extra % dtype.itemsize == 0
          and (offset+extra) % dtype.itemsize == 0, 'misaligned accessor')
    if 'byteStride' in v:
        _need(4 <= stride <= 252 and stride % 4 == 0, 'invalid explicit byteStride')
    _need(extra + (count-1)*stride + packed <= length, 'accessor outside bufferView')
    values = np.ndarray((count, width), dtype=dtype, buffer=binary, offset=offset+extra,
                        strides=(stride, dtype.itemsize)).copy()
    if c == 5126:
        _need(np.isfinite(values).all(), 'nonfinite accessor data')
    return values


def _identity(node):
    identity = {'translation': [0, 0, 0], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1],
                'matrix': np.eye(4).ravel().tolist()}
    if 'matrix' in node:
        _need(not any(k in node for k in ('translation', 'rotation', 'scale')),
              'node mixes matrix and TRS')
    for key, expected in identity.items():
        if key in node:
            try:
                array = np.asarray(node[key], float)
                same = array.shape == (len(expected),) and np.array_equal(array, expected)
            except (TypeError, ValueError):
                same = False
            _need(same, 'nonidentity mesh transform unsupported')


def _geometry(d, binary, *, skinned):
    """Check and extract one indexed triangle primitive without reordering it."""
    meshes = d.get('meshes')
    _need(isinstance(meshes, list) and len(meshes) == 1, 'expected one mesh')
    mesh = meshes[0]
    _need('weights' not in mesh and 'extensions' not in mesh, 'morph or extended mesh unsupported')
    primitives = mesh.get('primitives')
    _need(isinstance(primitives, list) and len(primitives) == 1 and isinstance(primitives[0], dict),
          'expected one primitive')
    p = primitives[0]
    _need(type(p.get('mode', 4)) is int and p.get('mode', 4) == 4, 'only TRIANGLES mode supported')
    _need('indices' in p and 'targets' not in p and 'extensions' not in p,
          'expected indexed primitive without morph targets or extensions')
    attrs = p.get('attributes')
    _need(isinstance(attrs, dict) and 'POSITION' in attrs, 'POSITION required')
    allowed = {'POSITION', 'NORMAL', 'COLOR_0'}
    if skinned:
        allowed |= {'JOINTS_0', 'WEIGHTS_0'}
        _need({'JOINTS_0', 'WEIGHTS_0'} <= attrs.keys(), 'missing skin attributes')
    _need(attrs.keys() <= allowed, 'pre-rigged or unsupported vertex attribute')
    pos = _access(d, binary, attrs['POSITION'], kind=('VEC3',), components=(5126,))
    idx = _access(d, binary, p['indices'], kind=('SCALAR',), components=(5121, 5123, 5125)).ravel()
    _need(len(idx) % 3 == 0 and np.all(idx < len(pos)), 'invalid triangle indices')
    if 'NORMAL' in attrs:
        normals = _access(d, binary, attrs['NORMAL'], kind=('VEC3',), components=(5126,))
        _need(len(normals) == len(pos), 'NORMAL count mismatch')
    if 'COLOR_0' in attrs:
        colors = _access(d, binary, attrs['COLOR_0'], kind=('VEC3', 'VEC4'),
                         components=(5121, 5123, 5126), normalized=True)
        ca = d['accessors'][attrs['COLOR_0']]
        _need(len(colors) == len(pos), 'COLOR_0 count mismatch')
        _need(ca['componentType'] == 5126 or ca.get('normalized') is True,
              'integer COLOR_0 must be normalized')
        if ca['componentType'] == 5126:
            _need(np.all((colors >= 0) & (colors <= 1)), 'invalid float COLOR_0')
    return pos, idx.reshape(-1, 3), attrs


def _rigid(d, binary):
    _need(not d.get('skins') and not d.get('animations'), 'source is already rigged or animated')
    nodes, scenes = d.get('nodes'), d.get('scenes')
    _need(isinstance(nodes, list) and len(nodes) == 1 and nodes[0].get('mesh') == 0,
          'expected one rigid mesh node')
    _need(isinstance(scenes, list) and len(scenes) == 1 and scenes[0].get('nodes') == [0]
          and d.get('scene', 0) == 0, 'expected one scene with the mesh as root')
    node = nodes[0]
    _need(not any(k in node for k in ('skin', 'weights', 'extensions', 'camera'))
          and not node.get('children'), 'unsupported rigid node or pre-rigged source')
    _identity(node)
    return _geometry(d, binary, skinned=False)


def read_rigid_mesh(path):
    """Read POSITION (N,3), triangle indices (F,3) in original accessor order."""
    d, binary, _ = _read(path)
    positions, faces, _ = _rigid(d, binary)
    return positions, faces


def _real_array(value, label):
    try:
        original = np.asarray(value)
        _need(original.dtype.kind in 'fiu', f'{label}: expected real numeric array')
        result = np.asarray(original, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f'{label}: invalid real numeric array') from e
    _need(np.isfinite(result).all(), f'{label}: nonfinite data')
    return result


def _skeleton(joint_names, joints, parents):
    _need(not isinstance(joint_names, (str, bytes)), 'joint_names must be a sequence of names')
    try:
        names = list(joint_names)
    except TypeError as e:
        raise ValueError('joint_names must be a sequence of names') from e
    count = len(names)
    _need(1 <= count <= 65536 and all(isinstance(n, str) and n.strip() for n in names)
          and len(set(names)) == count, 'expected 1–65536 distinct nonempty joint names')
    joints = _real_array(joints, 'joints')
    _need(joints.shape == (count, 3), 'joints must have shape (J,3)')
    parents = np.asarray(parents)
    _need(parents.shape == (count,) and parents.dtype.kind in 'iu' and parents[0] == -1,
          'parents must be an integer vector with root at index 0')
    _need(np.all((parents[1:] >= 0) & (parents[1:] < np.arange(1, count))),
          'parent must precede child; exactly one root')
    parents = parents.astype(np.int64)
    local = joints.copy()
    local[1:] -= joints[parents[1:]]
    with np.errstate(over='ignore', invalid='ignore'):
        local32 = local.astype('<f4')
        joints32 = joints.astype('<f4')
    _need(np.isfinite(local32).all() and np.isfinite(joints32).all(), 'joint translations outside float32')
    # Global rest matrices have identity rotation/scale; inverse translations are -joint centers.
    inverse = np.repeat(np.eye(4)[None], count, axis=0)
    inverse[:, :3, 3] = -joints
    return names, parents, local, inverse.transpose(0, 2, 1).reshape(count, 16)


def _weights(weights, vertices, joints):
    dense = _real_array(weights, 'weights')
    _need(dense.shape == (vertices, joints), 'weights must have shape (N,J)')
    _need(np.all(dense >= 0), 'weights must be nonnegative')
    nonzero = dense > 0
    counts = nonzero.sum(axis=1)
    _need(np.all(counts > 0), 'every vertex must have a positive weight')
    _need(np.all(counts <= 4), 'more than four nonzero influences; refuse to drop weight')
    # Deterministic ordering by joint ID; zero padding refers to joint 0.
    row, col = np.nonzero(nonzero)
    slot = np.arange(len(row)) - np.repeat(np.cumsum(counts)-counts, counts)
    joints_out = np.zeros((vertices, 4), dtype='<u2')
    weight64 = np.zeros((vertices, 4), dtype=np.float64)
    joints_out[row, slot] = col
    weight64[row, slot] = dense[row, col]
    weight64 /= weight64.max(axis=1, keepdims=True)
    weight64 /= weight64.sum(axis=1, keepdims=True)
    output = weight64.astype('<f4')
    _need(np.all(output[row, slot] > 0), 'positive skin weights underflowed float32; refuse to drop weight')
    return joints_out, output


def _clips(clips, count):
    _need(isinstance(clips, Mapping) and bool(clips), 'at least one animation clip required')
    for name, data in clips.items():
        _need(isinstance(name, str) and name.strip(), 'clip name must be nonempty string')
        _need(isinstance(data, (tuple, list)) and len(data) == 2, 'clip must contain (times, quaternions)')
        times = _real_array(data[0], 'clip times')
        q = _real_array(data[1], 'clip quaternions')
        _need(times.ndim == 1 and len(times)>0 and np.all(times>=0) and np.all(np.diff(times)>0),
              'clip times must be nonnegative, strictly increasing seconds')
        _need(q.shape == (len(times), count, 4), 'quaternions must have shape (T,J,4) xyzw')
        with np.errstate(over='ignore', invalid='ignore'):
            t = times.astype('<f4')
        _need(np.isfinite(t).all() and np.all(np.diff(t)>0), 'clip times not distinct finite float32 seconds')
        scale = np.max(np.abs(q), axis=2, keepdims=True)
        _need(np.all(scale>0), 'zero quaternion')
        q = q / scale
        q /= np.linalg.norm(q, axis=2, keepdims=True)
        # q and -q encode the same rotation; maintain one continuous sign choice.
        for frame in range(1, len(q)):
            flip = np.sum(q[frame] * q[frame-1], axis=1) < 0
            q[frame, flip] *= -1
        yield name, t, q.astype('<f4')


def _append(d, binary, values, kind, component, *, target=None, bounds=False):
    while len(binary)%4:
        binary.append(0)
    payload = np.ascontiguousarray(values, dtype=np.dtype(_DTYPES[component])).tobytes()
    view = dict(buffer=0, byteOffset=len(binary), byteLength=len(payload))
    if target is not None:
        view['target'] = target
    view_index = len(d['bufferViews'])
    d['bufferViews'].append(view)
    binary.extend(payload)
    accessor = dict(bufferView=view_index, byteOffset=0, componentType=component,
                    count=len(values), type=kind)
    if bounds:
        flat = np.asarray(values).reshape(len(values), -1)
        accessor['min'] = flat.min(axis=0).tolist()
        accessor['max'] = flat.max(axis=0).tolist()
    index = len(d['accessors'])
    d['accessors'].append(accessor)
    return index


def _encode(d, binary):
    d['buffers'][0]['byteLength'] = len(binary)
    doc = json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    doc += b' ' * (-len(doc)%4)
    payload = bytes(binary) + b'\0' * (-len(binary)%4)
    return (struct.pack('<4sII', b'glTF', 2, 28+len(doc)+len(payload)) +
            struct.pack('<I4s', len(doc), b'JSON') + doc +
            struct.pack('<I4s', len(payload), b'BIN\0') + payload)


def export_skin(source_path, output_path, joint_names, joints, parents, weights, clips):
    """Export fresh GLB, append a skin and clips, return validated JSON-compatible metadata.

    - joint_names: J unique names; joints: (J,3) global rest centers; parents:
      integer (J,), root=-1 and each parent index lower than its child.
    - weights: dense (N,J), row-positive, nonnegative, <=4 nonzero per row;
      normalized, never pruned. N is the source accessor's vertex count/order.
    - clips: mapping name -> (times[T] in seconds, local xyzw quaternions[T,J,4]).
      Rest joint rotations are identity. The mesh and skeleton are scene siblings.
    All newly authored numeric accessors are little-endian and four-byte aligned.
    """
    source_path, output_path = Path(source_path), Path(output_path)
    if output_path.resolve() == source_path.resolve() or output_path.exists():
        raise FileExistsError('output must be a new path, never overwrite source or output')
    d, original, raw = _read(source_path)
    p, faces, attrs = _rigid(d, original)
    names, parents, local, inverse = _skeleton(joint_names, joints, parents)
    js, ws = _weights(weights, len(p), len(names))
    animations = list(_clips(clips, len(names)))
    binary = bytearray(original)  # preserve even the source BIN padding
    d['nodes'][0]['skin'] = 0
    children = [[] for _ in names]
    for i in range(1, len(names)):
        children[parents[i]].append(i+1)
    for i, name in enumerate(names):
        node = dict(name=name, translation=local[i].tolist())
        kids = children[i]
        if kids:
            node['children'] = kids
        d['nodes'].append(node)
    d['scenes'][0]['nodes'].append(1)
    d['skins'] = [dict(joints=list(range(1, len(names)+1)), skeleton=1,
                       inverseBindMatrices=_append(d, binary, inverse, 'MAT4', 5126))]
    attrs['JOINTS_0'] = _append(d, binary, js, 'VEC4', 5123, target=34962)
    attrs['WEIGHTS_0'] = _append(d, binary, ws, 'VEC4', 5126, target=34962)
    d['animations'] = []
    for name, times, q in animations:
        ti = _append(d, binary, times, 'SCALAR', 5126, bounds=True)
        samplers, channels = [], []
        for i in range(len(names)):
            qi = _append(d, binary, q[:, i, :], 'VEC4', 5126)
            samplers.append(dict(input=ti, output=qi, interpolation='LINEAR'))
            channels.append(dict(sampler=i, target=dict(node=i+1, path='rotation')))
        d['animations'].append(dict(name=name, samplers=samplers, channels=channels))
    _need(bytes(binary[:len(original)]) == original, 'internal source BIN preservation error')
    encoded = _encode(d, binary)
    # 'xb' prevents overwrites, including resolution races or pre-existing symlinks.
    with output_path.open('xb') as stream:
        stream.write(encoded)
    try:
        summary = validate_skin(output_path)
        _, saved_binary, _ = _read(output_path)
        _need(saved_binary[:len(original)] == original, 'saved source BIN prefix mismatch')
    except Exception:
        output_path.unlink()
        raise
    summary.update(source_sha256=hashlib.sha256(raw).hexdigest(), original_bin_bytes=len(original),
                   original_bin_sha256=hashlib.sha256(original).hexdigest(),
                   source_bin_prefix_preserved=True)
    return summary


def validate_skin(path):
    """Read the actual GLB independently; raise ValueError on an invalid controlled skin.

    This is a semantic check of this module's narrow format, not a claim of
    conformance for arbitrary glTF assets or an artistic deformation check.
    Matrix data is decoded in glTF column-major order; rest global transforms
    are reconstructed from the node hierarchy and multiplied by those matrices.
    """
    d, binary, raw = _read(path)
    pos, faces, attrs = _geometry(d, binary, skinned=True)
    nodes, skins, scenes = d.get('nodes'), d.get('skins'), d.get('scenes')
    _need(isinstance(nodes, list) and isinstance(skins, list) and len(skins) == 1,
          'expected one skin and a node hierarchy')
    skin = skins[0]
    joint_ids = skin.get('joints')
    _need(isinstance(joint_ids, list) and 1 <= len(joint_ids) <= 65536 and
          all(type(i) is int and 0 <= i < len(nodes) for i in joint_ids)
          and len(set(joint_ids)) == len(joint_ids), 'invalid skin joint index list')
    j = len(joint_ids)
    mesh_nodes = [i for i, node in enumerate(nodes) if 'mesh' in node]
    _need(len(mesh_nodes) == 1 and len(nodes) == j+1, 'expected one mesh and only joint nodes')
    mesh = mesh_nodes[0]; mesh_node = nodes[mesh]
    _need(mesh not in joint_ids and mesh_node.get('mesh') == 0 and mesh_node.get('skin') == 0
          and not mesh_node.get('children'), 'invalid skinned mesh node')
    _identity(mesh_node)
    root = skin.get('skeleton')
    _need(root == joint_ids[0], 'skin skeleton must be its first joint')
    _need(isinstance(scenes, list) and len(scenes) == 1 and d.get('scene', 0) == 0
          and scenes[0].get('nodes') in ([mesh, root], [root, mesh]),
          'mesh and skeleton must be scene siblings')
    # Decode parent links from child lists, rather than from the inputs to the writer.
    joint_index = {nid: i for i, nid in enumerate(joint_ids)}
    parents = np.full(j, -1, dtype=int)
    local = np.zeros((j, 3), dtype=float)
    names = []
    for i, nid in enumerate(joint_ids):
        node = nodes[nid]
        _need(not any(k in node for k in ('matrix', 'mesh', 'skin', 'camera', 'weights', 'extensions')),
              'unsupported joint node data')
        _need(node.get('rotation', [0,0,0,1]) == [0,0,0,1]
              and node.get('scale', [1,1,1]) == [1,1,1], 'nonidentity joint rest rotation/scale')
        t = _real_array(node.get('translation', [0,0,0]), 'joint translation')
        _need(t.shape == (3,), 'joint translation shape')
        local[i] = t
        name = node.get('name')
        _need(isinstance(name, str) and name.strip(), 'joint name missing')
        names.append(name)
        children = node.get('children', [])
        _need(isinstance(children, list), 'invalid joint children')
        for child in children:
            _need(type(child) is int and child in joint_index, 'invalid joint child')
            c = joint_index[child]
            _need(c > i and parents[c] == -1, 'unordered, duplicated or cyclic joint hierarchy')
            parents[c] = i
    _need(len(set(names)) == j and parents[0] == -1 and np.all(parents[1:] >= 0),
          'skeleton must have exactly one root and unique names')
    global_rest = np.repeat(np.eye(4)[None], j, axis=0)
    for i, parent in enumerate(parents):
        transform = np.eye(4)
        transform[:3, 3] = local[i]
        global_rest[i] = global_rest[parent] @ transform if parent >= 0 else transform
    flat = _access(d, binary, skin.get('inverseBindMatrices'), kind=('MAT4',), components=(5126,))
    _need(len(flat) == j, 'inverse bind matrix count mismatch')
    matrices = np.stack([row.reshape(4,4,order='F') for row in flat]).astype(float)
    _need(np.array_equal(matrices[:, :3, :3], np.broadcast_to(np.eye(3), (j,3,3)))
          and np.array_equal(matrices[:, 3, :], np.tile([0,0,0,1], (j,1))),
          'invalid inverse bind matrix layout or nontranslation matrix')
    bind_error = float(np.max(np.abs(global_rest @ matrices-np.eye(4))))
    bind_scale = max(1., float(np.max(np.abs(global_rest[:, :3, 3]))))
    _need(np.isfinite(bind_error) and bind_error <= 3e-6*bind_scale, 'inverse bind matrix does not match reconstructed rest pose')
    js = _access(d, binary, attrs['JOINTS_0'], kind=('VEC4',), components=(5123,))
    ws = _access(d, binary, attrs['WEIGHTS_0'], kind=('VEC4',), components=(5126,))
    _need(len(js) == len(ws) == len(pos) and np.all(js < j), 'skin attribute count or joint index out of range')
    _need(np.all((ws >= 0) & (ws <= 1)), 'invalid skin weights')
    totals = ws.astype(float).sum(axis=1)
    weight_error = float(np.max(np.abs(totals - 1)))
    _need(weight_error <= 1e-6, 'skin weights do not sum to one')
    for a in range(4):
        for b in range(a+1, 4):
            _need(not np.any((js[:,a]==js[:,b]) & (ws[:,a]>0) & (ws[:,b]>0)),
                  'duplicate positive influence for one joint')
    _need(np.all(js[ws == 0] == 0), 'zero weight padding must reference joint 0')
    animations = d.get('animations')
    _need(isinstance(animations, list) and bool(animations), 'missing animation clips')
    clips = {}
    max_quat_error = 0.
    min_quat_dot = 1.
    for animation in animations:
        name = animation.get('name')
        _need(isinstance(name, str) and name.strip() and name not in clips, 'invalid/duplicate animation name')
        channels, samplers = animation.get('channels'), animation.get('samplers')
        _need(isinstance(channels, list) and isinstance(samplers, list) and len(channels) == len(samplers) == j
              and all(isinstance(item, dict) for item in channels+samplers),
              'clip must have one sampler and channel for every joint')
        targets, used, times = set(), set(), None
        local_error, local_dot = 0., 1.
        for channel in channels:
            target = channel.get('target', {})
            _need(isinstance(target, dict), 'invalid animation target')
            nid = target.get('node')
            _need(type(nid) is int and nid in joint_index and nid not in targets and target.get('path') == 'rotation',
                  'duplicate or invalid rotation animation target')
            targets.add(nid)
            si = channel.get('sampler')
            sampler = _get(samplers, si, 'animation sampler')
            _need(si not in used and sampler.get('interpolation') == 'LINEAR', 'invalid animation sampler')
            used.add(si)
            ti = sampler.get('input')
            t = _access(d, binary, ti, kind=('SCALAR',), components=(5126,)).ravel()
            _need(np.all(t>=0) and np.all(np.diff(t)>0), 'invalid animation time sequence')
            a = d['accessors'][ti]
            _need(a.get('min') == [float(t[0])] and a.get('max') == [float(t[-1])],
                  'animation time bounds mismatch')
            if times is None:
                times = t
            else:
                _need(np.array_equal(t, times), 'clip channels must use identical times')
            q = _access(d, binary, sampler.get('output'), kind=('VEC4',), components=(5126,)).astype(float)
            _need(len(q) == len(t), 'animation quaternion count mismatch')
            err = float(np.max(np.abs(np.linalg.norm(q, axis=1)-1)))
            dot = float(np.min(np.sum(q[1:]*q[:-1], axis=1))) if len(q)>1 else 1.
            _need(err <= 1e-6 and dot >= -1e-7, 'unnormalized or sign-discontinuous animation quaternions')
            local_error = max(local_error, err); local_dot = min(local_dot, dot)
        clips[name] = dict(frames=len(times), start_seconds=float(times[0]), end_seconds=float(times[-1]),
                           duration_seconds=float(times[-1]-times[0]), channels=len(channels),
                           max_quaternion_norm_error=local_error, min_adjacent_quaternion_dot=local_dot)
        max_quat_error = max(max_quat_error, local_error)
        min_quat_dot = min(min_quat_dot, local_dot)
    return dict(vertices=len(pos), faces=len(faces), indices=int(faces.size), joint_count=j,
                joint_names=names, parents=parents.tolist(), rest_joint_centers=global_rest[:, :3, 3].tolist(),
                clips=clips, max_bind_error=bind_error, max_weight_sum_error=weight_error,
                max_nonzero_influences=int(np.max(np.count_nonzero(ws, axis=1))),
                max_quaternion_norm_error=max_quat_error, min_adjacent_quaternion_dot=min_quat_dot,
                bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
