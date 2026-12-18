"""Optional independent check of the 09A.1 voxel rays using CPU3D triangles."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fixture_views import AXES, N, calibration, grid, project, write
from render import engine_module


def mesh(a):
    """Outward-facing indexed quads on voxel boundaries, split into triangles."""
    eye = np.eye(3, dtype=int)
    quads = []
    for axis in range(3):
        i, j = eye[(axis+1) % 3], eye[(axis+2) % 3]
        pad = [(0, 0)]*3
        pad[axis] = (1, 1)
        delta = np.diff(np.pad(a.astype('i1'), pad), axis=axis)
        for sign in (-1, 1):
            p = np.argwhere(delta == sign)
            corners = np.array([i*0, i, i+j, j])
            if sign == 1:  # entering the solid
                corners = corners[::-1]
            quads.append(p[:, None, :] + corners)
    v, idx = np.unique(np.concatenate(quads).reshape(-1, 3), axis=0, return_inverse=True)
    f = idx.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    return v.astype('f4')/N-.5, f


def render_check(kit, a, vertices, faces, backend):
    cpu = kit.cpu3d
    arrays = (vertices, faces, np.ones_like(vertices))
    scene = cpu.build(kit.kai_scene(None, arrays=arrays))
    hits = 0
    for view in AXES:
        camera = cpu.calibrated_camera(calibration(view), N, N)
        inv, face = cpu.camera_pass(scene, camera, N, N, backend=backend)[-2:]
        inv = inv.reshape(N, N).astype(float)
        seen = inv > 0
        if not np.array_equal(seen, face.reshape(N, N) >= 0):
            raise ValueError(f'{view} inconsistent face coverage')
        ref = project(a, view)
        if not np.array_equal(seen, ref > 0):
            raise ValueError(f'{view} mask mismatch')
        signed = 1 - 1/inv[seen]
        if not np.allclose(signed, ref[seen]/N-.5, atol=1e-6, rtol=0):
            raise ValueError(f'{view} depth mismatch')
        hits += int(seen.sum())
    return hits


def audit(folder, backend, export=None):
    kit = engine_module()
    index = json.loads((folder/'evaluate/index.json').read_bytes())
    if export is not None:
        export.mkdir(parents=True, exist_ok=False)
    results = {}
    for key, row in index['cases'].items():
        name = row['candidate']
        if name in results:
            continue
        a = grid(folder/'inspect'/key/'candidate.npy')
        v, f = mesh(a)
        edges = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        if not np.all(counts == 2):
            raise ValueError(f'{name} has open or nonmanifold edges')
        hits = render_check(kit, a, v, f, backend)
        results[name] = dict(vertices=len(v), triangles=len(f), views=len(AXES),
                             depth_samples=hits, edge_incidence=2)
        if export is not None:
            with (export/(name+'.obj')).open('w', encoding='ascii', newline='\n') as obj:
                np.savetxt(obj, v, fmt='v %.8g %.8g %.8g')
                np.savetxt(obj, f+1, fmt='f %d %d %d')
    if len(results) != 6:
        raise ValueError('Expected six fixture meshes')
    return dict(backend=kit.cpu3d.native.resolve(backend), models=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--backend', choices=('numpy', 'native', 'auto'), default='auto')
    parser.add_argument('--export', type=Path, help='Write the six labeled OBJ meshes for review only')
    args = parser.parse_args()
    start = perf_counter()
    result = audit(args.folder, args.backend, args.export)
    write(args.report, result)
    print(result['backend'], 'passed in', round(perf_counter()-start, 3), 's')
