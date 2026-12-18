"""Audit Step 09A.0 body runs and evaluate frozen models. Never fit on evaluation data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from r2_trials import MODEL, RECIPES, sha

CASES = ('voxel-slack', 'signed-slack', 'voxel-zero', 'signed-zero')
MODELS = [name + suffix for name in CASES for suffix in (('', '-bias') if 'slack' in name else ('',))]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def read_support(lines):
    rows = [json.loads(line[8:]) for line in lines if line.startswith('support ')]
    require([r['camera'] for r in rows] == list(range(1, 9)), 'Incomplete camera audit')
    for r in rows:
        require(r['order_checks'] == 2, 'Missing permutation controls')
        require(all(type(n) is int and n >= 0 for n in r.values()), 'Invalid pixel count')
        require(r['legacy'] + r['added'] == r['paired'] + r['removed'], 'Inconsistent support')
        require(r['removed'] <= r['legacy'] and r['added'] <= r['paired'] and
                max(r['legacy']+r['added'], r['wrong_owner'], r['paired']+r['disputed']) <= r['core'],
                'Invalid support counts')
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'camera'}
    total['changed'] = total['removed'] + total['added']
    return dict(total=total, cameras=rows)


def compare_cells(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype == np.uint8, 'Mismatched packed grids')
    left, right = (np.unpackbits(x).astype(bool) for x in (a, b))
    return dict(legacy=int(left.sum()), paired=int(right.sum()), added=int((right & ~left).sum()),
                removed=int((left & ~right).sum()), changed=int((left != right).sum()),
                xor_sha256=sha256((a ^ b).tobytes()).hexdigest())


def bodies(old, new):
    builds = [read(d/'build.json') for d in (old, new)]
    for b in builds:
        require(b['group'] == 'paired' and b['models'] == MODELS, 'Expected a full paired build')
        require(b['inputs']['models/depth_anything_v2_small.onnx'] == MODEL, 'Depth weights changed')
    for key in ('inputs', 'versions', 'python'):
        require(builds[0][key] == builds[1][key], f'Mismatched {key}')
    runs = {}
    for case in CASES:
        method, slack = case.split('-')
        key = 'body-' + case
        head = 'head-' + case
        require(sha(old/(head+'.npz')) == sha(new/(head+'.npz')), 'Head changed')
        grids, hashes, arrays = [], [], []
        for folder, b, policy in zip((old, new), builds, ('legacy', 'paired'), strict=True):
            run = b['runs'][key]
            args = ['--method', method, '--tol', '1.5' if slack == 'slack' else '0',
                    '--miss', '0', *RECIPES['body']]
            # Historical 08G builds predate the policy switch.
            if 'depth_support' in run or policy == 'paired':
                require(run.get('depth_support') == policy, 'Wrong policy')
                args += ['--depth-support', policy]
            if policy == 'paired':
                args.append('--audit-support')
            require(run['args'] == args, 'Mismatched carving settings')
            grid = read(folder/(key+'_grid.json'))
            path = folder/(key+'_occ.npy')
            digest = sha(path)
            require(digest == run['occ_sha256'], 'Changed occupancy')
            occ = np.load(path, allow_pickle=False)
            require(occ.ndim == 1 and occ.size == (np.prod(grid['shape'])+7)//8 and
                    np.unpackbits(occ).sum() == run['voxels'], 'Invalid grid size or count')
            grids.append(grid)
            hashes.append(digest)
            arrays.append(occ)
        require(grids[0] == grids[1], 'Mismatched grid')
        log = (new/(key+'.log')).read_text().splitlines()
        runs[case] = dict(grid=grids[0], occupancy_sha256=dict(zip(('legacy', 'paired'), hashes)),
                          head_sha256=sha(new/(head+'.npz')), support=read_support(log),
                          cells=compare_cells(*arrays))
    return dict(inputs=builds[0]['inputs'], versions=builds[0]['versions'],
                python=builds[0]['python'], runs=runs)


def view_delta(ref, a, b):
    valid, left, right = map(np.isfinite, (ref, a, b))
    shared = valid & left & right
    require(shared.any(), 'Missing common depth')
    def error(depth):
        return float(np.mean(np.abs(depth[shared] - ref[shared]))*100)
    return dict(shared=int(shared.sum()), legacy_mae_pct=error(a), paired_mae_pct=error(b),
                lost=int((valid & left & ~right).sum()), recovered=int((valid & right & ~left).sum()))


def evaluate(old, new):
    # Imported here so the occupancy and support checks need only NumPy.
    import r2_audit as audit
    import r2_score as score
    refs, masks, hashes = audit.references()
    cameras = score.cameras()
    models = {}
    for key in MODELS:
        draws, states = [], {}
        for folder, version in ((old, 'legacy'), (new, 'paired')):
            path = folder/(key+'.npz')
            geom = audit.mesh(path)
            dist = audit.closest(refs, geom)
            draw, params = score.triangles(score.load_geometry(path), 'native')
            draws.append(draw)
            topology = audit.topology(*geom)
            states[version] = dict(sha256=sha(path), topology=topology,
                                   region_mae_pct={k:float(100*dist[m].mean()) for k,m in masks.items()})
        views = []
        for cam in cameras:
            source = score.PACK/'depth'/(cam['id']+'.png')
            ref = score.truth(source, cam)
            a, b = (draw(cam) for draw in draws)
            views.append(dict(id=cam['id'], reference_sha256=sha(source),
                              legacy=score.measure(ref, a), paired=score.measure(ref, b),
                              common=view_delta(ref, a, b)))
        for version, data in states.items():
            data['summary'] = score.summarize([v[version] for v in views])
            data['common_mae_pct'] = float(np.mean([v['common'][version+'_mae_pct'] for v in views]))
        models[key] = dict(**states, views=views)
        print('Evaluated', key, flush=True)
    return dict(renderer=params, region_depth_sha256=hashes, models=models)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('legacy', type=Path)
    p.add_argument('paired', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--evaluate', action='store_true', help='Score fixed models on the historical evaluation data')
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh report path')
    report = bodies(args.legacy, args.paired)
    if args.evaluate:
        report.update(evaluate(args.legacy, args.paired))
    with args.output.open('x') as out:
        json.dump(report, out, allow_nan=False, indent=2)
        out.write('\n')
