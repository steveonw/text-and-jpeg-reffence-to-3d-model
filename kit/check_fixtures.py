"""Score frozen 09A.1 cases. This evaluator sees the answer key, unlike observe()."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.measure import euler_number

from fixture_views import N, digest, grid, images, manifest, observe, pair, project, write


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def topology(a):
    # Six-connected material, 26-connected air. For a solid, chi = C - H + V.
    components = int(ndimage.label(a)[1])
    air = np.pad(~a, 1, constant_values=True)
    cavities = int(ndimage.label(air, np.ones((3,)*3))[1])-1
    chi = int(euler_number(a, connectivity=1))
    return dict(components=components, cavities=cavities, euler=chi,
                tunnels=components+cavities-chi)


def clearance(a, family):
    """Largest centered even square passing the entire fixed gauge, in cells."""
    for r in range(1, 13):
        if family == 'plate':
            # Axial through-gauge at x=y=0, including both external surfaces.
            corridor = a[32-r:32+r, 32-r:32+r, 21:43]
        else:
            # Between the two middle fingers, x=1, z=0, 6 <= y < 21.
            corridor = a[33-r:33+r, 38:53, 32-r:32+r]
        if corridor.any():
            return 2*(r-1)
    return 24


def coverage(ref, trial):
    left, right = ref > 0, trial > 0
    shared = left & right
    return dict(missing=int((left & ~right).sum()), excess=int((right & ~left).sum()),
                shared=int(shared.sum()), union=int((left | right).sum()),
                depth_changed=int((shared & (ref != trial)).sum()))


def measurements(a, family):
    return dict(cells=int(a.sum()), clearance=clearance(a, family), **topology(a))


def check_images(folder, axis, truth, trial):
    require(json.loads((folder/'cameras.json').read_bytes()) == manifest(axis),
            'Invalid or split camera group')
    stats = {}
    for view in pair(axis):
        ref = project(truth, view)
        pred = project(trial, view)
        row = coverage(ref, pred)
        predicted = images(pred)
        for kind, image in images(ref).items():
            with Image.open(folder/f'{view}-{kind}.png') as im:
                require(im.format == 'PNG' and im.mode == 'L' and
                        np.array_equal(np.asarray(im), image), 'Observation differs from source')
            row[kind] = int((predicted[kind] != image).sum())
        stats[view] = row
    return stats


def case_score(folder, key, info):
    public = folder/'inspect'/key
    private = folder/'evaluate'/key
    family, axes = info['family'], info['axes']
    initial, extra = ('x', 'z') if family == 'plate' else ('z', 'x')
    require(axes == dict(inspect=initial, independent=extra, sealed='y'),
            'Overlapping or incorrect view groups')
    require(digest(public) == info['packet_sha256'], 'Packet changed')
    before = observe(public)
    trial, ref = grid(public/'candidate.npy'), grid(private/'truth.npy')
    delta = trial.astype('i1') - ref
    stored = np.load(private/'delta.npy', allow_pickle=False)
    require(stored.dtype == np.int8 and np.array_equal(delta, stored), 'Wrong signed defect map')
    clean = not delta.any()
    require(clean == (info['design'] == info['candidate']), 'Wrong control label')
    metrics = {}
    for split, axis in axes.items():
        p = public if split == 'inspect' else private/split
        metrics[split] = check_images(p, axis, ref, trial)
    for view, values in before['changed_pixels'].items():
        require(all(metrics['inspect'][view][k] == v for k, v in values.items()),
                'Public comparison differs')
    if clean:
        require(before['status'] == 'compatible' and all(
            sum(s[k] for k in ('missing', 'excess', 'depth_changed', 'clay')) == 0
            for grp in metrics.values() for s in grp.values()), 'Changed clean control')
    return dict(**info, clean=clean, observed=before['status'], views=metrics,
                extra_cells=int((delta > 0).sum()), missing_cells=int((delta < 0).sum()),
                truth_metrics=measurements(ref, family), candidate_metrics=measurements(trial, family))


def check_designs(folder, cases):
    """Match exact disk payloads, including candidates, before consulting labels."""
    groups, designs = {}, {}
    for key, row in cases.items():
        groups.setdefault(row['packet_sha256'], []).append(key)
        for label, path in [('design', folder/'evaluate'/key/'truth.npy'),
                            ('candidate', folder/'inspect'/key/'candidate.npy')]:
            name = row['family'], row[label]
            h = sha256(path.read_bytes()).hexdigest()
            require(designs.setdefault(name, h) == h, 'Inconsistent copies of one design')
    require(len(set(designs.values())) == 6, 'Expected six distinct solids')
    twins = []
    for keys in groups.values():
        if len(keys) < 2:
            continue
        require(len(keys) == 3 and sum(cases[k]['clean'] for k in keys) == 1,
                'Expected one clean and two damaged identical inputs')
        require(all(cases[k]['observed'] == 'compatible' for k in keys), 'Unexpected input evidence')
        # Compare a single new SOURCE observation across the possible worlds.
        # Candidate rerenders are deliberately absent from this calculation.
        view = cases[keys[0]]['axes']['independent']+'+'
        def pixels(key, kind):
            with Image.open(folder/'evaluate'/key/'independent'/f'{view}-{kind}.png') as im:
                return np.asarray(im)
        comparisons = []
        for i, a in enumerate(keys):
            for b in keys[i+1:]:
                diff = {s: int((pixels(a, s) != pixels(b, s)).sum()) for s in ('mask', 'clay')}
                require(sum(diff.values()) > 0, 'Independent source fails to disambiguate')
                comparisons.append(dict(designs=sorted([cases[a]['design'], cases[b]['design']]), **diff))
        twins.append(dict(cases=keys, independent_view=view, comparisons=comparisons))
    require(len(twins) == 3, 'Missing ambiguous input sets')
    return twins


def evaluate(folder):
    folder = Path(folder)
    index = json.loads((folder/'evaluate/index.json').read_bytes())
    info = index['cases']
    require(index['version'] == 1 and len(info) == 12 and
            set(info) == {p.name for p in (folder/'inspect').iterdir()} and
            set(info) | {'index.json'} == {p.name for p in (folder/'evaluate').iterdir()},
            'Incomplete fixture set')
    plates = ('solid', 'through', 'blind')
    expected = {('plate', a, b) for a in plates for b in plates}
    expected.update(('hand', 'intact', b) for b in ('intact', 'bridge', 'missing-thumb'))
    require({(r['family'], r['design'], r['candidate']) for r in info.values()} == expected,
            'Incorrect case matrix')
    cases = {key: case_score(folder, key, info[key]) for key in sorted(info)}
    twins = check_designs(folder, cases)
    totals = dict(cases=len(cases), controls=sum(r['clean'] for r in cases.values()),
                  visible_disagreements=sum(r['observed'] == 'disagreement' for r in cases.values()),
                  indistinguishable_groups=len(twins),
                  compatible_defects=sum(not r['clean'] and r['observed'] == 'compatible'
                                         for r in cases.values()))
    require(totals['visible_disagreements'] == 2 and totals['compatible_defects'] == 6,
            'Wrong initial observability')
    return dict(index, cases=cases, ambiguous=twins, summary=totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    start = perf_counter()
    report = evaluate(args.folder)
    write(args.report, report)
    print(report['summary'], f'in {perf_counter()-start:.3f} s')
