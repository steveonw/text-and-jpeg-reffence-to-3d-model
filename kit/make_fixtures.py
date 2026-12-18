"""Build a reproducible 09A.1 benchmark. Give an inspector ONE anonymous packet."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from fixture_views import N, digest, save_views, write

SEED = 901


def plate(radius, floor):
    """Three designs with identical external dimensions. Bore parallel to Z."""
    x, y, z = np.ogrid[:N, :N, :N]
    x, y, z = (t - (N-1)/2 for t in (x, y, z))
    corner = np.maximum(abs(x)-22, 0)**2 + np.maximum(abs(y)-16, 0)**2
    solid = (corner <= 5**2) & (abs(z) < 10)
    bore = x*x + y*y < radius**2
    return {'solid': solid, 'through': solid & ~bore,
            'blind': solid & ~(bore & (z > -10+floor))}


def hand(web_y):
    """Rounded palm, wrist, four fingers and a thumb. XYZ lengths are in cells."""
    x, y, z = np.ogrid[:N, :N, :N]
    xyz = [t - (N-1)/2 for t in (x, y, z)]

    def capsule(start, end, r):
        d = np.subtract(end, start)
        w = [a-b for a, b in zip(xyz, start)]
        s = np.clip(sum(a*b for a, b in zip(w, d))/np.dot(d, d), 0, 1)
        return sum((a-s*b)**2 for a, b in zip(w, d)) <= r*r

    x, y, z = xyz
    palm = np.maximum(abs(x-1)-14, 0)**2 + np.maximum(abs(y+7)-7, 0)**2 + z*z <= 5.5**2
    palm |= capsule((1, -23, 0), (1, -12, 0), 6.5)
    for x0, tip in [(-14, 17), (-4, 24), (6, 26), (16, 20)]:
        palm |= capsule((x0, 0, 0), (x0, tip, 0), 3.45)
    intact = palm | capsule((-14, -9, 0), (-25, 3, 0), 4.3)
    bridge = capsule((-4, web_y, 0), (6, web_y, 0), 2.25)
    return {'intact': intact, 'bridge': intact | bridge, 'missing-thumb': palm}


def generate(out, seed=SEED):
    """All case labels, design names, seed and corruptions stay on the scoring side."""
    start = perf_counter()
    rng = np.random.Generator(np.random.PCG64(seed))
    radius, floor, web_y = (int(rng.integers(*bounds)) for bounds in [(7, 10), (5, 9), (11, 17)])
    plates, hands = plate(radius, floor), hand(web_y)
    cases = [('plate', ref, trial) for ref in plates for trial in plates]
    cases += [('hand', 'intact', trial) for trial in hands]
    ids = [rng.bytes(8).hex() for _ in cases]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate case identifier')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    index = {}
    for key, (family, ref, trial) in zip(ids, cases):
        designs = plates if family == 'plate' else hands
        source, candidate = designs[ref], designs[trial]
        initial, extra = ('x', 'z') if family == 'plate' else ('z', 'x')
        public = out/'inspect'/key
        private = out/'evaluate'/key
        save_views(public, source, initial)
        np.save(public/'candidate.npy', candidate, allow_pickle=False)
        save_views(private/'independent', source, extra)
        save_views(private/'sealed', source, 'y')
        np.save(private/'truth.npy', source, allow_pickle=False)
        # The voxel delta is the exact defect location, including the sign.
        np.save(private/'delta.npy', candidate.astype('i1')-source, allow_pickle=False)
        index[key] = dict(family=family, design=ref, candidate=trial,
                          axes=dict(inspect=initial, independent=extra, sealed='y'),
                          packet_sha256=digest(public))
    write(out/'evaluate/index.json', dict(version=1, seed=seed, cases=index,
          parameters=dict(radius=radius, floor=floor, web_y=web_y)))
    return perf_counter()-start


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    print(f'Built fixtures in {generate(args.out, args.seed):.3f} s')
