"""Time three fresh 09A.1 directories. Compare their entire contents and scores."""
import argparse
from hashlib import sha256
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import PIL
import scipy
import skimage

from check_fixtures import evaluate
from fixture_raster import audit
from fixture_views import write
from make_fixtures import generate, SEED


def inventory(folder):
    h = sha256()
    count = 0
    for p in sorted(folder.rglob('*')):
        if p.is_file():
            h.update(p.relative_to(folder).as_posix().encode()+b'\0'+sha256(p.read_bytes()).digest())
            count += 1
    return dict(files=count, sha256=h.hexdigest())


def benchmark(native):
    trials = []
    backends = ['numpy', 'native'] if native else ['numpy']
    for _ in range(3):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'run'
            times = dict(build=generate(folder))
            start = perf_counter()
            report = evaluate(folder)
            times['evaluate'] = perf_counter()-start
            write(Path(tmp)/'score.json', report)
            models = {}
            for backend in backends:
                start = perf_counter()
                raster = audit(folder, backend)
                times[backend] = perf_counter()-start
                if raster['backend'] != backend or (models and raster['models'] != models):
                    raise ValueError('Backend unavailable or raster comparisons differ')
                models = raster['models']
            current = dict(tree=inventory(Path(tmp)), models=models, summary=report['summary'])
            if trials and current != first:
                raise ValueError('Generated files, scores or raster counts differ')
            first = current
            trials.append({k: round(v*1000, 2) for k, v in times.items()})
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    pillow=PIL.__version__, skimage=skimage.__version__)
    return dict(**first, seed=SEED, versions=versions, timings_ms=trials,
                backends=backends, pixels_per_backend=6*6*64*64, depth_tolerance=1e-6,
                depths_per_backend=sum(r['depth_samples'] for r in models.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    write(args.output, benchmark(args.native))
