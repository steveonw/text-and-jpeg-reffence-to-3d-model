"""Build an offline reviewer page from public packets. Each packet is traced separately."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from evidence_overlay import image_panel, marks, rgb, COLORS
from fixture_evidence import pixel_indices, trace
from fixture_views import N, grid, pair


def encoded(a):
    return b64encode(a.tobytes()).decode('ascii')


def example(packet):
    report, _, panels = trace(packet)
    dim = 'xyz'.index(report['direction_group'])
    candidate = grid(packet/'candidate.npy')
    lines = np.moveaxis(candidate, dim, -1)
    views = {}
    for view in pair(report['direction_group']):
        row, col = pixel_indices(view)
        i, j = np.indices((N, N))
        xyz = np.empty((N, N, 2), 'u1')
        xyz[row, col] = np.stack([i, j], axis=-1)
        rays = np.empty_like(lines)
        rays[row, col] = lines
        source, model, states, relief = panels[view]
        ref = image_panel(source['clay'])
        ref[source['mask'] == 128] = rgb(COLORS['unobserved'])
        views[view] = dict(pics=[encoded(a) for a in
                           (ref, image_panel(model['clay']), marks(report, panels[view]))],
                           coordinates=encoded(xyz), spans=encoded(np.packbits(rays, axis=2)),
                           state=encoded(states), mask=encoded(source['mask']),
                           relief=encoded(relief.astype('u1')))
    plus = panels[report['direction_group']+'+'][2]
    priority = np.select([plus == i for i in (4, 2, 3, 5)], [5, 4, 3, 2],
                         default=panels[report['direction_group']+'+'][3].astype(int))
    if priority.any():
        y, x = np.where(priority == priority.max())
        k = len(x)//2
        point = [int(x[k]), int(y[k])]
    else:
        point = [32, 32]
    return dict(axis=report['direction_group'], views=views, point=point, rays=report['rays'],
                status=report['status'], relief=report['relief_rays'], cells=report['cells']['excess'],
                sha=report['candidate_sha256'])


def build(packets, output):
    if not packets or any(output.resolve().is_relative_to(p.resolve()) for p in packets):
        raise ValueError('Choose an output outside the input packets')
    data = [example(p) for p in packets]
    page = Path(__file__).with_name('evidence_viewer.html').read_text(encoding='utf-8')
    # Only schema-defined labels, hashes, numeric values and base64 are embedded.
    with output.open('x', encoding='utf-8', newline='\n') as f:
        f.write(page.replace('/*PACKETS*/', json.dumps(data, separators=(',', ':'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('packets', type=Path, nargs='+')
    args = parser.parse_args()
    build(args.packets, args.output)
