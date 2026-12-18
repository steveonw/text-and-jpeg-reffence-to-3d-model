"""Trace a single anonymous 09A.1 packet. No access to case names or scoring data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from fixture_views import AXES, N, packet_digest, images, manifest, pair, project, read_packet, write

# These describe constraints on the source. They are never an edited solid.
FOREGROUND, EMPTY, EXCESS, MISSING, CONFLICT, UNSEEN = range(6)
NAMES = ('foreground_unknown', 'observed_empty', 'excess', 'possible_missing',
         'conflict', 'unobserved')


def pixel_indices(view):
    """Index the image by the two remaining world axes, both increasing."""
    right, down, eye = AXES[view]
    free = [i for i in (1, 2, 3) if i != abs(eye)]
    ij = np.indices((N, N))

    def coordinate(a):
        t = ij[free.index(abs(a))]
        return t if a > 0 else N-1-t

    return coordinate(down), coordinate(right)


def spans(line):
    """Occupied intervals along the positive world axis, ends excluded."""
    edges = np.flatnonzero(np.diff(np.pad(line, 1)))
    return edges.reshape(-1, 2).tolist()


def trace(packet, probe=None):
    """Fuse opposite masks once. Shading can flag an observation, never a voxel."""
    folder = Path(packet)
    if folder.is_symlink():
        raise ValueError('Expected a standalone packet directory')
    before = packet_digest(folder)
    axis, candidate, source = read_packet(folder, allow_unknown=True)
    dim = 'xyz'.index(axis)
    lines = np.moveaxis(candidate, dim, -1)
    hit = lines.any(-1)
    views = pair(axis)
    pixels = {v: pixel_indices(v) for v in views}
    predicted = {v: images(project(candidate, v)) for v in views}
    masks = np.stack([source[v]['mask'][pixels[v]] for v in views])
    positive = (masks == 255).any(0)
    negative = (masks == 0).any(0)
    conflict = positive & negative
    unavailable = (masks == 128).sum(0)
    state = np.full(hit.shape, FOREGROUND, dtype='u1')
    state[negative] = EMPTY
    state[negative & hit] = EXCESS
    state[positive & ~hit] = MISSING
    state[conflict] = CONFLICT
    state[unavailable == 2] = UNSEEN

    # On an empty line only occupied candidate cells constitute excess.
    cells = np.broadcast_to(state[..., None], lines.shape).copy()
    cells[(state == EXCESS)[..., None] & ~lines] = EMPTY
    cells = np.moveaxis(cells, -1, dim).copy()

    stats, panels, shading = {}, {}, {}
    for i, v in enumerate(views):
        m = masks[i]
        rc = pixels[v]
        shading[v] = ((m == 255) & hit & ~conflict &
                      (source[v]['clay'][rc] != predicted[v]['clay'][rc]))
        stats[v] = dict(available=int((m != 128).sum()),
                        mask_disagreements=int(((m != 128) & ((m == 255) != hit)).sum()),
                        relief_on_shared_rays=int(shading[v].sum()))
        local = np.empty_like(state)
        local[rc] = state
        changed = np.empty_like(hit)
        changed[rc] = shading[v]
        panels[v] = (source[v], predicted[v], local, changed)
    relief = np.logical_or.reduce(list(shading.values()))

    def record(i, j):
        origin = [int(i), int(j)]
        origin.insert(dim, 0)
        observations = {}
        for q, v in enumerate(views):
            row, col = (int(a[i, j]) for a in pixels[v])
            known = masks[q, i, j] != 128
            observations[v] = dict(
                pixel_xy=[col, row], foreground=bool(masks[q, i, j]) if known else None,
                source_clay=int(source[v]['clay'][row, col]) if known else None,
                candidate_clay=int(predicted[v]['clay'][row, col]),
                relief_changed=bool(shading[v][i, j]))
        return dict(origin_xyz=origin, candidate_spans=spans(lines[i, j]),
                    constraint=NAMES[state[i, j]], cameras=observations)

    flagged = (state >= EXCESS) | relief | (unavailable > 0)
    finds = [record(i, j) for i, j in np.argwhere(flagged)]
    counts = {name: int((state == i).sum()) for i, name in enumerate(NAMES)}
    if conflict.any():
        status = 'conflicting_observations'
    elif counts['excess'] or counts['possible_missing']:
        status = 'silhouette_disagreement'
    elif relief.any():
        status = 'relief_disagreement'
    elif unavailable.any():
        status = 'incomplete_observation'
    else:
        status = 'compatible_unresolved'

    report = dict(version=1, packet_sha256=before,
                  candidate_sha256=sha256((folder/'candidate.npy').read_bytes()).hexdigest(),
                  calibration=manifest(axis), direction_group=axis, status=status,
                  rays=counts, single_view_rays=int((unavailable == 1).sum()),
                  relief_rays=int(relief.sum()), views=stats,
                  cell_codes={str(i): n for i, n in enumerate(NAMES)},
                  cells={name: int((cells == i).sum()) for i, name in enumerate(NAMES)},
                  findings=finds)
    if probe is not None:
        if len(probe) != 3 or any(type(i) is not int or not 0 <= i < N for i in probe):
            raise ValueError('Expected three integer cell coordinates in 0..63')
        point = list(probe)
        point.pop(dim)
        report['probe'] = dict(xyz=list(probe), constraint=NAMES[cells[tuple(probe)]],
                               candidate_occupied=bool(candidate[tuple(probe)]), ray=record(*point))
    if before != packet_digest(folder):
        raise ValueError('Packet changed during inspection')
    return report, cells, panels


def inspect(packet, out, probe=None):
    from evidence_overlay import overlay
    packet, out = Path(packet), Path(out)
    if out.resolve().is_relative_to(packet.resolve()):
        raise ValueError('Output must be separate from the inspector input')
    report, cells, panels = trace(packet, probe)
    out.mkdir(parents=True, exist_ok=False)
    write(out/'evidence.json', report)
    np.save(out/'states.npy', cells, allow_pickle=False)
    overlay(report, panels).save(out/'overlay.png')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cell', type=int, nargs=3, metavar=('X', 'Y', 'Z'))
    args = parser.parse_args()
    result = inspect(args.packet, args.output, args.cell)
    print(json.dumps({k: result[k] for k in ('status', 'rays', 'cells', 'relief_rays', 'probe')
                      if k in result}, indent=2))
