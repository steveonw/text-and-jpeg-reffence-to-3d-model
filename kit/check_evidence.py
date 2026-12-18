"""Freeze public predictions first. Only the score command opens the answer key."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from fixture_views import N, digest, grid, images, manifest, packet_digest, project, read_packet, write


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def run_one(packet, destination):
    """Launch only the public inspector, with neutral paths and an isolated Python import path."""
    scripts = ('fixture_views.py', 'fixture_evidence.py', 'evidence_overlay.py')
    require(packet.is_dir() and not packet.is_symlink(), 'Invalid packet')
    before = packet_digest(packet)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(packet, root/'packet')
        for name in scripts:
            shutil.copyfile(Path(__file__).with_name(name), root/name)
        command = ("import sys; sys.path.insert(0, '.'); from fixture_evidence import inspect; "
                   "inspect('packet', 'result')")
        subprocess.run([sys.executable, '-I', '-B', '-c', command], cwd=root, check=True)
        require(before == packet_digest(root/'packet') == packet_digest(packet), 'Input changed during inspection')
        shutil.copytree(root/'result', destination)
    return dict(input_sha256=before, output_sha256=digest(destination))


def freeze(inspect_dir, out):
    """No index, seed, reference or case labels are required to make predictions."""
    packets = sorted(inspect_dir.iterdir())
    require(packets and not out.resolve().is_relative_to(inspect_dir.resolve()), 'Invalid output or input')
    out.mkdir(parents=True, exist_ok=False)
    records = {p.name: run_one(p, out/p.name) for p in packets}
    write(out/'freeze.json', records)
    return file_hash(out/'freeze.json')


def verify(inspect_dir, frozen, expected_sha256):
    receipt = frozen/'freeze.json'
    require(file_hash(receipt) == expected_sha256, 'Freeze receipt has changed')
    rows = json.loads(receipt.read_bytes())
    require(set(rows) == {p.name for p in inspect_dir.iterdir()} and
            set(rows) | {'freeze.json'} == {p.name for p in frozen.iterdir()}, 'Wrong case set')
    for key, row in rows.items():
        require(digest(frozen/key) == row['output_sha256'], 'Prediction changed after freeze')
        require(packet_digest(inspect_dir/key) == row['input_sha256'], 'Input changed after freeze')
    return rows


def check_pixels(report, packet, candidate, source, axis):
    """Reproject each finding using the calibration vectors, separately from the tracer."""
    calibration = manifest(axis)
    require(report['calibration'] == calibration, 'Wrong camera calibration')
    _, _, observations = read_packet(packet)
    cameras = {c['id']: c for c in calibration['views']}
    clay = {v: images(project(candidate, v))['clay'] for v in cameras}
    remaining = {}
    for v in cameras:
        ref = observations[v]['clay']
        remaining[v] = (ref > 0) & (clay[v] > 0) & (ref != clay[v])
    dim = 'xyz'.index(axis)
    seen = set()
    relief = 0
    for entry in report['findings']:
        origin = entry['origin_xyz']
        require(len(origin) == 3 and origin[dim] == 0 and all(0 <= i < N for i in origin)
                and tuple(origin) not in seen, 'Invalid or repeated ray')
        seen.add(tuple(origin))
        line = list(origin)
        line[dim] = slice(None)
        actual = bool(source[tuple(line)].any())
        proposed = bool(candidate[tuple(line)].any())
        require(entry['cameras'].keys() == cameras.keys(), 'Incomplete camera trace')
        has_relief = False
        for view, cam in cameras.items():
            offset = np.asarray(origin) + .5 - N/2
            x, y = (int(N/2 + np.dot(offset, cam[k])) for k in ('right', 'down'))
            vote = entry['cameras'][view]
            changed = bool(remaining[view][y, x])
            require(vote == dict(pixel_xy=[x, y], foreground=actual,
                                 source_clay=int(observations[view]['clay'][y, x]),
                                 candidate_clay=int(clay[view][y, x]), relief_changed=changed),
                    'Pixel trace differs from observation')
            remaining[view][y, x] = False
            has_relief |= changed
        require(actual != proposed or has_relief, 'Unsupported finding')
        relief += int(has_relief)
    require(not any(r.any() for r in remaining.values()) and relief == report['relief_rays'],
            'Incomplete relief evidence')


def score_case(root, frozen, key, row, record):
    """Independently derive visible constraints from truth in XYZ, without projecting images."""
    packet = root/'inspect'/key
    result = frozen/key
    report = json.loads((result/'evidence.json').read_bytes())
    axis = row['axes']['inspect']
    dim = 'xyz'.index(axis)
    require(row['packet_sha256'] == record['input_sha256'] == report['packet_sha256'] and
            file_hash(packet/'candidate.npy') == report['candidate_sha256'] and
            report['direction_group'] == axis, 'Input identity mismatch')
    source = grid(root/'evaluate'/key/'truth.npy')
    candidate = grid(packet/'candidate.npy')
    clean = np.array_equal(source, candidate)
    require(clean == (row['design'] == row['candidate']), 'Bad control label')
    actual = np.load(result/'states.npy', allow_pickle=False)
    require(actual.shape == source.shape and actual.dtype == np.uint8, 'Invalid cell map')
    occupied = source.any(axis=dim, keepdims=True)
    proposed = candidate.any(axis=dim, keepdims=True)
    excess = candidate & ~occupied
    missing = occupied & ~proposed
    # The benchmark has complete, consistent source observations. All occupied
    # rays remain unresolved at cell level even when they match the candidate.
    expected = np.where(excess, 2, np.where(missing, 3, np.where(occupied, 0, 1)))
    require(np.array_equal(actual, expected), 'Cell constraints disagree with reference rays')
    extra_rays = int((proposed & ~occupied).sum())
    lost_rays = int(missing.sum())
    status = 'silhouette_disagreement' if extra_rays or lost_rays else 'compatible_unresolved'
    require(report['status'] == status and report['rays']['excess'] == extra_rays and
            report['rays']['possible_missing'] == lost_rays, 'Invalid diagnosis')
    require(report['rays']['conflict'] == report['rays']['unobserved'] == 0 and
            sum(report['rays'].values()) == N*N, 'Incomplete ray accounting')
    check_pixels(report, packet, candidate, source, axis)
    # Independently check the traced occupied intervals, including disjoint runs.
    traced = np.zeros_like(candidate)
    corridors = np.zeros_like(candidate)
    for entry in report['findings']:
        origin = entry['origin_xyz']
        line = list(origin)
        line[dim] = slice(None)
        projected = np.zeros(N, dtype=bool)
        for start, end in entry['candidate_spans']:
            require(0 <= start < end <= N, 'Invalid interval')
            projected[start:end] = True
        require(np.array_equal(projected, candidate[tuple(line)]), 'Bad candidate interval')
        if entry['constraint'] == 'excess':
            traced[tuple(line)] = projected
        elif entry['constraint'] == 'possible_missing':
            corridors[tuple(line)] = True
    require(np.array_equal(traced, excess) and np.array_equal(corridors, actual == 3),
            'Incomplete localized findings')
    losses = source & ~candidate
    return dict(design=row['design'], candidate=row['candidate'], clean=clean, status=status,
                extra_rays=extra_rays, missing_rays=lost_rays, relief_rays=report['relief_rays'],
                traced_excess_cells=int(excess.sum()), true_extra_cells=int((candidate & ~source).sum()),
                possible_missing_cells=int(corridors.sum()), true_missing_cells=int(losses.sum()),
                losses_inside_corridors=int((losses & corridors).sum()),
                losses_on_shared_rays=int((losses & proposed).sum()),
                **record)


def score(root, frozen, expected_sha256):
    records = verify(root/'inspect', frozen, expected_sha256)
    # The answer key is opened only after all frozen predictions have been checked.
    index = json.loads((root/'evaluate/index.json').read_bytes())
    require(len(records) == 12 and records.keys() == index['cases'].keys(), 'Expected the 09A.1 suite')
    rows, groups = {}, {}
    for key, record in records.items():
        rows[key] = score_case(root, frozen, key, index['cases'][key], record)
        groups.setdefault(record['input_sha256'], []).append(rows[key])
    ambiguous = [g for g in groups.values() if len(g) > 1]
    require(len(ambiguous) == 3, 'Missing ambiguity controls')
    for group in ambiguous:
        require(len(group) == 3 and sum(r['clean'] for r in group) == 1 and
                len({r['output_sha256'] for r in group}) == 1 and
                all(r['status'] == 'compatible_unresolved' for r in group),
                'Identical inputs must have identical unresolved predictions')
    summary = dict(cases=len(rows), clean_controls=sum(r['clean'] for r in rows.values()),
                   visible=sum(r['status'] == 'silhouette_disagreement' for r in rows.values()),
                   unresolved_errors=sum(not r['clean'] and r['status'] == 'compatible_unresolved'
                                         for r in rows.values()),
                   identical_groups=len(ambiguous), checked_cells=len(rows)*N**3,
                   distinct_rays=len(rows)*N**2)
    require((summary['clean_controls'], summary['visible'], summary['unresolved_errors']) == (4, 2, 6),
            'Unexpected fixture outcomes')
    return dict(version=1, seed=index['seed'], freeze_sha256=expected_sha256, summary=summary, cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    freeze_cmd = sub.add_parser('freeze')
    freeze_cmd.add_argument('inspect_dir', type=Path)
    freeze_cmd.add_argument('out', type=Path)
    score_cmd = sub.add_parser('score')
    score_cmd.add_argument('root', type=Path)
    score_cmd.add_argument('frozen', type=Path)
    score_cmd.add_argument('sha256')
    score_cmd.add_argument('report', type=Path)
    args = parser.parse_args()
    if args.action == 'freeze':
        print(freeze(args.inspect_dir, args.out))
    else:
        if args.report.exists() or any(args.report.resolve().is_relative_to(p.resolve())
                                       for p in (args.root, args.frozen)):
            parser.error('Use a fresh report path outside the suite and predictions')
        report = score(args.root, args.frozen, args.sha256)
        write(args.report, report)
        print(report['summary'])
