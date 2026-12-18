"""09A.14 experimental action-aware acquisition and evidence-only review.

The initial plan freezes a four-reading prefix; its remaining suggestions are
provisional. Submit actual calibrated first-hit replies to 'follow', then
submit replies for the complete frozen follow-up to 'review'. The final edit
uses only the actual replies and the fixed selective split verifier. The
counterfactual codes in a plan are never source measurements.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from action_acquisition import POLICIES, PREFIX, plan, hypotheses
from comparative_brush import KIND, candidates, context, load_case
from fixture_edits import hash_grid, json_hash, range_ray
from fixture_hypotheses import require
from fixture_views import AXES, write
from selective_brush import CAP, search


def read(path):
    return json.loads(Path(path).read_bytes())


def separate(case, out):
    out = Path(out)
    require(not out.resolve().is_relative_to(Path(case).resolve()),
            'Separate output required')
    return out


def create(case, out, data):
    with separate(case, out).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def check_initial(case, r):
    require(type(r) is dict and r.get('policy') in POLICIES and
            type(r.get('available')) is list, 'Invalid initial plan')
    _, b, _, s = load_case(case)
    v, i = hypotheses(b, s)
    require(json_hash(r) == json_hash(plan(case, r['available'], r['policy'], v, i)),
            'Stale or changed initial measurement request')
    return v, i


def read_source(path):
    z = read(path)
    require(type(z) is dict and set(z) == {'version', 'kind', 'samples'} and
            type(z['version']) is int and z['version'] == 1 and z['kind'] == KIND and
            type(z['samples']) is list, 'Bad exact calibrated reply schema')
    for sample in z['samples']:
        range_ray(sample)
    return z


def start(case, policy, views, out):
    _, b, _, s = load_case(case)
    v, i = hypotheses(b, s)
    r = plan(case, views, policy, v, i)
    create(case, out, r)
    return r


def follow(case, initial, prefix_source, out):
    r = read(initial)
    v, i = check_initial(case, r)
    z = read_source(prefix_source)
    require(len(z['samples']) == PREFIX, 'Expected four source replies')
    q = plan(case, r['available'], r['policy'], v, i,
             r['rays'][:PREFIX], z['samples'])
    create(case, out, q)
    return q


def export(case, initial, source, out, followup=None, prefix_source=None):
    r = read(initial)
    v, i = check_initial(case, r)
    z = read_source(source)
    require((followup is None) == (prefix_source is None),
            'Supply both frozen follow-up and prefix source, or neither')
    if followup is not None:
        pref = read_source(prefix_source)
        require(len(pref['samples']) == PREFIX, 'Bad calibrated prefix')
        require(z['samples'][:PREFIX] == pref['samples'], 'Changed prefix source replies')
        q = read(followup)
        expected = plan(case, r['available'], r['policy'], v, i,
                        r['rays'][:PREFIX], pref['samples'])
        require(json_hash(q) == json_hash(expected), 'Stale or changed follow-up')
        r = q
    require(len(z['samples']) in (0, PREFIX, len(r['rays'])),
            'Unexpected source quota')
    require([{k: s[k] for k in ('camera', 'pixel_xy')} for s in z['samples']] ==
            r['rays'][:len(z['samples'])], 'Unrequested source coordinates')
    require(len(z['samples']) <= PREFIX or followup is not None,
            'Full adaptive review requires frozen follow-up')

    # Only the trusted actual source document enters the real constraint
    # builder. No simulation in r may supply evidence, authorize a change,
    # or raise the final selective brush attempt cap.
    b, e, s = context(case, z)
    a, rec = search(b, e, s, 'split', CAP)
    authority = b != candidates(b, e, s)['all']
    if e.conflicts:
        authority[:] = False
    out = separate(case, out)
    out.mkdir(exist_ok=False)
    np.save(out / 'verified.npy', a, allow_pickle=False)
    np.savez_compressed(out / 'selective_layers.npz',
                       remove_committed=b & ~a, add_committed=~b & a,
                       remove_supported_uncommitted=b & authority & (a == b),
                       add_supported_uncommitted=~b & authority & (a == b))
    write(out / 'review.json', dict(
        status='experimental_evidence_only',
        acquisition_policy=r['policy'],
        request_sha256=json_hash(r),
        source_sha256=json_hash(z),
        verified_sha256=hash_grid(a),
        review=rec))
    return rec


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('plan')
    a.add_argument('case', type=Path)
    a.add_argument('out', type=Path)
    a.add_argument('--policy', choices=POLICIES, default=POLICIES[0])
    a.add_argument('--views', nargs='*', choices=list(AXES), default=list(AXES))
    b = sub.add_parser('follow')
    b.add_argument('case', type=Path)
    b.add_argument('initial', type=Path)
    b.add_argument('prefix', type=Path)
    b.add_argument('out', type=Path)
    c = sub.add_parser('review')
    c.add_argument('case', type=Path)
    c.add_argument('initial', type=Path)
    c.add_argument('source', type=Path)
    c.add_argument('out', type=Path)
    c.add_argument('--followup', type=Path)
    c.add_argument('--prefix', type=Path)
    x = p.parse_args()
    if x.cmd == 'plan':
        r = start(x.case, x.policy, x.views, x.out)
        print(r['status'], 'initial prefix:', min(PREFIX, len(r['rays'])))
    elif x.cmd == 'follow':
        r = follow(x.case, x.initial, x.prefix, x.out)
        print(r['status'], 'total rays:', len(r['rays']))
    else:
        r = export(x.case, x.initial, x.source, x.out, x.followup, x.prefix)
        print(r['termination'], r['committed_cells'], r['unresolved_supported'])
