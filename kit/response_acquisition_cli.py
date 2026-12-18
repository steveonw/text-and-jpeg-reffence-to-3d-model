"""09A.15 response-adaptive acquisition with immutable plan chain snapshots.

A 'plan' snapshot requests the common initial four rays. 'follow' accepts the
complete ordered cumulative *actual* readings for the latest request, then
freezes the next request and embeds the prior source receipt in a new snapshot.
Frozen acquisition adds twelve rays once; sequential acquisition adds four per
round. Every use replays the complete chain from the unchanged public packet.

'review' uses only actual calibrated replies and the unchanged selective
split verifier (48 extra subset gate attempts). Hypothetical ranking values
in requests never authorize edits. Hashes and deterministic replay check
internal consistency; the caller remains responsible for independently trusted
source measurements and retaining earlier snapshots.
"""
import argparse
import copy
from pathlib import Path

import numpy as np

from action_acquisition_cli import read, create, separate
from brush_disagreement import allowed_views, hypotheses, sample_key
from comparative_brush import KIND, candidates, context, load_case
from fixture_edits import hash_grid, json_hash, range_ray
from fixture_hypotheses import require
from fixture_views import AXES, write
from response_acquisition import POLICIES, PREFIX, BUDGET, initial, extend
from selective_brush import CAP, search


CHAIN_KIND = 'response_acquisition_chain'
KEYS = {'version', 'kind', 'policy', 'available', 'stages'}
STAGE_KEYS = {'request', 'request_sha256', 'prefix_source', 'prefix_sha256',
              'parent_sha256'}


def validate_source(z):
    require(type(z) is dict and set(z) == {'version', 'kind', 'samples'} and
            type(z['version']) is int and z['version'] == 1 and
            type(z['kind']) is str and z['kind'] == KIND and
            type(z['samples']) is list, 'Bad exact calibrated reply schema')
    for sample in z['samples']:
        try:
            range_ray(sample)
        except (TypeError, KeyError) as exc:
            raise ValueError('Bad calibrated reply fields') from exc
    return z


def read_source(path):
    return validate_source(read(path))


def empty_source():
    return dict(version=1, kind=KIND, samples=[])


def coordinates(z):
    """Strip only measured codes, not camera sign or pixel position."""
    return [{k: r[k] for k in ('camera', 'pixel_xy')} for r in z['samples']]


def verify_source(request, z, prior_source, complete=False):
    z = validate_source(z)
    n = len(z['samples'])
    rays = request['rays']
    previous = prior_source['samples']
    require(len(previous) <= n <= len(rays) <= BUDGET,
            'Unexpected cumulative source quota')
    require(n in range(0, BUDGET + 1, PREFIX) or n == len(rays),
            'Source must end at a measurement checkpoint')
    require(not complete or n == len(rays),
            'Follow requires every actual reading in the latest request')
    require(z['samples'][:len(previous)] == previous,
            'Changed or omitted earlier actual readings')
    require(coordinates(z) == rays[:n],
            'Unexpected source coordinates or ordering')
    return z


def stage(request, source, parent):
    return dict(request=copy.deepcopy(request), request_sha256=json_hash(request),
                prefix_source=copy.deepcopy(source),
                prefix_sha256=json_hash(source),
                parent_sha256=None if parent is None else json_hash(parent))


def append_stage(chain, source, request):
    q = copy.deepcopy(chain)
    q['stages'].append(stage(request, source, chain))
    return q


def initial_chain(case, policy, views, variants, info):
    require(policy in POLICIES, 'Bad acquisition policy')
    views = allowed_views(views)
    r = initial(case, views, variants, info)
    return dict(version=1, kind=CHAIN_KIND, policy=policy, available=views,
                stages=[stage(r, empty_source(), None)])


def next_request(case, chain, z, variants, info):
    last = chain['stages'][-1]
    r = last['request']
    verify_source(r, z, last['prefix_source'], complete=True)
    n = len(r['rays'])
    policy = chain['policy']
    require(n in (PREFIX, 2 * PREFIX, 3 * PREFIX) and
            (policy == 'sequential' or n == PREFIX),
            'No further acquisition round is available')
    q = extend(case, chain['available'], policy, variants, info,
               r['rays'], z['samples'])
    require(q['rays'][:n] == r['rays'] and n < len(q['rays']) <= BUDGET,
            'Planner failed to extend the observed prefix')
    require(len(q['rays']) <= (BUDGET if policy == 'frozen' else n + PREFIX),
            'Planner exceeded the round budget')
    return q


def verify_request(request, views):
    """Validate explicit requested rays independently from measured codes."""
    require(type(request) is dict and type(request.get('rays')) is list and
            len(request['rays']) <= BUDGET, 'Bad cumulative request')
    keys = [sample_key(r) for r in request['rays']]
    require(len(set(keys)) == len(keys) and all(k[0] in views for k in keys),
            'Duplicate or unavailable requested rays')


def check_chain(case, chain):
    """Recompute every stage, verifying its parent hash and actual prefix."""
    require(type(chain) is dict and set(chain) == KEYS and
            type(chain['version']) is int and chain['version'] == 1 and
            chain['kind'] == CHAIN_KIND and chain['policy'] in POLICIES and
            type(chain['available']) is list and
            type(chain['stages']) is list and
            1 <= len(chain['stages']) <= BUDGET // PREFIX,
            'Bad acquisition chain schema')
    require(chain['available'] == allowed_views(chain['available']),
            'Noncanonical or changed available cameras')
    for receipt in chain['stages']:
        require(type(receipt) is dict and set(receipt) == STAGE_KEYS,
                'Bad acquisition stage schema')
        verify_request(receipt['request'], chain['available'])
        validate_source(receipt['prefix_source'])
        require(receipt['request_sha256'] == json_hash(receipt['request']) and
                receipt['prefix_sha256'] == json_hash(receipt['prefix_source']),
                'Changed acquisition stage receipt')
    _, b, _, s = load_case(case)
    v, i = hypotheses(b, s)
    replay = initial_chain(case, chain['policy'], chain['available'], v, i)
    require(json_hash(replay['stages'][0]) == json_hash(chain['stages'][0]),
            'Stale or changed initial acquisition request')
    for supplied in chain['stages'][1:]:
        source = supplied['prefix_source']
        expected = next_request(case, replay, source, v, i)
        replay = append_stage(replay, source, expected)
        require(json_hash(replay['stages'][-1]) == json_hash(supplied),
                'Stale, changed or out-of-order acquisition stage')
    require(json_hash(replay) == json_hash(chain), 'Changed acquisition chain')
    return v, i


def start(case, policy, views, out):
    _, b, _, s = load_case(case)
    v, i = hypotheses(b, s)
    chain = initial_chain(case, policy, views, v, i)
    create(case, out, chain)
    return chain


def follow(case, previous, cumulative_source, out):
    chain = read(previous)
    v, i = check_chain(case, chain)
    z = read_source(cumulative_source)
    q = next_request(case, chain, z, v, i)
    new = append_stage(chain, z, q)
    create(case, out, new)
    return new


def export(case, chain_path, source, out):
    chain = read(chain_path)
    check_chain(case, chain)
    last = chain['stages'][-1]
    z = read_source(source)
    verify_source(last['request'], z, last['prefix_source'])
    # Only this trusted actual source document enters the real constraints.
    # Recompute the original candidate on each round; never commit or carry
    # forward a hypothetical candidate, speculative depth, or prior edit.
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
        acquisition_policy=chain['policy'], measured_rays=len(z['samples']),
        chain_sha256=json_hash(chain), request_sha256=last['request_sha256'],
        source_sha256=json_hash(z), verified_sha256=hash_grid(a), review=rec))
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('plan')
    a.add_argument('case', type=Path)
    a.add_argument('out', type=Path)
    a.add_argument('--policy', choices=POLICIES, default=POLICIES[0])
    a.add_argument('--views', nargs='*', choices=list(AXES), default=list(AXES))
    b = sub.add_parser('follow')
    b.add_argument('case', type=Path)
    b.add_argument('previous', type=Path)
    b.add_argument('source', type=Path)
    b.add_argument('out', type=Path)
    c = sub.add_parser('review')
    c.add_argument('case', type=Path)
    c.add_argument('chain', type=Path)
    c.add_argument('source', type=Path)
    c.add_argument('out', type=Path)
    x = p.parse_args()
    if x.cmd == 'plan':
        chain = start(x.case, x.policy, x.views, x.out)
        r = chain['stages'][-1]['request']
        print(r['status'], 'initial rays:', len(r['rays']))
    elif x.cmd == 'follow':
        chain = follow(x.case, x.previous, x.source, x.out)
        r = chain['stages'][-1]['request']
        print(r['status'], 'cumulative requested rays:', len(r['rays']))
    else:
        r = export(x.case, x.chain, x.source, x.out)
        print(r['termination'], r['committed_cells'], r['unresolved_supported'])


if __name__ == '__main__':
    main()
