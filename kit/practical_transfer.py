"""09A.16 experimental transfer gate, not a photo-to-depth estimator.

Separate two explicitly declared evidence scopes. A known-mesh-derived
calibrated occupancy packet may be reviewed with independently supplied
exact signed first-hit readings and the unchanged selective brush. A
photographic or drawn reference without an authenticated calibrated source
may only be inspected; the gate never turns RGB/mask alignment, candidate
predictions, or held-out views into authority.

SHA256 receipts bind local inputs and declarations, not the authenticity
of the external source. The caller must establish actual provenance.
No code path edits or overwrites the original input geometry.
"""
import argparse
import hashlib
from pathlib import Path
import re

import numpy as np

from action_acquisition_cli import read,create,separate
from brush_disagreement import allowed_views,sample_key,BUDGET
from comparative_brush import KIND,load_case,context,candidates
from fixture_edits import json_hash,hash_grid
from fixture_hypotheses import require
from fixture_views import AXES,packet_digest,write
from response_acquisition_cli import check_chain,validate_source,verify_source,coordinates
from selective_brush import CAP,search

SCOPE_KIND='practical_transfer_scope_v1'
KNOWN='calibrated_voxel_surrogate'
IMAGE='image_only_inspection'
LIMITED='unresolved_without_calibrated_source'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def _sha(value):
    return type(value) is str and re.fullmatch('[a-f0-9]{64}',value) is not None

def _coverage(axis,views,heldout):
    views=allowed_views(views);heldout=allowed_views(heldout)
    require(len(views)==4 and len(heldout)==2 and set(views).isdisjoint(heldout)
            and set(views)|set(heldout)==set(AXES),'Require two observed signed axes and one reserved signed axis')
    require(len({v[0] for v in heldout})==1 and all(v[0]!=axis for v in heldout),'Held-out axis overlaps supplied mask')
    return views,heldout

def scope(case,views,heldout,source_sha256,calibration_sha256):
    """Freeze declared asset identity, grid calibration, case and camera split."""
    axis,b,_,s=load_case(case)
    views,heldout=_coverage(axis,views,heldout)
    require(_sha(source_sha256) and _sha(calibration_sha256),'Expected exact asset and calibration digest')
    return dict(version=1,kind=SCOPE_KIND,mode=KNOWN,source_sha256=source_sha256,
                calibration_sha256=calibration_sha256,packet_sha256=packet_digest(Path(case)/'packet'),
                candidate_sha256=hash_grid(b),stroke_sha256=json_hash(s),mask_axis=axis,
                available=views,heldout=heldout,geometry_authority='trusted_calibrated_source_only',
                provenance='caller_declared_not_authenticated')

def verify_scope(case,q):
    require(type(q) is dict and q.get('kind')==SCOPE_KIND and q.get('mode')==KNOWN,
            'No calibrated known-geometry transfer scope')
    try:
        expected=scope(case,q['available'],q['heldout'],q['source_sha256'],q['calibration_sha256'])
    except (KeyError,TypeError) as exc:
        raise ValueError('Incomplete transfer scope') from exc
    require(json_hash(q)==json_hash(expected),'Changed transfer scope or case')
    return expected

def checked_review(case,q,doc,frozen_rays,chain_sha256=None):
    """Review only an actual ordered prefix of a separately frozen request.

    The CLI checks a full immutable acquisition chain before invoking this
    operation. Other callers must verify their own frozen request receipts.
    Held-out measurements are never passed to the brush.
    """
    q=verify_scope(case,q)
    validate_source(doc)
    require(type(frozen_rays) is list and len(frozen_rays)<=BUDGET,'Bad frozen request quota')
    keys=[sample_key(x) for x in frozen_rays]
    require(len(set(keys))==len(keys) and all(x[0] in q['available'] for x in keys),'Repeated, unavailable or held-out request')
    n=len(doc['samples'])
    require(n<=len(keys) and n in (0,4,8,12,16) and coordinates(doc)==frozen_rays[:n],
            'Unrequested or reordered actual reading')
    require(chain_sha256 is None or _sha(chain_sha256),'Invalid chain digest')
    b,e,s=context(case,doc);a,rec=search(b,e,s,'split',CAP)
    authority=b!=candidates(b,e,s)['all']
    if e.conflicts:authority[:]=False
    require(not np.any((a!=b)&~authority),'Unsupported change')
    return a,dict(status='experimental_verified_voxel_surrogate',scope_sha256=json_hash(q),
                  request_sha256=json_hash(frozen_rays),source_sha256=json_hash(doc),
                  chain_sha256=chain_sha256,verified_sha256=hash_grid(a),review=rec),authority

def image_only(candidate_sha256,reference_sha256,notes=()):
    """Return an inspect-only receipt. No mask/depth or geometry writer."""
    require(_sha(candidate_sha256) and type(reference_sha256) in (list,tuple)
            and bool(reference_sha256) and all(_sha(x) for x in reference_sha256),'Require exact candidate and reference identities')
    require(type(notes) in (list,tuple) and all(type(x) is str and len(x)<=2000 for x in notes),'Bad inspection notes')
    return dict(version=1,kind=SCOPE_KIND,mode=IMAGE,status=LIMITED,
                candidate_sha256=candidate_sha256,reference_sha256=list(reference_sha256),
                verified_sha256=candidate_sha256,committed_cells=0,range_measurements=0,
                geometry_authority='none',notes=list(notes),next_action='request_independent_calibrated_source_or_explicit_intent')

def export(case,scope_file,chain_file,source_file,out):
    q=verify_scope(case,read(scope_file));chain=read(chain_file)
    check_chain(case,chain)
    require(chain['available']==q['available'],'Chain views differ from frozen transfer scope')
    last=chain['stages'][-1];z=validate_source(read(source_file));verify_source(last['request'],z,last['prefix_source'])
    a,receipt,authority=checked_review(case,q,z,last['request']['rays'],json_hash(chain))
    _,b,_,_=load_case(case)
    out=separate(case,out);out.mkdir(exist_ok=False)
    np.save(out/'verified.npy',a,allow_pickle=False)
    np.savez_compressed(out/'selective_layers.npz',remove_committed=b&~a,add_committed=~b&a,
                        remove_supported_uncommitted=b&authority&(a==b),add_supported_uncommitted=~b&authority&(a==b))
    write(out/'review.json',receipt)
    return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('scope');a.add_argument('case',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--source-sha256',required=True);a.add_argument('--calibration-sha256',required=True)
    a.add_argument('--views',nargs=4,required=True,choices=list(AXES));a.add_argument('--heldout',nargs=2,required=True,choices=list(AXES))
    b=sub.add_parser('review');b.add_argument('case',type=Path);b.add_argument('scope',type=Path);b.add_argument('chain',type=Path);b.add_argument('source',type=Path);b.add_argument('out',type=Path)
    c=sub.add_parser('image-only');c.add_argument('candidate',type=Path);c.add_argument('out',type=Path);c.add_argument('references',nargs='+',type=Path);c.add_argument('--note',action='append',default=[])
    x=p.parse_args()
    if x.cmd=='scope':
        q=scope(x.case,x.views,x.heldout,x.source_sha256,x.calibration_sha256);create(x.case,x.out,q);print(q['mode'])
    elif x.cmd=='review':
        q=export(x.case,x.scope,x.chain,x.source,x.out);print(q['status'],q['review']['committed_cells'])
    else:
        q=image_only(digest(x.candidate),[digest(p) for p in x.references],x.note)
        with x.out.open('x',encoding='utf-8') as f:
            import json
            json.dump(q,f,sort_keys=True,indent=2);f.write('\n')
        print(q['status'])

if __name__=='__main__':main()
