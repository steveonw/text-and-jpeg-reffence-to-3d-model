"""09A.5 typed, bounded, evidence-gated occupancy edits. No evaluator imports.

Exact synthetic range samples are first-hit boundary codes from a calibrated
source camera, never calculated from candidate shading. A sample proves its
hit cell and intervening free cells only. Unseen material stays unknown.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from fixture_views import N, AXES, digest, packet_digest, read_packet, project, write
from fixture_hypotheses import read_previous, source_constraints, hash_grid, require

LIMIT=4096
OPS=('subtract_observed_empty','restore_measured_hit')


def json_hash(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def hits(x):
    return np.flatnonzero(x.ravel()).tolist()


def flat_to_grid(ids):
    return np.asarray(np.unravel_index(np.asarray(ids,dtype=np.intp),(N,)*3)).T


def bounding(ids):
    p=flat_to_grid(ids)
    return [[int(v),int(w)+1] for v,w in zip(p.min(0),p.max(0))] if len(ids) else []


def range_ray(sample):
    require(type(sample) is dict and set(sample)=={'camera','pixel_xy','code'},'Invalid range sample fields')
    view=sample['camera'];xy=sample['pixel_xy'];code=sample['code']
    require(view in AXES and type(xy) is list and len(xy)==2 and all(type(i) is int and 0<=i<N for i in xy)
            and type(code) is int and 0<=code<=N,'Invalid range sample')
    right,down,eye=AXES[view];point=[0]*3
    for v,i in zip((right,down),xy):
        point[abs(v)-1]=i if v>0 else N-1-i
    dim=abs(eye)-1
    line=point.copy();line[dim]=slice(None)
    if code:
        point[dim]=code-1 if eye>0 else N-code
        free=point.copy();free[dim]=slice(point[dim]+1,None) if eye>0 else slice(None,point[dim])
        return tuple(free),tuple(point)
    return tuple(line),None


@dataclass
class Evidence:
    axis:str
    foreground:np.ndarray
    background:np.ndarray
    free:np.ndarray
    occupied:np.ndarray
    protected:np.ndarray
    conflicts:int
    samples:list
    identity:str


def constraints(axis,base,observations,range_doc,identity):
    require(type(range_doc) is dict and set(range_doc)=={'version','kind','samples'}
            and range_doc['version']==1 and range_doc['kind']=='exact_calibrated_synthetic_first_hit'
            and type(range_doc['samples']) is list and len(range_doc['samples'])<=2*N*N,'Invalid range document')
    fg,bg,conflict,_,_=source_constraints(axis,observations);dim='xyz'.index(axis)
    free=np.broadcast_to(np.expand_dims(bg,dim),base.shape).copy()
    occupied=np.zeros_like(base);seen=set()
    for s in range_doc['samples']:
        empty,hit=range_ray(s)
        key=(s['camera'],*s['pixel_xy']);require(key not in seen,'Repeated range pixel')
        seen.add(key);free[empty]=True
        if hit is not None:occupied[hit]=True
    conflicts=int(conflict.sum())+int((free&occupied).sum())+int((fg&free.all(dim)).sum())
    # A measured surface and singleton foreground witnesses are protected.
    sole=fg & (base.sum(dim)==1)
    protected=(occupied & base)|(base & np.expand_dims(sole,dim))
    return Evidence(axis,fg,bg,free,occupied,protected,conflicts,range_doc['samples'],identity)


def load_context(packet,prior,hypotheses,measurement):
    packet,prior,hypotheses,measurement=map(Path,(packet,prior,hypotheses,measurement))
    e,_,_,_,p_hash=read_previous(packet,prior)
    h_hash=digest(hypotheses)
    require({p.name for p in hypotheses.iterdir()}=={'hypotheses.json','variants.npy'},'Invalid 09A.4 files')
    report=json.loads((hypotheses/'hypotheses.json').read_bytes())
    a=np.load(hypotheses/'variants.npy',allow_pickle=False)
    axis,base,obs=read_packet(packet,allow_unknown=True)
    require(report['packet_sha256']==e['packet_sha256']==packet_digest(packet)
            and report['candidate_sha256']==e['candidate_sha256']
            and report['prior_output_sha256']==p_hash and report['observed_axis']==axis
            and not any(report['claims'].values()),'Prior hypothesis identity mismatch')
    require(a.dtype==bool and a.ndim==4 and a.shape[1:]==base.shape and len(a)==len(report['hypotheses'])
            and report['hypotheses'][0]['id']=='no_change' and np.array_equal(a[0],base),'Invalid variants')
    for arr,row in zip(a,report['hypotheses']):
        require(hash_grid(arr)==row['geometry_sha256'] and int((arr!=base).sum())==row['changed_cells'],'Variant digest mismatch')
    m_hash=sha256(measurement.read_bytes()).hexdigest()
    identity=json_hash([e['packet_sha256'],p_hash,h_hash,m_hash])
    ev=constraints(axis,base,obs,json.loads(measurement.read_bytes()),identity)
    return base,ev,report,a,dict(packet_sha256=e['packet_sha256'],prior_sha256=p_hash,hypotheses_sha256=h_hash,range_sha256=m_hash)


def make_proposal(base,result,ev,name):
    minus=hits(base&~result);plus=hits(~base&result)
    return dict(version=1,id=name,base_sha256=hash_grid(base),evidence_sha256=ev.identity,
                result_sha256=hash_grid(result),roi=bounding(sorted(minus+plus)),
                operations=[dict(kind=k,cells=ids) for k,ids in zip(OPS,(minus,plus)) if ids])


def dry_run(base,proposal,ev):
    require(type(proposal) is dict and set(proposal)=={'version','id','base_sha256','evidence_sha256','result_sha256','roi','operations'}
            and proposal['version']==1 and isinstance(proposal['id'],str),'Invalid proposal schema')
    require(proposal['base_sha256']==hash_grid(base),'Stale base')
    require(proposal['evidence_sha256']==ev.identity,'Stale evidence')
    result=base.copy();seen=set();kinds=set()
    require(type(proposal['operations']) is list,'Invalid operation list')
    for op in proposal['operations']:
        require(type(op) is dict and set(op)=={'kind','cells'} and op['kind'] in OPS and op['kind'] not in kinds,'Invalid operation')
        ids=op['cells'];require(type(ids) is list and ids and all(type(i) is int and 0<=i<N**3 for i in ids)
            and ids==sorted(set(ids)) and not seen.intersection(ids),'Invalid or repeated cell IDs')
        kinds.add(op['kind']);seen.update(ids)
        require(len(seen)<=LIMIT,'Patch cell budget exceeded')
        old=op['kind']==OPS[0]
        require(np.all(base.ravel()[ids]==old),'Operation precondition failed')
        result.ravel()[ids]=not old
    require(proposal['roi']==bounding(sorted(seen)),'Incorrect bounded region')
    require(proposal['result_sha256']==hash_grid(result),'Proposed result hash mismatch')
    return result


def residual(base,ev):
    projected=base.any('xyz'.index(ev.axis))
    extra=projected&ev.background;missing=~projected&ev.foreground
    bad_free=base&ev.free;bad_hit=~base&ev.occupied
    depths={v:project(base,v) for v in {s['camera'] for s in ev.samples}}
    range_bad=[int(depths[s['camera']][s['pixel_xy'][1],s['pixel_xy'][0]])!=s['code'] for s in ev.samples]
    return (extra,missing,bad_free,bad_hit,np.asarray(range_bad,dtype=bool))


def counts(r):
    return dict(zip(('extra_rays','missing_rays','occupied_certified_free_cells','absent_measured_hit_cells','range_mismatches'),
                    map(lambda a:int(a.sum()),r)))


def components(a):return int(ndimage.label(a)[1])


def verify_proposal(base,proposal,ev):
    result=dry_run(base,proposal,ev)
    removed=base&~result;added=~base&result
    rb=residual(base,ev);ra=residual(result,ev)
    violations=[]
    if ev.conflicts:violations.append('conflicting_source_evidence')
    if not (removed.any() or added.any()):violations.append('no_change')
    if np.any(removed&~ev.free):violations.append('subtraction_without_observed_empty_evidence')
    if np.any(added&~ev.occupied):violations.append('addition_without_measured_hit')
    if np.any(added&ev.free):violations.append('addition_in_certified_empty_space')
    if np.any(removed&ev.protected):violations.append('protected_witness_removed')
    if any(np.any(y&~x) for x,y in zip(rb,ra)):violations.append('new_observation_regression')
    before_cc=components(base);after_cc=components(result)
    if not result.any() or after_cc>before_cc:violations.append('new_disconnected_component_or_empty_model')
    # No tradeoff: at least one observation improves, none may newly fail.
    if not any(np.any(x&~y) for x,y in zip(rb,ra)):violations.append('no_observed_improvement')
    return result,dict(eligible=not violations,reasons=violations,before=counts(rb),after=counts(ra),
                       removed_cells=int(removed.sum()),added_cells=int(added.sum()),protected_cells=int(ev.protected.sum()),
                       components_before=before_cc,components_after=after_cc)


def commit(base,proposal,ev):
    candidate,verdict=verify_proposal(base,proposal,ev)
    require(verdict['eligible'],'Rejected edit: '+','.join(verdict['reasons']))
    entry=dict(proposal=proposal,verdict=verdict,proposal_sha256=json_hash(proposal))
    return candidate,entry


def rollback(current,entry):
    p=entry['proposal']
    require(json_hash(p)==entry['proposal_sha256'],'Journal proposal changed')
    require(hash_grid(current)==p['result_sha256'],'Not the committed result')
    original=current.copy()
    for op in p['operations']:
        ids=op['cells'];old=op['kind']==OPS[0]
        require(np.all(original.ravel()[ids]!=old),'Rollback precondition failed')
        original.ravel()[ids]=old
    require(hash_grid(original)==p['base_sha256'],'Rollback base hash mismatch')
    return original


def replay(base,entry,ev):
    result,rebuilt=commit(base,entry['proposal'],ev)
    require(rebuilt==entry,'Journal receipt changed')
    return result


def proposals(base,ev,report,variants):
    # Deterministic evidence-only proposer. Hypothesis variants are dry-run
    # challenges, never automatically promoted, even when a mask agrees.
    safe=(base&~ev.free)|ev.occupied
    yield 'supported_evidence_patch',safe
    for r,v in zip(report['hypotheses'],variants):
        if r['id']!='no_change':yield '09a4:'+r['id'],v
    # A deliberately harmful edit: remove all current foreground supports on
    # one ray; this tests the witness/non-regression gates even on clean cases.
    dim='xyz'.index(ev.axis)
    valid=ev.foreground&base.any(dim)
    if valid.any():
        ij=list(np.argwhere(valid)[0]);ij.insert(dim,slice(None))
        bad=base.copy();bad[tuple(ij)]=False
        yield 'adversarial_remove_foreground_ray',bad
    # Add a cell on a trusted background ray, if one exists.
    empty=ev.free&~base
    if empty.any():
        bad=base.copy();bad.ravel()[np.flatnonzero(empty.ravel())[0]]=True
        yield 'adversarial_add_in_free_space',bad


def inspect(packet,prior,hypotheses,measurement,out):
    packet,prior,hypotheses,measurement,out=map(Path,(packet,prior,hypotheses,measurement,out))
    require(not any(out.resolve().is_relative_to(p.resolve()) for p in (packet,prior,hypotheses)),'Separate output required')
    base,ev,h,variants,identity=load_context(packet,prior,hypotheses,measurement)
    rows=[];accepted=None;final=base.copy()
    for name,result in proposals(base,ev,h,variants):
        p=make_proposal(base,result,ev,name)
        if sum(len(op['cells']) for op in p['operations'])>LIMIT:
            rows.append(dict(id=name,verdict=dict(eligible=False,reasons=['patch_cell_budget_exceeded']),committed=False));continue
        changed,verdict=verify_proposal(base,p,ev)
        selected=name=='supported_evidence_patch' and verdict['eligible']
        if selected:
            final,accepted=commit(base,p,ev)
            require(np.array_equal(rollback(final,accepted),base) and np.array_equal(replay(base,accepted,ev),final),'Journal roundtrip failed')
        rows.append(dict(id=name,proposal=p,verdict=verdict,committed=selected))
    r=dict(version=1,**identity,evidence_sha256=ev.identity,base_sha256=hash_grid(base),
           result_sha256=hash_grid(final),source_scope='synthetic trusted masks and separately supplied exact range samples only',
           range_sample_count=len(ev.samples),conflict_count=ev.conflicts,protected_cells=int(ev.protected.sum()),
           trials=rows,commit=accepted,decision='commit_supported_patch' if accepted else 'retain_original_unresolved_or_clean',
           source_shape_certified=False,rollback_sha256=hash_grid(rollback(final,accepted) if accepted else final),original_unchanged=True)
    require(packet_digest(packet)==identity['packet_sha256'] and digest(prior)==identity['prior_sha256']
            and digest(hypotheses)==identity['hypotheses_sha256'] and sha256(measurement.read_bytes()).hexdigest()==identity['range_sha256'],'Inputs changed')
    out.mkdir(parents=True,exist_ok=False);write(out/'journal.json',r);np.save(out/'result.npy',final,allow_pickle=False)
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('packet','prior','hypotheses','measurement','out'):p.add_argument(name,type=Path)
    a=p.parse_args();r=inspect(a.packet,a.prior,a.hypotheses,a.measurement,a.out);print(r['decision'])
