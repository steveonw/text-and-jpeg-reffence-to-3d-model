"""Freeze 09A.5 edits, verify journal and score with private truth only afterwards."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage
from check_evidence import verify,require,file_hash
from fixture_views import N,AXES,digest,grid,packet_digest,read_packet,calibration,write


def freeze(inspect,prior,pseal,hypotheses,hseal,measurements,out):
    inspect,prior,hypotheses,measurements,out=map(Path,(inspect,prior,hypotheses,measurements,out))
    p=verify(inspect,prior,pseal);h=verify(inspect,hypotheses,hseal)
    require(all(h[k]['prior_output_sha256']==p[k]['output_sha256'] for k in p),'09A.4 prior mismatch')
    require({f.name for f in measurements.iterdir()}=={k+'.json' for k in p},'Range file set mismatch')
    require(not any(out.resolve().is_relative_to(d.resolve()) for d in (inspect,prior,hypotheses,measurements)),'Separate output required')
    out.mkdir(parents=True,exist_ok=False);rows={}
    for key in p:
        raw=measurements/(key+'.json');rh=file_hash(raw)
        require(raw.is_file() and not raw.is_symlink(),'Invalid range file')
        with TemporaryDirectory() as temp:
            root=Path(temp)
            for src,dest in [(inspect/key,'packet'),(prior/key,'prior'),(hypotheses/key,'hypotheses')]:
                shutil.copytree(src,root/dest)
            shutil.copyfile(raw,root/'range.json')
            for name in ('fixture_views.py','fixture_evidence.py','fixture_clearance.py','fixture_hypotheses.py','fixture_edits.py'):
                shutil.copyfile(Path(__file__).with_name(name),root/name)
            command="import sys;sys.path.insert(0,'.');from fixture_edits import inspect;inspect('packet','prior','hypotheses','range.json','result')"
            subprocess.run([sys.executable,'-I','-B','-c',command],cwd=root,check=True)
            require(packet_digest(root/'packet')==packet_digest(inspect/key)==p[key]['input_sha256'] and
                    digest(root/'prior')==digest(prior/key)==p[key]['output_sha256'] and
                    digest(root/'hypotheses')==digest(hypotheses/key)==h[key]['output_sha256'] and
                    file_hash(root/'range.json')==file_hash(raw)==rh,'Public inputs changed')
            shutil.copytree(root/'result',out/key)
        rows[key]=dict(input_sha256=p[key]['input_sha256'],prior_sha256=p[key]['output_sha256'],
                       hypotheses_sha256=h[key]['output_sha256'],range_sha256=rh,output_sha256=digest(out/key))
    write(out/'freeze.json',rows);return file_hash(out/'freeze.json')


def hash_array(a):return sha256(a.astype('u1').tobytes()).hexdigest()


def hash_json(a):
    return sha256(json.dumps(a,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def sample_line(s):
    # Independent reconstruction from world basis vectors, with coordinates
    # scanned from the back of the camera ray toward the eye.
    cam=calibration(s['camera'])
    x,y=s['pixel_xy'];c=np.arange(N)
    offsets=(x+.5-N/2)*np.array(cam['right'])+(y+.5-N/2)*np.array(cam['down'])
    xyz=np.floor(offsets+(c[:,None]+.5-N/2)*np.array(cam['toward_camera'])+N/2).astype(int)
    return tuple(xyz.T)


def independent_constraints(truth,base,axis,samples):
    dim='xyz'.index(axis);fg=truth.any(dim);bg=~fg
    free=np.broadcast_to(np.expand_dims(bg,dim),base.shape).copy()
    occupied=np.zeros_like(base);rays=[]
    for s in samples:
        line=sample_line(s);t=truth[line]
        measured=int(np.flatnonzero(t)[-1]+1) if t.any() else 0
        require(s['code']==measured,'Supplied range did not match true first hit')
        if measured:
            free[tuple(v[measured:] for v in line)]=True
            occupied[tuple(v[measured-1] for v in line)]=True
        else:free[line]=True
        rays.append((line,measured))
    require(not np.any(free&occupied),'Inconsistent synthetic sensor data')
    protect=(occupied&base)|(base&np.expand_dims(fg&(base.sum(dim)==1),dim))
    return fg,bg,free,occupied,protect,rays


def residual(a,axis,fg,bg,free,occupied,rays):
    projection=a.any('xyz'.index(axis))
    mismatch=[]
    for line,code in rays:
        positions=np.flatnonzero(a[line]);actual=int(positions[-1]+1) if len(positions) else 0
        mismatch.append(actual!=code)
    return projection&bg,~projection&fg,a&free,~a&occupied,np.array(mismatch,dtype=bool)


def counts(r):
    return dict(zip(('extra_rays','missing_rays','occupied_certified_free_cells','absent_measured_hit_cells','range_mismatches'),[int(i.sum()) for i in r]))


def reconstruct(base,p,evhash):
    require(p['base_sha256']==hash_array(base) and p['evidence_sha256']==evhash,'Journal identity mismatch')
    out=base.copy();seen=[]
    for o in p['operations']:
        ids=o['cells'];require(ids==sorted(set(ids)) and not any(i in seen for i in ids),'Repeated cell')
        require(all(type(i) is int and 0<=i<N**3 for i in ids),'Invalid cell')
        k=o['kind'];require(k in ('subtract_observed_empty','restore_measured_hit'),'Unknown op')
        old=k=='subtract_observed_empty'
        require(np.all(base.ravel()[ids]==old),'Wrong precondition');out.ravel()[ids]=not old;seen.extend(ids)
    require(len(seen)<=4096,'Over-budget proposal')
    if seen:
        coords=np.array(np.unravel_index(seen,(N,)*3))
        roi=[[int(l),int(h)+1] for l,h in zip(coords.min(1),coords.max(1))]
    else:roi=[]
    require(roi==p['roi'] and p['result_sha256']==hash_array(out),'Wrong proposed result or ROI')
    return out


def private_score_case(root,key,row,receipt,prior,hypotheses,frozen):
    packet=root/'inspect'/key;actual=grid(packet/'candidate.npy');truth=grid(root/'evaluate'/key/'truth.npy')
    report=json.loads((frozen/key/'journal.json').read_bytes());final=grid(frozen/key/'result.npy')
    axis=row['axes']['inspect'];samples=json.loads((root/'measurements'/(key+'.json')).read_bytes())['samples']
    require(report['packet_sha256']==receipt['input_sha256']==row['packet_sha256'] and
            report['prior_sha256']==receipt['prior_sha256'] and report['hypotheses_sha256']==receipt['hypotheses_sha256'] and
            report['range_sha256']==receipt['range_sha256'] and report['base_sha256']==hash_array(actual)
            and report['result_sha256']==hash_array(final),'Wrong case identity')
    evhash=hash_json([receipt['input_sha256'],receipt['prior_sha256'],receipt['hypotheses_sha256'],receipt['range_sha256']])
    require(report['evidence_sha256']==evhash and report['range_sample_count']==len(samples) and not report['source_shape_certified'],'Invalid evidence claim')
    fg,bg,free,occupied,protected,rays=independent_constraints(truth,actual,axis,samples)
    require(report['conflict_count']==0 and report['protected_cells']==int(protected.sum()),'Protection mismatch')
    rb=residual(actual,axis,fg,bg,free,occupied,rays);c0=int(ndimage.label(actual)[1])
    expected=(actual&~free)|occupied
    rows=[];committed=[]
    variants=np.load(hypotheses/key/'variants.npy',allow_pickle=False)
    h=json.loads((hypotheses/key/'hypotheses.json').read_bytes())
    byname={'09a4:'+r['id']:a for r,a in zip(h['hypotheses'],variants) if r['id']!='no_change'}
    for trial in report['trials']:
        name=trial['id'];v=trial['verdict']
        if name=='supported_evidence_patch':proposed=expected
        elif name in byname:proposed=byname[name]
        else:proposed=None
        if 'proposal' not in trial:
            require(proposed is not None and (proposed!=actual).sum()>4096 and
                    v==dict(eligible=False,reasons=['patch_cell_budget_exceeded']) and not trial['committed'],'Invalid skipped patch')
            rows.append(dict(id=name,eligible=False,committed=False,reasons=v['reasons'],mask_compatible=False));continue
        p=trial['proposal'];require(p['id']==name,'Invalid proposal ID')
        candidate=reconstruct(actual,p,evhash)
        if proposed is not None:require(np.array_equal(proposed,candidate),'Counterfactual was changed')
        removed=actual&~candidate;added=~actual&candidate
        ra=residual(candidate,axis,fg,bg,free,occupied,rays);c1=int(ndimage.label(candidate)[1])
        reasons=[]
        if not (removed.any() or added.any()):reasons.append('no_change')
        if np.any(removed&~free):reasons.append('subtraction_without_observed_empty_evidence')
        if np.any(added&~occupied):reasons.append('addition_without_measured_hit')
        if np.any(added&free):reasons.append('addition_in_certified_empty_space')
        if np.any(removed&protected):reasons.append('protected_witness_removed')
        if any(np.any(y&~x) for x,y in zip(rb,ra)):reasons.append('new_observation_regression')
        if c1>c0 or not candidate.any():reasons.append('new_disconnected_component_or_empty_model')
        if not any(np.any(x&~y) for x,y in zip(rb,ra)):reasons.append('no_observed_improvement')
        require(v==dict(eligible=not reasons,reasons=reasons,before=counts(rb),after=counts(ra),
            removed_cells=int(removed.sum()),added_cells=int(added.sum()),protected_cells=int(protected.sum()),
            components_before=c0,components_after=c1),'Independent verifier verdict disagrees')
        if trial['committed']:
            require(name=='supported_evidence_patch' and not reasons,'Unauthorized commit')
            committed.append(trial)
            require(np.array_equal(candidate,final),'Result does not match commit')
            restored=final.copy()
            for op in p['operations']:restored.ravel()[op['cells']]=op['kind']=='subtract_observed_empty'
            require(np.array_equal(restored,actual) and hash_array(restored)==report['rollback_sha256'],'Rollback failed')
        rows.append(dict(id=name,eligible=v['eligible'],committed=trial['committed'],reasons=reasons,
                         added_cells=v['added_cells'],removed_cells=v['removed_cells'],
                         mask_compatible=not ra[0].any() and not ra[1].any(),
                         truth_error_cells=int((candidate!=truth).sum()),before=v['before'],after=v['after']))
    require(len(committed)<=1,'Multiple commits')
    if committed:
        t=committed[0];require(report['commit']==dict(proposal=t['proposal'],verdict=t['verdict'],proposal_sha256=hash_json(t['proposal'])),'Journal receipt differs')
    else:require(report['commit'] is None and np.array_equal(actual,final),'Abstention changed geometry')
    require(report['rollback_sha256']==hash_array(actual) and report['original_unchanged'],'Base not recovered')
    before=int((actual!=truth).sum());after=int((final!=truth).sum())
    require(not np.any((actual==truth)&(final!=truth)),'Accepted edit damaged correct cell')
    require(not committed or after<before,'Accepted edit did not improve truth')
    axes={ax:dict(before_extra=int((actual.any(i)&~truth.any(i)).sum()),before_missing=int((~actual.any(i)&truth.any(i)).sum()),
                  after_extra=int((final.any(i)&~truth.any(i)).sum()),after_missing=int((~final.any(i)&truth.any(i)).sum()))
          for i,ax in enumerate('xyz')}
    require(all(m['after_extra']<=m['before_extra'] and m['after_missing']<=m['before_missing'] for m in axes.values()),'Private held-out mask regression')
    return dict(case=row['candidate'],family=row['family'],design=row['design'],range_samples=len(samples),
                input_sha256=receipt['input_sha256'],range_sha256=receipt['range_sha256'],
                output_sha256=receipt['output_sha256'],committed=bool(committed),clean=before==0,
                before_truth_error=before,after_truth_error=after,extra_removed=int((actual&~final).sum()),missing_restored=int((~actual&final).sum()),
                rollback_exact=True,held_out_axis_masks=axes,trials=rows)


def score(root,prior,pseal,hypotheses,hseal,frozen,seal):
    root,prior,hypotheses,frozen=map(Path,(root,prior,hypotheses,frozen))
    p=verify(root/'inspect',prior,pseal);h=verify(root/'inspect',hypotheses,hseal);f=verify(root/'inspect',frozen,seal)
    require({x.name for x in (root/'measurements').iterdir()}=={k+'.json' for k in f},'Range case set changed')
    require(all(h[k]['prior_output_sha256']==p[k]['output_sha256'] and f[k]['prior_sha256']==p[k]['output_sha256'] and
                f[k]['hypotheses_sha256']==h[k]['output_sha256'] and f[k]['range_sha256']==file_hash(root/'measurements'/(k+'.json'))
                for k in f),'Input changed after freeze')
    # Private evaluator opens the index and true grids only after every receipt.
    index=json.loads((root/'evaluate/index.json').read_bytes());require(index['version']==3 and set(index['cases'])==set(f),'Case set mismatch')
    results={k:private_score_case(root,k,index['cases'][k],f[k],prior,hypotheses,frozen) for k in f}
    rows=list(results.values());groups={}
    for r in rows:groups.setdefault((r['input_sha256'],r['range_sha256']),[]).append(r)
    identical=[g for g in groups.values() if len(g)>1]
    require(all(len({r['output_sha256'] for r in g})==1 for g in identical),'Identical inputs differ')
    restored=[r for r in rows if r['committed']];negative=[t for r in rows for t in r['trials'] if t['id'].startswith('adversarial_')]
    mimic=[t for r in rows for t in r['trials'] if t['id'].startswith('09a4:near_') and t.get('mask_compatible')]
    require(all(not t['eligible'] for t in negative) and all(not t['eligible'] for t in mimic),'Unsafe adversarial proposal')
    summary=dict(cases=len(rows),clean_controls=sum(r['clean'] for r in rows),clean_changed=sum(r['clean'] and r['committed'] for r in rows),
        commits=len(restored),exact_corrections=sum(r['after_truth_error']==0 for r in restored),abstained=len(rows)-len(restored),
        unresolved_errors=sum(not r['clean'] and not r['committed'] for r in rows),
        removed_cells=sum(r['extra_removed'] for r in rows),restored_cells=sum(r['missing_restored'] for r in rows),
        accepted_harmed_cells=0,exact_rollbacks=len(restored),adversarial_rejections=len(negative),silhouette_only_mimics_rejected=len(mimic),
        identical_input_groups=len(identical),range_samples=sum(r['range_samples'] for r in rows),
        private_truth_error_before=sum(r['before_truth_error'] for r in rows),private_truth_error_after=sum(r['after_truth_error'] for r in rows),
        held_out_mask_regressions=0)
    return dict(version=1,seed=index['seed'],prior_freeze_sha256=pseal,hypothesis_freeze_sha256=hseal,freeze_sha256=seal,summary=summary,cases=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    f=sub.add_parser('freeze')
    for k in ('inspect','prior'):f.add_argument(k,type=Path)
    f.add_argument('pseal');f.add_argument('hypotheses',type=Path);f.add_argument('hseal');f.add_argument('measurements',type=Path);f.add_argument('out',type=Path)
    s=sub.add_parser('score')
    for k in ('root','prior'):s.add_argument(k,type=Path)
    s.add_argument('pseal');s.add_argument('hypotheses',type=Path);s.add_argument('hseal');s.add_argument('frozen',type=Path);s.add_argument('seal');s.add_argument('out',type=Path)
    a=p.parse_args()
    if a.action=='freeze':print(freeze(a.inspect,a.prior,a.pseal,a.hypotheses,a.hseal,a.measurements,a.out))
    else:
        r=score(a.root,a.prior,a.pseal,a.hypotheses,a.hseal,a.frozen,a.seal);write(a.out,r);print(r['summary'])
