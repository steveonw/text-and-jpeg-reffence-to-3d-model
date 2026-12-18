"""Supervisor: freeze hypotheses before evaluating additional source views."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from check_evidence import verify,require,file_hash
from fixture_views import N,digest,grid,packet_digest,read_packet,manifest,pair,project,images,write

AXES='xyz'


def freeze(inspect_dir,prior,prior_seal,out):
    inspect_dir,prior,out=map(Path,(inspect_dir,prior,out))
    previous=verify(inspect_dir,prior,prior_seal)
    require(not any(out.resolve().is_relative_to(p.resolve()) for p in (inspect_dir,prior)),'Separate output required')
    out.mkdir(parents=True,exist_ok=False)
    rows={}
    for key,old in previous.items():
        packet=inspect_dir/key
        with TemporaryDirectory() as temp:
            root=Path(temp)
            shutil.copytree(packet,root/'packet')
            shutil.copytree(prior/key,root/'previous')
            for name in ('fixture_views.py','fixture_evidence.py','fixture_clearance.py','fixture_hypotheses.py'):
                shutil.copyfile(Path(__file__).with_name(name),root/name)
            command="import sys;sys.path.insert(0,'.');from fixture_hypotheses import inspect;inspect('packet','previous','result')"
            subprocess.run([sys.executable,'-I','-B','-c',command],cwd=root,check=True)
            require(packet_digest(packet)==packet_digest(root/'packet')==old['input_sha256'],'Packet changed')
            require(digest(prior/key)==digest(root/'previous')==old['output_sha256'],'Prior output changed')
            shutil.copytree(root/'result',out/key)
        rows[key]=dict(input_sha256=old['input_sha256'],prior_output_sha256=old['output_sha256'],
                       output_sha256=digest(out/key))
    write(out/'freeze.json',rows)
    return file_hash(out/'freeze.json')


def independent_ranking(variants,axis):
    """Compare candidate ray sets directly in XYZ; no public ranking function."""
    result=[]
    for new in AXES:
        if new==axis or len(variants)<2:continue
        dim=AXES.index(new)
        masks=[a.any(dim) for a in variants]
        signature=[a.tobytes() for a in masks]
        groups={s:signature.count(s) for s in set(signature)}
        pairs=list(combinations(range(len(variants)),2))
        pixel_sum=sum(int((masks[i]!=masks[j]).sum()) for i,j in pairs)
        separated=sum(not np.array_equal(masks[i],masks[j]) for i,j in pairs)
        # Verify the controlled synthetic relief signal separately using the
        # historical exact renderer. This is not an independent physical shader.
        shade=[[images(project(a,v))['clay'] for v in pair(new)] for a in variants]
        relief_by={v:sum(not np.array_equal(shade[i][q],shade[j][q]) for i,j in pairs)
                   for q,v in enumerate(pair(new))}
        relief_sep=sum(any(not np.array_equal(shade[i][q],shade[j][q]) for q in (0,1)) for i,j in pairs)
        joint={(s,*(im.tobytes() for im in shades)) for s,shades in zip(signature,shade)}
        result.append(dict(axis=new,cameras=pair(new),variant_count=len(variants),pairs=len(pairs),
                           distinct_mask_signatures=len(groups),largest_mask_group=max(groups.values()),
                           mask_separated_pairs=separated,mask_differing_pixels_sum=pixel_sum,
                           controlled_relief_separated_pairs=relief_sep,
                           controlled_relief_pairs_by_camera=relief_by,
                           distinct_combined_signatures=len(joint)))
    result.sort(key=lambda r:(-r['mask_separated_pairs'],r['largest_mask_group'],
                              -r['mask_differing_pixels_sum'],-r['controlled_relief_separated_pairs'],r['axis']))
    return result


def private_views(folder,axis,truth):
    require(json.loads((folder/'cameras.json').read_bytes())==manifest(axis),'Invalid private calibration')
    observations={}
    for v in pair(axis):
        observations[v]={}
        expected=images(project(truth,v))
        for kind in ('mask','clay'):
            with Image.open(folder/f'{v}-{kind}.png') as im:
                actual=np.array(im)
            require(actual.dtype==np.uint8 and np.array_equal(actual,expected[kind]),'Invalid held-out view')
            observations[v][kind]=actual
    return observations


def evaluate_axis(variants,indices,truth,group,axis,primary):
    views=private_views(group,axis,truth)
    mask_survivors=[];primary_relief_survivors=[];paired_relief_survivors=[]
    for i in indices:
        a=variants[i]
        # Use complete independent occupancy rays, not source labels.
        if not np.array_equal(a.any(AXES.index(axis)),truth.any(AXES.index(axis))):continue
        mask_survivors.append(i)
        same={v:np.array_equal(images(project(a,v))['clay'],views[v]['clay']) for v in pair(axis)}
        if same[primary]:primary_relief_survivors.append(i)
        if all(same.values()):paired_relief_survivors.append(i)
    return dict(axis=axis,primary_camera=primary,mask_survivor_indices=mask_survivors,
                primary_controlled_relief_survivor_indices=primary_relief_survivors,
                paired_controlled_relief_survivor_indices=paired_relief_survivors,
                mask_rejected=len(indices)-len(mask_survivors),
                outcome='outside_proposed_set' if not mask_survivors else
                        'one_mask_compatible_not_certified' if len(mask_survivors)==1 else 'multiple_mask_compatible')


def score(root,prior,prior_seal,frozen,seal):
    root,prior,frozen=map(Path,(root,prior,frozen))
    old=verify(root/'inspect',prior,prior_seal)
    records=verify(root/'inspect',frozen,seal)
    require(all(records[k]['prior_output_sha256']==old[k]['output_sha256'] for k in old),'Prior prediction changed')
    # Only now may the evaluator access private information.
    index=json.loads((root/'evaluate/index.json').read_bytes())
    require(index['version']==2 and set(records)==set(index['cases']) and len(records)==15,'Unexpected case set')
    results={}
    groups={}
    for key,receipt in records.items():
        label=index['cases'][key];packet=root/'inspect'/key
        candidate=grid(packet/'candidate.npy')
        truth=grid(root/'evaluate'/key/'truth.npy')
        a=np.load(frozen/key/'variants.npy',allow_pickle=False)
        r=json.loads((frozen/key/'hypotheses.json').read_bytes())
        axis=label['axes']['inspect'];dim=AXES.index(axis);source_hit=truth.any(dim)
        require(r['packet_sha256']==receipt['input_sha256']==label['packet_sha256'] and
                r['candidate_sha256']==file_hash(packet/'candidate.npy') and
                r['prior_output_sha256']==receipt['prior_output_sha256'],'Wrong hypothesis identity')
        require(a.dtype==bool and a.ndim==4 and a.shape[1:]==(N,)*3 and len(a)==len(r['hypotheses']),'Bad variant array')
        require(r['hypotheses'][0]['id']=='no_change' and np.array_equal(a[0],candidate),'No-change baseline is missing')
        require(not any(r['claims'].values()),'Unsupported geometry or edit claim')
        compatible=[];same_truth=[];seen=set()
        for j,(v,h) in enumerate(zip(a,r['hypotheses'])):
            hit=v.any(dim)
            expected=(int((hit&~source_hit).sum()),int((~hit&source_hit).sum()))
            supplied=h['supplied']
            require(expected==(supplied['excess_rays'],supplied['missing_rays']) and
                    supplied['mask_compatible']==(expected==(0,0)),'Invalid source constraint comparison')
            sha=sha256(v.astype('u1').tobytes()).hexdigest()
            require(sha==h['geometry_sha256'] and sha not in seen and
                    h['changed_cells']==int((v!=candidate).sum()),'Variant identity/count error')
            seen.add(sha)
            if expected==(0,0):compatible.append(j)
            if np.array_equal(v,truth):same_truth.append(j)
        expected_rank=independent_ranking(a[compatible],axis)
        require(expected_rank==r['ranking'],'Independent camera ranking disagrees')
        proposed=r['recommendation']
        if expected_rank and (expected_rank[0]['mask_separated_pairs'] or expected_rank[0]['controlled_relief_separated_pairs']):
            top=expected_rank[0]
            require(proposed is not None and proposed['axis']==top['axis'] and
                    proposed['primary_camera']==max(top['cameras'],key=lambda v:top['controlled_relief_pairs_by_camera'][v]),
                    'Not the highest-ranked diagnostic camera')
        else:
            require(proposed is None,'Unsupported camera request')
        alternatives={}
        for row in expected_rank:
            new=row['axis'];loc='independent' if new==label['axes']['independent'] else 'sealed'
            require(new==label['axes'][loc],'Unexpected additional source axis')
            first=max(row['cameras'],key=lambda v:row['controlled_relief_pairs_by_camera'][v])
            alternatives[new]=evaluate_axis(a,compatible,truth,root/'evaluate'/key/loc,new,first)
            alternatives[new]['source_group_evaluator_only']=loc
        selected=alternatives[proposed['axis']] if proposed else None
        results[key]=dict(**receipt,family=label['family'],candidate=label['candidate'],design=label['design'],
                clean=bool(np.array_equal(candidate,truth)),source_status=r['source_status'],action=r['action'],
                initial_variant_count=len(a),initial_compatible_indices=compatible,
                no_change_mask_compatible=0 in compatible,exact_truth_variant_indices_evaluator_only=same_truth,
                hypothesis_ids=[h['id'] for h in r['hypotheses']],ranking=r['ranking'],
                recommendation=proposed,selected_source_evaluation=selected,other_source_evaluations=alternatives)
        groups.setdefault(receipt['input_sha256'],[]).append(results[key])
    identical=[g for g in groups.values() if len(g)>1]
    require(len(identical)==3 and all(len(g)==3 and len({r['output_sha256'] for r in g})==1 and
            all(r['recommendation']['axis']=='z' for r in g) for g in identical),'Identical-input ambiguity not preserved')
    selected=[r for r in results.values() if r['recommendation']]
    summary=dict(cases=len(results),initial_hypotheses=sum(r['initial_variant_count'] for r in results.values()),
                 no_change_compatible=sum(r['no_change_mask_compatible'] for r in results.values()),
                 camera_requests=len(selected),requests_with_mask_discrimination=sum(r['ranking'][0]['mask_separated_pairs']>0 for r in selected),
                 selected_view_reduced_mask_set=sum(r['selected_source_evaluation']['mask_rejected']>0 for r in selected),
                 selected_view_outside_proposed_set=sum(r['selected_source_evaluation']['outcome']=='outside_proposed_set' for r in selected),
                 selected_view_one_mask_compatible=sum(r['selected_source_evaluation']['outcome']=='one_mask_compatible_not_certified' for r in selected),
                 selected_view_multiple_mask_compatible=sum(r['selected_source_evaluation']['outcome']=='multiple_mask_compatible' for r in selected),
                 exact_truth_variant_present=sum(bool(r['exact_truth_variant_indices_evaluator_only']) for r in results.values()),
                 identical_groups=len(identical),selected_axis_counts={axis:sum(r['recommendation']['axis']==axis for r in selected) for axis in AXES},
                 edit_authorizations=0)
    return dict(version=1,seed=index['seed'],prior_freeze_sha256=prior_seal,freeze_sha256=seal,summary=summary,cases=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    f=sub.add_parser('freeze')
    for name in ('inspect_dir','prior'):f.add_argument(name,type=Path)
    f.add_argument('prior_seal');f.add_argument('out',type=Path)
    s=sub.add_parser('score');s.add_argument('root',type=Path);s.add_argument('prior',type=Path)
    s.add_argument('prior_seal');s.add_argument('frozen',type=Path);s.add_argument('seal');s.add_argument('report',type=Path)
    x=p.parse_args()
    if x.action=='freeze':print(freeze(x.inspect_dir,x.prior,x.prior_seal,x.out))
    else:
        require(not x.report.exists() and not any(x.report.resolve().is_relative_to(v.resolve()) for v in (x.root,x.prior,x.frozen)),
                'Fresh report path required')
        r=score(x.root,x.prior,x.prior_seal,x.frozen,x.seal);write(x.report,r);print(r['summary'])
