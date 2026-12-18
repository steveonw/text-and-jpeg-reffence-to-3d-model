"""Freeze public atlas outputs, then independently evaluate private corridor probes."""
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
from check_evidence import require, file_hash, verify, score_case
from fixture_views import N, digest, grid, packet_digest, write
from fixture_clearance import AXES,CAP,query,evidence_link


def run_one(packet,destination):
    before=packet_digest(packet)
    with TemporaryDirectory() as temp:
        root=Path(temp)
        shutil.copytree(packet,root/'packet')
        for name in ('fixture_views.py','fixture_evidence.py','fixture_clearance.py'):
            shutil.copyfile(Path(__file__).with_name(name),root/name)
        subprocess.run([sys.executable,'-I','-B','-c',
            "import sys;sys.path.insert(0,'.');from fixture_clearance import inspect;inspect('packet','result')"],
            cwd=root,check=True)
        require(before==packet_digest(root/'packet')==packet_digest(packet),'Input changed during inspection')
        shutil.copytree(root/'result',destination)
    return dict(input_sha256=before,output_sha256=digest(destination))


def freeze(inspect_dir,out):
    inspect_dir,out=Path(inspect_dir),Path(out)
    packets=sorted(inspect_dir.iterdir())
    require(packets and not out.resolve().is_relative_to(inspect_dir.resolve()),'Invalid input or output')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'freeze.json',{p.name:run_one(p,out/p.name) for p in packets})
    return file_hash(out/'freeze.json')


def independent_atlas(a):
    """Separate maximum-filter algorithm, no summed-area tables."""
    result=np.zeros((3,N,N+1,N+1),dtype='u1')
    for dim in range(3):
        volume=np.moveaxis(a,dim,0)
        for r in range(1,CAP//2+1):
            occupied=ndimage.maximum_filter(volume,size=(1,2*r,2*r),mode='constant',cval=True)
            target=result[dim,:,r:N-r+1,r:N-r+1]
            target[~occupied[:,r:N-r+1,r:N-r+1]]=2*r
    return result


def direct_profile(a,probe):
    """Independent explicit scan of each square at each private axial coordinate."""
    dim=AXES.index(probe['axis'])
    axes=[i for i in range(3) if i!=dim]
    u,v=probe['center']
    b=probe['bounds']
    cap=2*min(CAP//2,u-b[0][0],b[0][1]-u,v-b[1][0],b[1][1]-v)
    profile=[]
    for k in range(probe['start'],probe['stop']):
        width=0
        for r in range(1,cap//2+1):
            cuts=[slice(None)]*3
            cuts[dim]=k
            cuts[axes[0]]=slice(u-r,u+r)
            cuts[axes[1]]=slice(v-r,v+r)
            if np.any(a[tuple(cuts)]):
                break
            width=2*r
        profile.append(width)
    return profile


def topology(a):
    solid=int(ndimage.label(a)[1])
    air=int(ndimage.label(np.pad(~a,1,constant_values=True),structure=np.ones((3,)*3))[1])-1
    return dict(components_6=solid,enclosed_air_26=air)


def score(root,frozen,seal):
    root,frozen=Path(root),Path(frozen)
    records=verify(root/'inspect',frozen,seal)
    # No private files read until every public digest has been verified.
    index=json.loads((root/'evaluate/index.json').read_bytes())
    require(index['version']==2 and set(records)==set(index['cases']) and len(records)==15,'Unexpected suite')
    results={}
    groups={}
    for key,rec in records.items():
        entry=index['cases'][key]
        before=packet_digest(root/'inspect'/key)
        candidate=grid(root/'inspect'/key/'candidate.npy')
        truth=grid(root/'evaluate'/key/'truth.npy')
        directory=frozen/key
        evidence=json.loads((directory/'evidence.json').read_bytes())
        report=json.loads((directory/'clearance.json').read_bytes())
        widths=np.load(directory/'atlas.npy',allow_pickle=False)
        states=np.load(directory/'states.npy',allow_pickle=False)
        require(report['packet_sha256']==before and report['candidate_sha256']==file_hash(root/'inspect'/key/'candidate.npy')
                and report['source_status']==evidence['status'],'Wrong report identity')
        require(widths.dtype==np.uint8 and np.array_equal(widths,independent_atlas(candidate)),'Atlas differs from independent filter')
        # Verify every slice, independent of section writer.
        for dim,axis in enumerate(AXES):
            rows=report['sections'][axis]
            require(len(rows)==N,'Missing sections')
            for k,row in enumerate(rows):
                cut=[slice(None)]*3;cut[dim]=k;cut=tuple(cut)
                require(row['index']==k and row['world_center']==(k+.5-N/2)/N
                        and row['occupied']==int(candidate[cut].sum())
                        and row['area_world2']==int(candidate[cut].sum())/N**2
                        and list(row['evidence_cells'].values()) and
                        all(row['evidence_cells'][name]==int((states[cut]==i).sum())
                            for i,name in enumerate(('foreground_unknown','observed_empty','excess','possible_missing','conflict','unobserved'))),
                        'Incorrect section record')
        measured=query(widths,**entry['probe'])
        expected=direct_profile(candidate,entry['probe'])
        require(measured['profile_cells']==expected,'Private gauge disagrees with direct scan')
        target=direct_profile(truth,entry['probe'])
        base=score_case(root,frozen,key,entry,rec)
        links=evidence_link(candidate,states,evidence,measured)
        # Independently verify blocker cell membership and all ray projections.
        dim=AXES.index(entry['probe']['axis']); viewdim=AXES.index(evidence['direction_group'])
        for cell in links['first_failing_gauge_blockers']:
            coord=cell['xyz'];origin=coord.copy();origin[viewdim]=0
            require(candidate[tuple(coord)] and cell['ray_origin_xyz']==origin
                    and coord[dim] in measured['bottleneck_indices'],'Invalid blocker link')
        for finding in links['linked_09a2_findings']:
            for cam in evidence['calibration']['views']:
                world=np.asarray(finding['origin_xyz'])+.5-N/2
                xy=[int(N/2+np.dot(world,cam[k])) for k in ('right','down')]
                require(finding['cameras'][cam['id']]['pixel_xy']==xy,'Wrong linked pixel')
        results[key]=dict(**base,family=entry['family'],measurement=measured,
                          source_width_cells_evaluator_only=min(target),
                          candidate_topology=topology(candidate),source_topology_evaluator_only=topology(truth),
                          first_failing_blocker_cells=len(links['first_failing_gauge_blockers']),
                          linked_findings=len(links['linked_09a2_findings']),
                          linked_excess_blockers=sum(x['constraint']=='excess' for x in links['first_failing_gauge_blockers']),
                          corridor_evidence_cells=links['corridor_evidence_cells'])
        groups.setdefault(rec['input_sha256'],[]).append(results[key])
    identical=[g for g in groups.values() if len(g)>1]
    require(len(identical)==3 and all(len(g)==3 and len({x['output_sha256'] for x in g})==1
            and all(x['status']=='compatible_unresolved' for x in g) for g in identical),'Plate ambiguity not preserved')
    outcomes={v['candidate']:v for v in results.values()}
    require(all(outcomes[k]['measurement']['width_cells']==v for k,v in
                {'solid':0,'blind':0,'intact':4,'bridge':0,'missing-thumb':4,
                 'offset-open':8,'offset-thin-web':0,'offset-throat':4}.items()),'Unexpected fixture measurement')
    require(outcomes['offset-thin-web']['status']=='compatible_unresolved','Hidden web became falsely observable')
    summary=dict(cases=len(records),atlas_values_checked=len(records)*3*N*(N+1)**2,
                 section_records_checked=len(records)*3*N,private_profile_positions_checked=sum(len(v['measurement']['profile_cells']) for v in results.values()),
                 clean_controls=sum(v['clean'] for v in results.values()),
                 visible=sum(v['status']=='silhouette_disagreement' for v in results.values()),
                 unresolved_errors=sum(not v['clean'] and v['status']=='compatible_unresolved' for v in results.values()),
                 identical_groups=len(identical),measured_profiles_matching=len(records))
    return dict(version=1,seed=index['seed'],freeze_sha256=seal,summary=summary,cases=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    f=sub.add_parser('freeze');f.add_argument('inspect_dir',type=Path);f.add_argument('out',type=Path)
    s=sub.add_parser('score');s.add_argument('root',type=Path);s.add_argument('frozen',type=Path);s.add_argument('seal');s.add_argument('report',type=Path)
    a=p.parse_args()
    if a.action=='freeze':
        print(freeze(a.inspect_dir,a.out))
    else:
        require(not a.report.exists() and not any(a.report.resolve().is_relative_to(x.resolve()) for x in (a.root,a.frozen)),'Use a fresh report path')
        result=score(a.root,a.frozen,a.seal);write(a.report,result);print(result['summary'])
