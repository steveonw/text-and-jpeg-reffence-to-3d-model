"""09A.4 public counterfactual geometry and diagnostic camera ranking.

Only a neutral packet and its frozen public 09A.3 outputs are read.
Variants are disposable arrays, never edits or claims of source truth.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy import ndimage

from fixture_views import N, digest, packet_digest, pair, project, images, read_packet, write
from fixture_evidence import trace, pixel_indices, EXCESS, MISSING, CONFLICT, UNSEEN
from fixture_clearance import query

FILES={'clearance.json','atlas.npy','sections.png','evidence.json','states.npy'}
AXES='xyz'


def hash_grid(a):
    return sha256(a.astype('u1').tobytes()).hexdigest()


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read_previous(packet,prior):
    prior=Path(prior)
    require({p.name for p in prior.iterdir()}==FILES,'Invalid prior output files')
    signature=digest(prior)
    e=json.loads((prior/'evidence.json').read_bytes())
    c=json.loads((prior/'clearance.json').read_bytes())
    s=np.load(prior/'states.npy',allow_pickle=False)
    widths=np.load(prior/'atlas.npy',allow_pickle=False)
    current,states,_=trace(packet)
    require(e==current and s.dtype==np.uint8 and np.array_equal(s,states),'Prior evidence disagrees with packet')
    require(c['packet_sha256']==e['packet_sha256'] and c['candidate_sha256']==e['candidate_sha256']
            and c['source_status']==e['status'],'Prior measurement identity mismatch')
    require(widths.shape==(3,N,N+1,N+1) and widths.dtype==np.uint8,'Invalid atlas')
    require(c['cell_size_world']==1/N and c['gauge_cap_cells']==24,'Invalid measurement units')
    return e,c,s,widths,signature


def source_constraints(axis,observations):
    stack=np.stack([observations[v]['mask'][pixel_indices(v)] for v in pair(axis)])
    positive=(stack==255).any(0)
    negative=(stack==0).any(0)
    return positive&~negative,negative&~positive,positive&negative,(stack==128).all(0),(stack==128).sum(0)==1


def compare_public(a,axis,obs):
    foreground,background,conflict,unknown,single=source_constraints(axis,obs)
    hit=a.any(axis=AXES.index(axis))
    relief={}
    for v in pair(axis):
        prediction=images(project(a,v))
        shared=(obs[v]['mask']==255)&(prediction['mask']>0)
        # Conflicts are not used even as supporting relief differences.
        pix=pixel_indices(v)
        bad=np.zeros_like(conflict)
        bad[pix]=conflict
        relief[v]=int((shared&~bad&(prediction['clay']!=obs[v]['clay'])).sum())
    extra=int((background&hit).sum())
    lost=int((foreground&~hit).sum())
    return dict(excess_rays=extra,missing_rays=lost,
                conflict_rays=int(conflict.sum()),unobserved_rays=int(unknown.sum()),single_view_rays=int(single.sum()),
                relief_pixels_by_camera=relief,
                mask_compatible=extra==0 and lost==0)


def slab_features(a,measurement,widths):
    """Candidate-only planar feature discovery, no case-family or private probe."""
    pts=np.argwhere(a); lo=pts.min(0); hi=pts.max(0)+1; size=hi-lo
    dim=int(np.argmin(size));uv=[k for k in range(3) if k!=dim]
    if size[dim]>.65*min(size[uv]) or min(size[uv])<16:
        return []
    sections=np.moveaxis(a,dim,0)
    area=int(np.prod(size[uv]))
    low=sections[lo[dim]];high=sections[hi[dim]-1]
    # The two axial end sections must cover most of their bounding rectangle.
    if min(low.sum(),high.sum()) < .65*area:
        return []
    holes=(ndimage.binary_fill_holes(low)&~low)|(ndimage.binary_fill_holes(high)&~high)
    labels,count=ndimage.label(holes)
    regions=[]
    for n in range(1,count+1):
        footprint=labels==n
        if footprint.sum()>=4:
            regions.append(('candidate_enclosed_aperture',footprint))
    # For a slab without a visible candidate aperture, sample one centered disk
    # as a declared exploratory hypothesis, not an observed source feature.
    if not regions:
        c=(lo[uv]+hi[uv])/2
        radius=max(2,int(round(min(size[uv])/6)))
        u,v=np.ogrid[:N,:N]
        regions=[('exploratory_center_disk',(u+.5-c[0])**2+(v+.5-c[1])**2<radius**2)]
    regions.sort(key=lambda item:tuple(np.argwhere(item[1]).mean(0)))
    out=[]
    for origin,mask in regions[:2]:
        pt=np.argwhere(mask)
        bounds=[[int(z.min()),int(z.max()+1)] for z in pt.T]
        center=[int(round((l+h)/2)) for l,h in bounds]
        corridor=[[max(0,l-2),min(N,h+2)] for l,h in bounds]
        query_result=query(widths,axis=AXES[dim],start=int(lo[dim]),stop=int(hi[dim]),
                           center=center,bounds=corridor)
        # Validate candidate section coordinates using the public section record.
        require(measurement['sections'][AXES[dim]][int(lo[dim])]['occupied']==int(low.sum()),
                'Section record disagrees with candidate')
        features=dict(origin=origin,axis=AXES[dim],axial_range=[int(lo[dim]),int(hi[dim])],
                      transverse_axes=[AXES[k] for k in uv],footprint_bounds=bounds,
                      footprint_cells=int(mask.sum()),candidate_width_cells=query_result['width_cells'],
                      candidate_center_boundaries=center,corridor_bounds=corridor)
        out.append((features,mask))
    return out


def generate_variants(candidate,axis,states,widths,measurement,public):
    """Propose no-change plus bounded illustrative alternatives; do not apply any."""
    entries=[('no_change',candidate.copy(),dict(kind='retain_candidate'))]
    features=[]
    removed=candidate & ~(states==EXCESS)
    if not np.array_equal(candidate,removed):
        entries.append(('remove_observed_excess',removed.copy(),
                        dict(kind='hypothetical_subtract_certified_empty_ray_cells')))
    if np.any(states==MISSING):
        dim=AXES.index(axis)
        bbox=np.argwhere(candidate)[:,dim]
        low,high=int(bbox.min()),int(bbox.max())
        d1=low+(high-low)//4;d2=high-(high-low)//4
        if d1==d2:d1,d2=N//4,3*N//4
        empty_rays=np.moveaxis(states==MISSING,dim,-1).any(-1)
        for name,d in [('near_low_depth',d1),('near_high_depth',d2)]:
            v=removed.copy()
            lines=np.moveaxis(v,dim,-1)
            lines[:,:,d]|=empty_rays
            entries.append((name,v,dict(kind='illustrative_one_hit_per_missing_ray',
                                       axis=axis,index=d,not_a_depth_estimate=True)))
    if not public['excess_rays'] and not public['missing_rays'] and not public['conflict_rays']:
        for j,(f,footprint) in enumerate(slab_features(candidate,measurement,widths)):
            features.append(f)
            dim=AXES.index(f['axis']);lo,hi=f['axial_range'];t=hi-lo
            for name,depth in [('filled',0),('shallow',max(1,t//4)),('deep',max(2,3*t//4)),('through',t)]:
                v=candidate.copy()
                sections=np.moveaxis(v,dim,0)
                sections[lo:hi,footprint]=True
                if depth:sections[hi-depth:hi,footprint]=False
                entries.append((f'feature_{j}_{name}',v,
                                dict(kind='illustrative_aperture',feature=j,depth_cells=depth,
                                     assumed_from='positive_axis_end')))
    return entries,features


def signatures(a,axis):
    m=np.packbits(project(a,axis+'+')>0).tobytes()
    relief=b''.join(images(project(a,v))['clay'].tobytes() for v in pair(axis))
    return m,relief


def rank_cameras(compatible,observed_axis):
    """Each axis group counts once. Masks primary; synthetic relief secondary."""
    rows=[]
    for axis in AXES:
        if axis==observed_axis:continue
        sig=[signatures(a,axis) for a in compatible]
        if len(sig)<2:continue
        masks=[v[0] for v in sig];reliefs=[v[1] for v in sig]
        counts={m:masks.count(m) for m in set(masks)}
        pairs=list(combinations(range(len(sig)),2))
        mask_pairs=sum(masks[i]!=masks[j] for i,j in pairs)
        relief_pairs=sum(reliefs[i]!=reliefs[j] for i,j in pairs)
        total_mask_pixels=sum(int(np.count_nonzero(np.unpackbits(np.frombuffer(masks[i],dtype='u1'))!=
                                                  np.unpackbits(np.frombuffer(masks[j],dtype='u1'))))
                              for i,j in pairs)
        rows.append(dict(axis=axis,cameras=pair(axis),variant_count=len(sig),pairs=len(pairs),
                         distinct_mask_signatures=len(counts),largest_mask_group=max(counts.values()),
                         mask_separated_pairs=mask_pairs,mask_differing_pixels_sum=total_mask_pixels,
                         controlled_relief_separated_pairs=relief_pairs,
                         controlled_relief_pairs_by_camera={v:sum(reliefs[i][q*N*N:(q+1)*N*N]!=reliefs[j][q*N*N:(q+1)*N*N] for i,j in pairs) for q,v in enumerate(pair(axis))},
                         distinct_combined_signatures=len(set(sig))))
    rows.sort(key=lambda r:(-r['mask_separated_pairs'],r['largest_mask_group'],
                            -r['mask_differing_pixels_sum'],-r['controlled_relief_separated_pairs'],r['axis']))
    return rows


def inspect(packet,previous,out):
    packet,previous,out=map(Path,(packet,previous,out))
    require(not out.resolve().is_relative_to(packet.resolve()) and
            not out.resolve().is_relative_to(previous.resolve()),'Use a separate output')
    packet_hash=packet_digest(packet)
    evidence,measure,states,widths,prior_digest=read_previous(packet,previous)
    axis,candidate,observations=read_packet(packet,allow_unknown=True)
    public=compare_public(candidate,axis,observations)
    raw,features=generate_variants(candidate,axis,states,widths,measure,public)
    models=[];rows=[];seen={}
    for name,a,details in raw:
        sha=hash_grid(a)
        if sha in seen:
            rows[seen[sha]]['aliases'].append(name)
            continue
        idx=len(models);seen[sha]=idx;models.append(a)
        rows.append(dict(id=name,aliases=[],geometry_sha256=sha,operation=details,
                         changed_cells=int(np.count_nonzero(a!=candidate)),
                         supplied=compare_public(a,axis,observations)))
    viable=[a for a,r in zip(models,rows) if r['supplied']['mask_compatible']]
    ranking=rank_cameras(viable,axis)
    recommendation=None
    def camera_choice(row,rationale):
        # One new source picture is the request. Opposite masks are redundant;
        # the controlled relief prediction breaks the sign tie only.
        primary=max(row['cameras'],key=lambda v:row['controlled_relief_pairs_by_camera'][v])
        return dict(axis=row['axis'],primary_camera=primary,optional_opposite=next(v for v in row['cameras'] if v!=primary),
                    rationale=rationale)
    if public['conflict_rays']:
        action='reconcile_conflicting_observations'
    elif ranking and ranking[0]['mask_separated_pairs']>0:
        action='request_discriminating_source_view'
        recommendation=camera_choice(ranking[0],'mask_disagreement_between_compatible_counterfactuals')
    elif ranking and ranking[0]['controlled_relief_separated_pairs']>0:
        action='request_controlled_relief_source_view'
        recommendation=camera_choice(ranking[0],'controlled_synthetic_relief_only_not_depth')
    elif public['excess_rays'] or public['missing_rays']:
        action='observed_contradiction_no_edit'
    elif public['unobserved_rays'] or public['single_view_rays']:
        action='request_missing_observations_or_abstain'
    else:
        action='no_demonstrated_defect_abstain'
    report=dict(version=1,packet_sha256=packet_hash,candidate_sha256=evidence['candidate_sha256'],
                prior_output_sha256=prior_digest,observed_axis=axis,
                source_status=evidence['status'],public_observation=public,
                hypotheses=rows,features=features,compatibility_scope='available nonconflicting mask rays; not certification',appearance_alternative={
                    'kind':'painted_mark_or_material_only','geometry':'no_change',
                    'status':'not_testable_with_mask_and_simulated_clay_only',
                    'needed_observation':'registered color/material or calibrated lighting; not geometry depth'},
                ranking=ranking,recommendation=recommendation,action=action,
                claims={'geometry_edit_authorized':False,'source_shape_certified':False,
                        'candidate_rerender_is_source_evidence':False,'hypothesis_set_exhaustive':False})
    require(packet_digest(packet)==packet_hash and digest(previous)==prior_digest,'Input changed')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'hypotheses.json',report)
    np.save(out/'variants.npy',np.stack(models),allow_pickle=False)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('packet','previous','out'):p.add_argument(name,type=Path)
    a=p.parse_args();r=inspect(a.packet,a.previous,a.out)
    print(json.dumps({k:r[k] for k in ('action','recommendation','source_status','ranking')},indent=2))
