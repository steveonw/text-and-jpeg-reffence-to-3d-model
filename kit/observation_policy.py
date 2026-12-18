"""09A.7 public-only one-observation acquisition policies. No evaluator imports.

The morphology alternatives and scores are SIMULATIONS of candidate variants,
not predictions of source measurements, and never passed to the real editor.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import numpy as np
from scipy import ndimage as ndi
from fixture_views import N, project, write
from fixture_evidence import pixel_indices
from fixture_edits import Evidence, hash_grid, LIMIT, residual
from agent_trial import context, menu, choose_edits, deterministic_view, choose_axis_note, initial_group, tree_hash, verify, mask_res

SENSORS=('mask','range')
POLICIES=('fixed','random','legacy','frontier')
RANDOM_SALT='09a7-fixed-random-v1'

def legal(options,sensor):
    if sensor not in SENSORS:raise ValueError('Unexpected sensor')
    return sorted(x for x in options if x.startswith(sensor+':'))

def simulate_constraints(base,ev,view,depth,sensor):
    """Fast, synthetic candidate-world constraints for PLANNING only."""
    d='xyz'.index(view[0]);w=depth[pixel_indices(view)];fg=w>0;bg=~fg
    free=ev.free.copy();hit=ev.occupied.copy()
    free|=np.broadcast_to(np.expand_dims(bg,d),base.shape)
    if sensor=='range':
        v=np.arange(N).reshape([N if i==d else 1 for i in range(3)])
        k=np.expand_dims(w.astype('i2'),d)
        if view.endswith('+'):
            free|=v>=k;hit|=(v==k-1)&(k>0)
        else:
            free|=v<N-k;hit|=(v==N-k)&(k>0)
    axis='xyz'.index(ev.axis)
    conflicts=ev.conflicts+int((free&hit).sum())+int((ev.foreground&free.all(axis)).sum())+int((fg&free.all(d)).sum())
    protected=ev.protected|(base&hit)|(base&np.expand_dims(fg&(base.sum(d)==1),d))
    return Evidence(ev.axis,ev.foreground,ev.background,free,hit,protected,conflicts,ev.samples,ev.identity),(d,fg,bg)

def select_grid(base,ev,extra,rows):
    choice=choose_edits(rows)
    if choice=='none':return base.copy()
    from fixture_edits import dry_run
    return dry_run(base,next(r['proposal'] for r in rows if r['id']==choice),ev)

def alternatives(base,ev,variants):
    """Uniformly weighted, deduplicated illustrative worlds consistent with observed masks/range.
    No target truth. An empty set means the proposal family is insufficient.
    """
    raw=[base,*variants[1:]]
    for structure in [ndi.generate_binary_structure(3,1),np.ones((3,3,3),bool),
                      np.ones((3,1,1),bool),np.ones((1,3,1),bool),np.ones((1,1,3),bool)]:
        raw += [ndi.binary_opening(base,structure),ndi.binary_closing(base,structure)]
    worlds=[];seen=set()
    for a in raw:
        w=(a&~ev.free)|ev.occupied
        if not w.any() or ev.conflicts or any(np.any(r) for r in residual(w,ev)):continue
        h=hash_grid(w)
        if h in seen:continue
        seen.add(h);worlds.append(w)
    return worlds

def sim_gain(base,ev,baseline,world,option,depth):
    """Evidence-only supported_all proxy, with public gate and simulated range nonregression.
    Do not confuse the expected gain over these hypothetical worlds with ground truth.
    """
    sensor,view=option.split(':');e,extra=simulate_constraints(base,ev,view,depth,sensor)
    candidate=(base&~e.free)|e.occupied
    veto_gain=int((baseline!=world).sum())-int((base!=world).sum())
    if e.conflicts or not candidate.any() or int((base!=candidate).sum())>LIMIT:return veto_gain
    from fixture_edits import make_proposal
    if np.array_equal(base,candidate):return veto_gain
    _,v=verify(base,make_proposal(base,candidate,e,'simulated'),e,extra)
    # The old gate uses per-ray exact range. The closed-form synthetic edit
    # must not introduce a new mismatch on a simulated range ray either.
    if sensor=='range':
        if np.any((project(candidate,view)!=depth)&(project(base,view)==depth)):return veto_gain
    if not v['eligible']:return veto_gain
    return int((baseline!=world).sum())-int((candidate!=world).sum())

def enrich(p,diag,g):
    base,ev,extra,rows=menu(p,diag/'clearance',diag/'hyp',None)
    baseline=select_grid(base,ev,extra,rows)
    variants=np.load(diag/'hyp/variants.npy',allow_pickle=False)
    worlds=alternatives(base,ev,variants)
    scores={}
    for opt in g['availability']:
        sensor,view=opt.split(':');old=project(base,view)
        gains=[];diff=[];sigs=set()
        for w in worlds:
            depth=project(w,view)
            image=depth>0 if sensor=='mask' else depth
            comp=old>0 if sensor=='mask' else old
            sigs.add(image.tobytes())
            diff.append(int((image!=comp).sum()))
            gains.append(sim_gain(base,ev,baseline,w,opt,depth))
        area=old>0;edge=area&~ndi.binary_erosion(area)
        # Depth discontinuities at visible occupied neighbors, not hidden depth.
        jumps=int(((np.abs(np.diff(old.astype('i2'),axis=0))>1)&area[:-1]&area[1:]).sum()+
                  ((np.abs(np.diff(old.astype('i2'),axis=1))>1)&area[:,:-1]&area[:,1:]).sum())
        scores[opt]=dict(simulated_actionable_gain_sum=sum(gains),simulated_positive_worlds=sum(v>0 for v in gains),
             simulated_distinct_readings=len(sigs),simulated_changed_pixels_sum=sum(diff),candidate_boundary_pixels=int(edge.sum()),
             candidate_depth_discontinuities=jumps)
    summary=dict(g);summary['simulated_world_count']=len(worlds);summary['public_option_features']=scores
    return summary

def build_public(initial,diagnostics,old_public,out):
    initial,diagnostics,old_public,out=map(Path,(initial,diagnostics,old_public,out))
    index=json.loads((diagnostics/'index.json').read_bytes())
    old=json.loads((old_public/'dossier.json').read_bytes())
    representatives={}
    for k,g in sorted(index['mapping'].items()):representatives.setdefault(g,k)
    groups=[enrich(initial/representatives[g['group']],diagnostics/g['group'],g) for g in old['groups']]
    out.mkdir(parents=True,exist_ok=False)
    write(out/'dossier.json',dict(version=1,phase='fixed_sensor_quotas',groups=groups,
      constraints='One legal mask and one legal range in SEPARATE arms from the same start; none only if unavailable. Candidate morphology worlds are simulated, no true target outcomes. Negative gain is possible. All policies get the same dossier; editor is fixed.'))
    return groups

def choose(g,sensor,policy):
    opts=legal(g['availability'],sensor)
    if not opts:return 'none'
    if policy=='fixed':return opts[0]
    if policy=='random':
        h=sha256((RANDOM_SALT+g['group']+sensor).encode()).digest()
        return opts[int.from_bytes(h[:8],'big')%len(opts)]
    if policy=='legacy':
        gg=deepcopy(g);gg['availability']=opts
        c=deterministic_view(gg)
        return c if c in opts else opts[0]
    if policy=='frontier':
        f=g['public_option_features'];note=choose_axis_note(g['semantic_note'])
        # Equal quotas, so no invented cross-sensor cost conversion. Primary
        # objective is mean simulated actionable gain (same denominator).
        # Semantic axis is only a tiebreak, as are candidate surface cues.
        def rank(o):
            m=f[o]
            return (-m['simulated_actionable_gain_sum'],-int(note==o.split(':')[1][0]),
                -m['simulated_positive_worlds'],-m['simulated_changed_pixels_sum'],
                -m['candidate_depth_discontinuities'],-m['candidate_boundary_pixels'],o)
        return min(opts,key=rank)
    raise ValueError('Unknown policy')

def validate_choices(groups,choices):
    mapping={g['group']:g for g in groups}
    if set(choices)!=set(mapping):raise ValueError('Missing/extra group')
    for gid,row in choices.items():
        if set(row)!=set(SENSORS):raise ValueError('Wrong sensor keys')
        for s,c in row.items():
            if c not in (legal(mapping[gid]['availability'],s) or ['none']):raise ValueError('Quota or availability violated')

def deterministic_choices(groups):
    return {p:{g['group']:{s:choose(g,s,p) for s in SENSORS} for g in groups} for p in POLICIES}
