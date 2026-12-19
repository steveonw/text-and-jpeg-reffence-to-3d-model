"""NS.16 bounded signed scale brush on certified exact lattice meshes.

A localized brush is a hypothesis. Two externally declared range lineages
and nonparallel axes must support a cell. Occupied first-hit cells imply
whole cells ONLY under the stipulated exact lattice model; never arbitrary
mesh occupancy, real sensor trust, or authorization.
"""
from collections import defaultdict
import math
import numpy as np
from scipy import ndimage
from negative_space_ns8 import (digest, canonical, packet_digest, axes, expand,
    components, validate as validate_packet, _guard, propose as mask_propose)
from negative_space_ns9 import (ANCHORS, sealed, check, ray, registry, calibration, decode)
from negative_space_ns10 import (grid_dict, mesh_hash, scan, boundary_keys,
    lattice_certificate, _editable_face, _patch, audit, valid_audit)

MODES=('add','remove')
POLICIES=('preserve','handle_gain','handle_loss')
MAX_RADIUS=2.0 # in registered pitches, not pixels
MAX_ATTEMPTS=192

def bounds(p,s,brush):
    validate_packet(p);spec=grid_dict(s)
    if tuple(p.grid.shape)!=s.shape:raise ValueError('grid shape')
    if not isinstance(brush,dict) or set(brush)!={'mode','center_world','radius_world','topology'}:raise ValueError('brush schema')
    if brush['mode'] not in MODES or brush['topology'] not in POLICIES:raise ValueError('brush policy')
    c=brush['center_world'];r=brush['radius_world']
    if not isinstance(c,list) or len(c)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in c) or type(r) not in (int,float) or not math.isfinite(r) or not 0<r<=MAX_RADIUS*s.pitch:raise ValueError('brush scale')
    q=(np.asarray(c)-np.asarray(s.origin))/s.pitch
    if (q<0).any() or (q>np.asarray(s.shape)).any():raise ValueError('brush center outside grid')
    # Each selected exact cell is a full unit cube; the center rule is explicit.
    x=np.indices(p.grid.shape,dtype=float)+.5
    ball=np.sum((x-q.reshape(3,1,1,1))**2,axis=0)<=(r/s.pitch)**2+1e-12
    return ball

def _source(m,s,p):
    sc=scan(m,s)
    if not sc.known.all() or not np.array_equal(sc.grid,p.grid):raise ValueError('source binding requires exact known center occupancy')
    return sc

def proposal(m,s,p,brush):
    ball=bounds(p,s,brush);sc=_source(m,s,p)
    hazard=np.zeros_like(p.grid);back=hazard.copy()
    for a,z in enumerate(axes(p)):
        hazard|=expand(z['conflict'],a,p.grid.shape)
        back|=expand(z['bg'],a,p.grid.shape)
    raw=ball & (~p.grid if brush['mode']=='add' else p.grid)
    editable=p.roi&~p.protected
    eligible=raw&editable&~hazard
    if brush['mode']=='add':eligible&=~back
    # Independent NS.8 mask-only diagnostic comparator, same ball + ROI.
    from negative_space_ns8 import Packet
    bounded=Packet(p.grid,p.color,p.roi&ball,p.protected,p.views)
    _,_,j=mask_propose(bounded,brush['mode'])
    return sealed(dict(schema='ns16-brush-v1',source=mesh_hash(m),scan=sc.sha256,spec=grid_dict(s),
        packet=packet_digest(p),brush=brush,raw=np.flatnonzero(raw&editable).tolist(),
        eligible=np.flatnonzero(eligible).tolist(),scope_blocked=np.flatnonzero(raw&~editable).tolist(),
        mask_blocked=np.flatnonzero(raw&editable&~eligible).tolist(),mask_comparator=sorted(j[brush['mode']]),
        lattice=lattice_certificate(m,s,sc.grid) is not None,authorized=False))

def plan(m,s,p,b):
    check(b,'ns16-brush-v1')
    if canonical(proposal(m,s,p,b['brush']))!=canonical(b):raise ValueError('brush differs from replay')
    rays=set()
    for k in b['eligible']:
        pos=np.unravel_index(k,p.grid.shape)
        for a in range(3):
            u,v=(int(pos[i]) for i in range(3) if i!=a)
            for n in (-1,1):rays.add((a,n,u,v))
    # Bounded complete scheduled coverage when possible. Never peer behind a
    # hit: plan all directions through the proposed cells, decode only prefixes.
    ranked=sorted(rays)
    cap=(MAX_ATTEMPTS-2*len(ANCHORS))//2
    if len(ranked)>cap:raise ValueError('brush ray inventory exceeds cap')
    return sealed(dict(schema='ns16-request-v1',brush=b['sha256'],packet=b['packet'],
        blocks=[dict(channel=c,anchors=list(range(len(ANCHORS))),rays=[list(r) for r in ranked]) for c in ('B','C')] if ranked else [],
        attempts=2*(len(ANCHORS)+len(ranked)) if ranked else 0,authorized=False))

def _distinct(w):
    # At least one pair of observations is BOTH cross-lineage and cross-axis.
    return any(a!=b and i!=j for a,i in w for b,j in w)

def evidence(p,b,q,response,trust,expected_registry):
    if digest(trust)!=expected_registry:raise ValueError('registry pin changed')
    registry(p,trust);check(response,'ns16-response-v1')
    if set(response)!={'schema','request','blocks','sha256'} or response['request']!=q['sha256'] or len(response['blocks'])!=len(q['blocks']):raise ValueError('response binding')
    original={v.family for v in p.views}
    empty=defaultdict(set);hit=defaultdict(set);maybe=set();contradictory=set();details=[]
    zs=axes(p);eligible=set(b['eligible'])
    for rq,rs in zip(q['blocks'],response['blocks']):
        ch=rq['channel'];t=trust[ch];line=t['lineage']
        if set(rs)!={'channel','anchors','geometry'} or rs['channel']!=ch or len(rs['geometry'])!=len(rq['rays']):raise ValueError('reply inventory')
        offsets,status,n=calibration(rs['anchors'])
        allowed=t['verified'] and line not in original and t['modality']=='range'
        if not allowed:offsets=[]
        valid=0
        for r,rec in zip(rq['rays'],rs['geometry']):
            e,h,poss,ok=decode(p.grid.shape,r,rec,offsets,t['modality'])
            a,_,u,v=r;z=zs[a]
            if ok and (z['conflict'][u,v] or (rec['state']=='empty' and z['fg'][u,v]) or (rec['state']=='hit' and z['bg'][u,v])):
                contradictory.update(eligible.intersection(map(int,ray(p.grid.shape,r))))
                continue
            if ok:
                valid+=1
                for k in e:empty[k].add((line,a))
                for k in h:hit[k].add((line,a))
                maybe.update(poss)
        details.append(dict(channel=ch,lineage=line,eligible=allowed,calibration=status,offsets=offsets,anchors=n,valid=valid))
    es=set(empty);hs=set(hit);conf=(es&(hs|maybe))|contradictory
    yes,no=(hit,empty) if b['brush']['mode']=='add' else (empty,hit)
    # Ambiguous intervals never certify occupied cells and protect possible
    # material from removal. Any incompatible witnessed state vetoes.
    confirmed={k for k in eligible if _distinct(yes.get(k,set())) and k not in conf and k not in no and k not in maybe}
    veto=(eligible&set(no))-conf
    conflict=eligible&conf
    unknown=eligible-confirmed-veto-conflict
    assert len(eligible)==sum(map(len,(confirmed,veto,conflict,unknown)))
    return dict(confirmed=sorted(confirmed),veto=sorted(veto),conflict=sorted(conflict),
        unknown=sorted(unknown),possible=sorted(eligible&maybe),
        witnesses=[dict(cell=k,empty=[list(t) for t in sorted(empty[k])],hit=[list(t) for t in sorted(hit[k])]) for k in sorted(eligible)],
        details=details),es,hs,maybe

def cavities(g):
    # A padded outside layer separates true bounded empty components from
    # exterior. The exact lattice model uses face connectivity on both sets.
    return components(~np.pad(g,1,constant_values=False))-1

def signature(g,report):
    return dict(solid_components=components(g),cavities=cavities(g),
        surface_components=report['components'],euler=report['euler'])

def topology_guard(before,after,policy):
    if any(before[k]!=after[k] for k in ('solid_components','cavities','surface_components')):return 'component_or_cavity_change'
    change=after['euler']-before['euler']
    if change!={'preserve':0,'handle_gain':-2,'handle_loss':2}[policy]:return 'topology_intent_mismatch'
    return None

def preview(m,s,p,b,q,response,trust,expected_registry):
    if canonical(plan(m,s,p,b))!=canonical(q):raise ValueError('request differs from replay')
    sc=_source(m,s,p);ev,empty,hit,maybe=evidence(p,b,q,response,trust,expected_registry)
    old=lattice_certificate(m,s,sc.grid);raw=p.grid.copy()
    raw.ravel()[ev['confirmed']]=b['brush']['mode']=='add'
    candidate=None;guard=[];keep=[];drop=[];parents=[];postsig=None;postscan=None;changed=[]
    before=signature(p.grid,sc.audit)
    if not ev['confirmed']:guard.append('no_conditionally_confirmed_geometry')
    elif old is None:guard.append('non_lattice_overlay_only')
    else:
        keys=boundary_keys(raw);changed=sorted(set(old)^keys)
        if any(not _editable_face(k,p.roi&~p.protected) for k in changed):guard.append('changed_face_touches_protected_or_outside_scope')
        reasons,_=_guard(p,raw);guard.extend(reasons)
        # A preview must not create newly wrong measured cells elsewhere;
        # opposite witnessed states or ambiguous hit intervals stay protected.
        changed_ids=set(np.flatnonzero(raw!=p.grid).tolist())
        if any(raw.ravel()[k] for k in changed_ids&empty) or any(not raw.ravel()[k] for k in changed_ids&(hit|maybe)):guard.append('new_range_contradiction')
        if not guard:
            try:test,keep,drop,parents=_patch(m,s,old,keys)
            except ValueError:guard.append('candidate_mesh_limits')
            else:
                a=audit(test);postsig=signature(raw,a)
                if not valid_audit(a):guard.append('candidate_topology_invalid')
                why=topology_guard(before,postsig,b['brush']['topology'])
                if why:guard.append(why)
                if lattice_certificate(test,s,raw) is None:guard.append('candidate_lattice_mismatch')
                if not (np.array_equal(test.positions[:len(m.positions)],m.positions) and np.array_equal(test.rgb[:len(m.rgb)],m.rgb) and np.array_equal(test.faces[:len(keep)],m.faces[keep]) and np.array_equal(test.material[:len(keep)],m.material[keep])):guard.append('untouched_arrays_changed')
                if not guard:
                    try:ns=scan(test,s)
                    except ValueError:guard.append('candidate_scan_invalid')
                    else:
                        if not ns.known.all() or not np.array_equal(ns.grid,raw):guard.append('candidate_rescan_mismatch')
                        for a in range(3):
                            affected=(raw!=p.grid).any(a)
                            for xy in set(sc.rays[a])|set(ns.rays[a]):
                                if affected[xy]:continue
                                def sig(raymap):return [(e['depth'],e['sign']) for e in raymap.get(xy,{'events':[]})['events']]
                                if sig(sc.rays[a])!=sig(ns.rays[a]):guard.append('outside_affected_ray_changed');break
                        if not guard:candidate=test;postscan=ns.sha256
    r=sealed(dict(schema='ns16-preview-v1',source=mesh_hash(m),scan=sc.sha256,brush=b['sha256'],request=q['sha256'],
        response=response['sha256'],registry=expected_registry,authorized=False,status='unapproved_lattice_preview' if candidate is not None else 'overlay_only',
        evidence=ev,guards=sorted(set(guard)),before=before,proposed_signature=postsig,
        candidate=None if candidate is None else mesh_hash(candidate),candidate_scan=postscan,
        staged=ev['confirmed'] if candidate is not None else [],retained_source_faces=keep if candidate is not None else [],
        removed_source_faces=drop if candidate is not None else [],face_parent=parents if candidate is not None else [],
        changed_boundary_squares=[list(k) for k in changed] if candidate is not None else []))
    return r,candidate

def verify(m,s,p,b,q,response,trust,pin,receipt,candidate):
    r,c=preview(m,s,p,b,q,response,trust,pin)
    if canonical(r)!=canonical(receipt) or (c is None)!=(candidate is None) or c is not None and mesh_hash(c)!=mesh_hash(candidate):raise ValueError('preview differs from replay')
    return r
