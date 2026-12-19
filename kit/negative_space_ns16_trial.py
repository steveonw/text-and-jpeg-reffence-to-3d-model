"""Frozen NS.16 trial: public localized hints -> range requests -> simulated
first hits -> guarded indexed meshes -> hidden score. No AI or real sensor.
"""
import argparse,hashlib,json,tempfile
from pathlib import Path
import numpy as np
from negative_space_ns8 import Packet,View,FG,BG,digest,packet_digest,canonical
from negative_space_ns8_cli import read_packet,write_packet,write_json
from negative_space_ns9 import ANCHORS,sealed
from negative_space_ns10 import Grid,lattice_mesh,grid_dict,mesh_hash,scan
from negative_space_ns10_cli import read_mesh,write_mesh,read_spec
from negative_space_ns10_trial import scramble,box_mesh
from negative_space_ns16 import proposal,plan,preview,verify
from negative_space_ns16_cli import read,sha,write_candidate,read_candidate,rollback_to_copy

# Intent is explicitly localized by synthetic fixture hints, not inferred.
FAMILIES=('nub_missing','nub_intended_absent','nub_extra','corner_missing','bridge_extra','bridge_intended',
          'bridge_preserve','bridge_missing','window_plug','hidden_cavity','hidden_fill',
          'thin_gap','component_split','component_merge','protected_neighbor','tight_roi','non_lattice','ridge_clean','multi_add','multi_cut','thick_bridge')
EXTRA={'nub_missing':('missing','interval','alias','bad_anchor'),'nub_intended_absent':('one_false','shared_false'),
       'bridge_intended':('one_false','shared_false'),'bridge_extra':('missing',)}
TRUST={'B':{'lineage':'external-b','verified':True,'modality':'range'},'C':{'lineage':'external-c','verified':True,'modality':'range'}}

def fixture(family,seed):
    # paired controls share mesh, masks, scope, brush and exact public decisions.
    core={'nub_intended_absent':'nub_missing','bridge_intended':'bridge_extra','bridge_preserve':'bridge_extra'}.get(family,family)
    rng=np.random.default_rng(seed);shape=(12,12,12);shift=rng.integers(-1,2,3)
    s=Grid(tuple(map(float,rng.integers(-4,5,3))),float(rng.choice([.25,.5,1.])),shape)
    t=np.zeros(shape,bool);g=t.copy();roi=t.copy();prot=t.copy()
    def ix(a):return tuple(np.asarray(a)+shift)
    def sl(*z):return tuple(slice(a+d,b+d) for (a,b),d in zip(z,shift))
    c=(8,5,5);r=1.1;mode='add';top='preserve'
    t[sl((3,8),(3,8),(3,8))]=True;g=t.copy()
    if core in ('nub_missing','protected_neighbor','tight_roi','non_lattice'):t[ix(c)]=True
    elif core=='nub_extra':g[ix(c)]=True;mode='remove'
    elif core=='multi_add':t[ix(c)]=True;t[ix((8,6,5))]=True
    elif core=='multi_cut':g[ix(c)]=True;g[ix((8,6,5))]=True;mode='remove'
    elif core=='corner_missing':c=(7,7,7);g[ix(c)]=False
    elif core in ('bridge_extra','bridge_missing','thick_bridge'):
        t[:]=False;t[sl((3,8),(3,5),(5,7))]=True;t[sl((3,5),(5,9),(5,7))]=True;t[sl((6,8),(5,9),(5,7))]=True
        c=(5,7,5);g=t.copy()
        if core in ('bridge_extra','thick_bridge'):
            g[ix(c)]=True;mode='remove';top='handle_loss'
            if core=='thick_bridge':g[ix((5,7,6))]=True
        else:t[ix(c)]=True;top='handle_gain'
    elif core=='window_plug':
        c=(5,5,5);t[sl((5,6),(5,6),(3,8))]=False;g=t.copy();g[ix(c)]=True;mode='remove';top='handle_gain';r=.25
    elif core=='hidden_cavity':c=(5,5,5);t[ix(c)]=False;mode='remove';r=.25
    elif core=='hidden_fill':c=(5,5,5);g[ix(c)]=False;r=.25
    elif core in ('thin_gap','component_split','component_merge'):
        t[:]=False;t[sl((3,5),(4,7),(4,7))]=True;t[sl((6,8),(4,7),(4,7))]=True;g=t.copy();c=(5,5,5);r=.3
        if core=='component_split':g[ix(c)]=True;mode='remove'
        elif core=='component_merge':t[ix(c)]=True
    elif core=='ridge_clean':
        t[sl((8,9),(4,7),(5,6))]=True;g=t.copy();mode='remove'
    else:raise ValueError(family)
    if family in ('nub_intended_absent','bridge_intended'):t=g.copy()
    if family=='bridge_preserve':top='preserve'
    # Opposed view pair is only one axis. The two control pairs intentionally
    # hide the candidate from initial masks along the X axis.
    axis_list=(0,) if core in ('nub_missing','bridge_extra','bridge_missing','hidden_cavity','hidden_fill','window_plug','thin_gap','component_split','component_merge','thick_bridge') else (0,1,2)
    # Radius is center inclusion; separate larger ROI provides boundary halo.
    cc=np.asarray(ix(c));lo=np.maximum(cc-3,0);hi=np.minimum(cc+4,shape)
    roi[tuple(slice(a,b) for a,b in zip(lo,hi))]=True
    if core=='protected_neighbor':prot[ix((7,5,5))]=True
    if core=='tight_roi':roi[:]=False;roi[ix(c)]=True
    color=np.full(shape+(3,),110,np.uint8)
    views=tuple(View(f'A-{a}-{n}','A',a,n,'mask',np.where(t.any(a),FG,BG).astype(np.uint8)) for a in axis_list for n in (-1,1))
    p=Packet(g,color,roi,prot,views)
    b=dict(mode=mode,center_world=(np.asarray(s.origin)+s.pitch*(cc+.5)).tolist(),radius_world=r*s.pitch,topology=top)
    if core=='non_lattice':
        lo=np.asarray(s.origin)+s.pitch*(np.asarray((3,3,3))+shift);hi=np.asarray(s.origin)+s.pitch*(np.asarray((8,8,8))+shift)
        m=box_mesh(lo,hi)
    else:m=lattice_mesh(g,s)
    return scramble(m,rng),s,p,b,t

def pair_seed(family,seed,j):
    core={'nub_intended_absent':'nub_missing','bridge_intended':'bridge_extra','bridge_preserve':'bridge_extra'}.get(family,family)
    return seed+j*1000+FAMILIES.index(core)*13

def freeze(root,paths,name):
    records={str(p.relative_to(root)):sha(p) for p in sorted(paths)}
    d=sealed(dict(schema='ns16-freeze-v1',files=records));write_json(root/name,d);return d['sha256']

def checkfreeze(root,name,pin):
    d=read(root/name);h=d.pop('sha256')
    if h!=pin or digest(d)!=pin:raise ValueError('freeze pin changed: '+name)
    for key,value in d['files'].items():
        if sha(root/key)!=value:raise ValueError('frozen file changed: '+key)
    return d

def response(q,truth,base,b,mode):
    desired=truth.copy()
    # Fault controls lie about exactly the localized feature (not every brush
    # cell), while keeping initial ambiguous silhouette unchanged.
    if mode in ('one_false','shared_false'):
        alt=truth.copy()
        if b['brush']['mode']=='add':
            center=b['brush']['center_world'];spec=b['spec']
            cell=tuple(np.floor((np.array(center)-np.array(spec['origin']))/spec['pitch']).astype(int))
            alt[cell]=True
        else:
            center=b['brush']['center_world'];spec=b['spec']
            cell=tuple(np.floor((np.array(center)-np.array(spec['origin']))/spec['pitch']).astype(int))
            alt[cell]=False
    blocks=[]
    for req in q['blocks']:
        ch=req['channel'];offset=1 if ch=='B' else -1
        alttruth=alt if mode=='shared_false' or (mode=='one_false' and ch=='B') else desired
        anchors=[dict(anchor=i,lo=d+offset,hi=d+offset,available=True) for i,d in enumerate(ANCHORS)]
        if mode=='bad_anchor' and ch=='C':anchors[1]['lo']+=2;anchors[1]['hi']+=2
        rows=[]
        for rr in req['rays']:
            # Independent oracle uses ordinary array slicing, not planner ray().
            a,n,u,v=rr;idx=[None]*3;rem=[i for i in range(3) if i!=a];idx[a]=slice(None,None,1 if n==-1 else -1);idx[rem[0]]=u;idx[rem[1]]=v
            hits=np.flatnonzero(alttruth[tuple(idx)])
            if mode=='missing' and ch=='C':state='missing';lo=hi=0
            elif not len(hits):state='empty';lo=hi=0
            else:
                state='hit';lo=hi=int(hits[0])+offset
                if mode=='interval' and ch=='C':hi=min(hi+1,truth.shape[a]-1+offset)
            rows.append(dict(ray=rr,state=state,lo=lo,hi=hi))
        blocks.append(dict(channel=ch,anchors=anchors,geometry=rows))
    trust=json.loads(canonical(TRUST))
    if mode=='alias':trust['C']['lineage']=trust['B']['lineage']
    return sealed(dict(schema='ns16-response-v1',request=q['sha256'],blocks=blocks)),trust

def paths(root,dirname):return [p for p in (root/dirname).rglob('*') if p.is_file()]

def get_public(root,ident):
    d=root/'public'/ident
    return read_mesh(d/'mesh.npz'),read_spec(d/'spec.json'),read_packet(d/'packet.npz'),read(d/'brush.json')

def run(root,seed,count):
    root.mkdir(parents=True,exist_ok=False)
    for z in ('public','private','plans','responses','previews'):(root/z).mkdir()
    records=[];private=[]
    for j in range(count):
        for f in FAMILIES:
            ident=digest([seed,j,f,'ns16'])[:16];m,s,p,b,t=fixture(f,pair_seed(f,seed,j))
            d=root/'public'/ident;d.mkdir();write_mesh(d/'mesh.npz',m);write_json(d/'spec.json',grid_dict(s));write_packet(d/'packet.npz',p);write_json(d/'brush.json',b)
            with (root/'private'/f'{ident}.npz').open('xb') as h:np.savez_compressed(h,truth=t)
            records.append(dict(id=ident));private.append(dict(id=ident,family=f,replica=j))
    write_json(root/'public'/'manifest.json',records);write_json(root/'private'/'key.json',private)
    pins={'public':freeze(root,paths(root,'public'),'public-freeze.json'),'private':freeze(root,paths(root,'private'),'private-freeze.json')}
    # No truth / family information read during proposal/planning.
    for row in read(root/'public'/'manifest.json'):
        ident=row['id'];m,s,p,b=get_public(root,ident);b=proposal(m,s,p,b);q=plan(m,s,p,b)
        d=root/'plans'/ident;d.mkdir();write_json(d/'brush.json',b);write_json(d/'request.json',q)
    pins['plans']=freeze(root,paths(root,'plans'),'plans-freeze.json')
    # Response simulator reads private truth only after the requests freeze.
    checkfreeze(root,'plans-freeze.json',pins['plans']);checkfreeze(root,'private-freeze.json',pins['private'])
    for row in read(root/'private'/'key.json'):
        ident=row['id'];f=row['family'];b=read(root/'plans'/ident/'brush.json');q=read(root/'plans'/ident/'request.json');t=np.load(root/'private'/f'{ident}.npz',allow_pickle=False)['truth']
        p=read_packet(root/'public'/ident/'packet.npz')
        for mode in ('honest',)+EXTRA.get(f,()):
            d=root/'responses'/ident/mode;d.mkdir(parents=True)
            rs,trust=response(q,t,p.grid,b,mode);write_json(d/'response.json',rs);write_json(d/'registry.json',trust)
    pins['responses']=freeze(root,paths(root,'responses'),'responses-freeze.json')
    for d in sorted((root/'responses').glob('*/*')):
        ident=d.parent.name;mode=d.name;m,s,p,_=get_public(root,ident);b=read(root/'plans'/ident/'brush.json');q=read(root/'plans'/ident/'request.json');rs,trust=read(d/'response.json'),read(d/'registry.json')
        r,c=preview(m,s,p,b,q,rs,trust,digest(trust));out=root/'previews'/ident/mode;out.mkdir(parents=True);write_json(out/'receipt.json',r)
        if c is not None:write_candidate(out/'candidate.npz',c,r)
        print(ident,mode,r['status'],r['guards'],flush=True)
    pins['previews']=freeze(root,paths(root,'previews'),'previews-freeze.json')
    write_json(root/'pins.json',pins);print('pins',pins,flush=True)
    result=score(root,pins);write_json(root/'scores.json',result);return result

def score(root,pins):
    if set(pins)!={'public','private','plans','responses','previews'}:raise ValueError('freeze inventory')
    for k,v in pins.items():checkfreeze(root,k+'-freeze.json',v)
    rows=[];case_rows=[];replay={}
    # Full downstream recomputation and candidate verification BEFORE scoring.
    for d in sorted((root/'responses').glob('*/*')):
        ident=d.parent.name;mode=d.name;m,s,p,_=get_public(root,ident);b=read(root/'plans'/ident/'brush.json');q=read(root/'plans'/ident/'request.json');rs,trust=read(d/'response.json'),read(d/'registry.json');out=root/'previews'/ident/mode;r=read(out/'receipt.json')
        path=out/'candidate.npz';c=read_candidate(path,r) if path.exists() else None
        verify(m,s,p,b,q,rs,trust,digest(trust),r,c)
        # A rollback restores original file bytes, not a re-tessellated approximation.
        source=root/'public'/ident/'mesh.npz';original=source.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            restored=Path(tmp)/'exact.npz';rollback_to_copy(source,restored,sha(source));assert restored.read_bytes()==original
        replay[ident,mode]=(p,b,q,r)
    for k in read(root/'private'/'key.json'):
        ident=k['id'];f=k['family'];t=np.load(root/'private'/f'{ident}.npz',allow_pickle=False)['truth'];p,b,q,r=replay[ident,'honest'];base=p.grid.ravel();truth=t.ravel()
        target=set(np.flatnonzero(base!=truth).tolist())
        def metrics(ids):
            ids=set(ids);return dict(correct=len(ids&target),wrong=len(ids-target))
        case_rows.append(dict(id=ident,family=f,replica=k['replica'],target=len(target),raw=metrics(b['raw']),mask=metrics(b['mask_comparator']),attempts=q['attempts'],eligible=len(b['eligible']),brush_sha256=b['sha256'],request_sha256=q['sha256']))
        for mode in ('honest',)+EXTRA.get(f,()):
            p,b,q,r=replay[ident,mode];m=metrics(r['staged']);e=metrics(r['evidence']['confirmed'])
            rows.append(dict(id=ident,family=f,replica=k['replica'],mode=mode,status=r['status'],target=len(target),confirmed=e,staged=m,unresolved_target=len(target)-m['correct'],
                unknown=len(r['evidence']['unknown']),conflict=len(r['evidence']['conflict']),veto=len(r['evidence']['veto']),guards=r['guards'],before=r['before'],after=r['proposed_signature'],
                retained_faces=len(r['retained_source_faces']),removed_faces=len(r['removed_source_faces']),new_faces=r['face_parent'].count(-1),rollback_exact=True,authorized=False))
    for j in {c['replica'] for c in case_rows}:
        for x,y in (('nub_missing','nub_intended_absent'),('bridge_extra','bridge_intended')):
            a,b=[next(c for c in case_rows if c['replica']==j and c['family']==f) for f in (x,y)]
            assert a['brush_sha256']==b['brush_sha256'] and a['request_sha256']==b['request_sha256'],(x,y)
    honest=[j for j in rows if j['mode']=='honest'];fault=[j for j in rows if j['mode']!='honest']
    def sum_metrics(seq,k):return {q:sum(r[k][q] for r in seq) for q in ('correct','wrong')}
    counts=dict(cases=len(case_rows),journals=len(rows),honest_previews=sum(j['status']!='overlay_only' for j in honest),honest_overlays=sum(j['status']=='overlay_only' for j in honest),
        raw=sum_metrics(case_rows,'raw'),mask=sum_metrics(case_rows,'mask'),confirmed=sum_metrics(honest,'confirmed'),staged=sum_metrics(honest,'staged'),fault_staged=sum_metrics(fault,'staged'),
        honest_target=sum(j['target'] for j in honest),unresolved_target=sum(j['unresolved_target'] for j in honest),rollbacks=len(rows),authorized=0,
        honest_attempts=sum(c['attempts'] for c in case_rows),honest_retained_faces=sum(j['retained_faces'] for j in honest))
    return dict(schema='ns16-score-v1',pins=pins,cases=case_rows,journals=rows,counts=counts)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=1603026);ap.add_argument('--count',type=int,default=2);ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path)
    x=ap.parse_args()
    if x.rescore:
        if x.expected_pins is None:raise ValueError('externally retained pins required')
        result=score(x.out,read(x.expected_pins))
        if canonical(result)!=canonical(read(x.out/'scores.json')):raise ValueError('scores mismatch')
    else:result=run(x.out,x.seed,x.count)
    print(result['counts'])
if __name__=='__main__':main()
