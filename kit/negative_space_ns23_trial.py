"""Matched raw vs registered NS.22 synthetic trials. Private key/oracle is
scoring and simulated acquisition only. All decisions frozen before scoring.
"""
import argparse, math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import affine_transform, binary_dilation
from negative_space_ns12 import need,digest,EPS
from negative_space_ns21 import packet,discover,UNKNOWN
from negative_space_ns21_trial import plates,load_bytes,read,write
from negative_space_ns22 import make_scout,plan,request,decide,verify
from negative_space_ns22_trial import shape,Oracle,hit,lock,pinned_inventory
from negative_space_ns20 import TOL
from negative_space_ns19_trial import unit,signed_volume
from negative_space_ns23 import anchors,shift_image,register,verify_registration,MODEL
from negative_space_ns11 import sha

# Fixed before measurement. Every arm receives identical raw sensor inputs;
# calibration marks never inspect source topology, cue or target.
CASES=(
 ('rect_through','clean'),('oval_through','clean'),('pocket','clean'),('paint','clean'),
 ('rect_through','opposed_shift'),('oval_through','opposed_shift'),('pocket','opposed_shift'),('paint','opposed_shift'),
 ('shared_false_mask','opposed_shift'),('existing_gap','opposed_shift'),
 ('rect_through','shared_shift'),('pocket','shared_shift'),
 ('rect_through','mark_missing'),('rect_through','mark_ambiguous'),('rect_through','mark_outlier'),
 ('rect_through','beyond_budget'),('rect_through','scale_error'),('rect_through','half_pixel'),
 ('rect_through','unknown_rim'),('rect_through','unknown_away'),('rect_through','one_mask_error'),
 ('rect_through','two_mask_specks'),('pocket','dark_noise'),('paint','dark_noise'),
 ('rect_through','range_small'),('pocket','range_small'),('paint','range_small'),
 ('rect_through','range_big'),('pocket','range_big'),('pocket','range_bias'),
 ('rect_through','range_pose'),('pocket','range_pose'),('shared_false_mask','coordinated_false'),
 ('rect_through','wrong_marks'),('solid','clean'),('hidden_cavity','clean'),
)
STAGES=('public','private','decisions')
ARMS=('raw','registered')

def marks(p,shifts,condition,rng):
    out={}
    for view,delta in zip(('upper','lower_native'),shifts):
        rows=[]
        for i,xy in enumerate(anchors(p['shape'])):
            xy=np.asarray(xy,float)
            if condition=='scale_error':obs=(xy-63.5)*1.045+63.5+delta
            elif condition=='half_pixel':obs=xy+np.array([.5,-.5])
            else:obs=xy+delta+rng.uniform(-.055,.055,2)
            u=.12
            if condition=='mark_ambiguous':obs=xy+delta;u=1.
            if condition=='mark_outlier' and i==3:obs+=np.array([1.,0.])
            if condition=='wrong_marks':obs=xy+np.array([-1.,1.])
            r=dict(index=i,reference_xy=xy.astype(int).tolist(),observed_xy=obs.tolist(),uncertainty_px=u)
            if condition=='mark_missing' and i==2 and view=='lower_native':r.update(observed_xy=None,uncertainty_px=None)
            rows.append(r)
        out[view]=rows
    return dict(schema='ns23-calibration-v1',packet_sha256=digest(p),model=MODEL,views=out)

def fixture(root,seed,j,fam,condition):
    common='rect_through' if fam in ('rect_through','pocket','paint','shared_false_mask','solid','hidden_cavity','existing_gap') else fam
    # Same source and target per family across corruptions and arms.
    raw,p,a,b,g,t=plates(fam,seed+{'rect_through':0,'oval_through':17}[common],j)
    s=load_bytes(raw);rng=np.random.default_rng(seed+int(digest([fam,condition])[:8],16))
    a,b,g=a.copy(),b.copy(),g.copy()
    mask=(a==0)&(g==220)
    # For through-hole controls, use interior background only, not outer edge.
    inside=np.zeros_like(mask);inside[40:88,40:88]=True;hole=mask&inside
    if condition=='unknown_rim':
        edge=binary_dilation(hole)&~hole;a[edge]=UNKNOWN
    if condition=='unknown_away':a[4:7,4:7]=UNKNOWN
    if condition=='one_mask_error':
        y,x=np.argwhere(hole)[len(np.argwhere(hole))//2];b[y,b.shape[1]-1-x]=1
    if condition=='two_mask_specks':
        # Known false foreground islands at the center of the opening.
        for y,x in ((63,63),(65,65)):a[y,x]=b[y,b.shape[1]-1-x]=1
    if condition=='dark_noise':
        g[63:65,63:65]=185
    shifts=((0,0),(0,0))
    if condition in ('opposed_shift','mark_missing','mark_ambiguous','mark_outlier','wrong_marks'):
        shifts=((3,-2),(-2,3)) if j==0 else ((-3,2),(2,-3))
    if condition=='shared_shift':shifts=((2,2),(-2,2)) if j==0 else ((-2,-2),(2,-2))
    if condition=='beyond_budget':shifts=((6,0),(0,0))
    a=shift_image(a,*shifts[0],UNKNOWN);b=shift_image(b,*shifts[1],UNKNOWN);g=shift_image(g,*shifts[0],0)
    if condition in ('scale_error','half_pixel'):
        # Out-of-model sampling; no claim to recover resampling or scale.
        fac=1.045 if condition=='scale_error' else 1.
        offset=np.array([63.5,63.5])*(1-1/fac) if condition=='scale_error' else np.array([.5,-.5])
        a=affine_transform(a,np.eye(2)/fac,offset=offset,order=0,cval=UNKNOWN)
        b=affine_transform(b,np.eye(2)/fac,offset=offset,order=0,cval=UNKNOWN)
        g=affine_transform(g,np.eye(2)/fac,offset=offset,order=0,cval=0)
    p=packet(s,p['origin'],p['basis'],p['scale'],p['viewport'],a,b,g,p['lineage'],p['protected_faces'])
    cal=marks(p,shifts,condition,rng)
    key=digest([seed,j,fam,condition,'ns23'])[:16];d=root/'public'/key;d.mkdir()
    (d/'source.glb').write_bytes(raw);write(d/'packet.json',p);write(d/'calibration.json',cal)
    with (d/'plates.npz').open('xb') as f:np.savez_compressed(f,upper=a,lower_native=b,gray=g)
    target='through' if fam in ('rect_through','oval_through') else 'pocket' if fam=='pocket' else 'unchanged'
    return dict(id=key,family=fam,condition=condition,target=target,expected_pairs=t['expected_pairs'],floor_z=(-.16,.075)[j%2],shifts=[list(x) for x in shifts])

def inputs(root,tag):
    d=root/'public'/tag;s=load_bytes((d/'source.glb').read_bytes());p=read(d/'packet.json');cal=read(d/'calibration.json')
    with np.load(d/'plates.npz',allow_pickle=False) as z:a,b,g=[z[k] for k in ('upper','lower_native','gray')]
    return s,p,a,b,g,cal

def response(oracle,p,q,condition,scout):
    rows=[]
    for r in q['rows']:
        # Physical pose displacement is deliberately unmodeled by production code.
        rr=r
        if condition=='range_pose':
            rr=r|dict(point=(np.asarray(r['point'])+np.asarray(p['basis'])[:,0]*p['scale']*.025).tolist())
        v=hit(oracle,p,rr);u=EPS/8 if v['state']=='hit' else None
        if condition=='coordinated_false':
            v=dict(state='clear',value=None) if scout else r['predictions']['through'].copy()
            u=EPS/8 if v['state']=='hit' else None
        if v['state']=='hit':
            if condition=='range_small':
                v['value']+=TOL*.12*math.sin(r['index']*1.31);u=TOL*.22
            elif condition=='range_big':
                v['value']+=TOL*.8;u=TOL*2
            elif condition=='range_bias' and scout and r['side']=='upper':
                v['value']+=.02
        rows.append(dict(index=r['index'],family=r['family'],**v,uncertainty=u))
    return dict(schema='ns22-scout-response-v1' if scout else 'ns20-response-v1',request_sha256=q['sha256'] if scout else digest(q),rows=rows)

def inspect(s,p,a,b,g,cal,arm):
    if arm=='registered':
        reg,corr=register(s,p,a,b,g,cal,digest(cal))
        if corr is None:return reg,None,None
        p,a,b,g=corr
    else:reg=None
    return reg,(p,a,b,g),discover(s,p,a,b,g)

def evaluate(s,p,a,b,g,cal,arm,acquire):
    # Only the acquisition callback has access to the private scene and fault
    # condition. Production discovery, planning and preview receive observations.
    reg,inp,d=inspect(s,p,a,b,g,cal,arm)
    if inp is None:return dict(registration=reg,discovery=None,journals=[],authorized=False),[]
    pp,aa,bb,gg=inp;journals=[];candidates=[]
    for c in d['components']:
        if c['interface'] is None:continue
        j=dict(component=c['index'],authorized=False)
        raw=None
        try:
            sc=make_scout(s,pp,aa,bb,gg,d,d['sha256'],c['index']);j['scout']=sc
            sr=acquire(pp,sc,True);j['scout_response']=sr
            pl=plan(s,pp,aa,bb,gg,d,d['sha256'],sc,sc['sha256'],sr,digest(sr));j['plan']=pl
            q=request(s,pl,pl['sha256']) if pl['proposal'] else None;j['request']=q
            rs=acquire(pp,q,False) if q else None;j['response']=rs
            r,raw=decide(s,pl,pl['sha256'],q,rs,digest(q) if q else None,digest(rs) if rs else None)
            j['decision']=r;j['status']=r['status']
        except ValueError as e:j.update(status='guard',reason=str(e))
        j['candidate_sha256']=sha(raw) if raw else None;journals.append(j);candidates.append(raw)
    return dict(registration=reg,discovery=d,journals=journals,authorized=False),candidates

def run(root,seed,replica):
    root.mkdir(parents=True,exist_ok=False)
    for k in STAGES:(root/k).mkdir()
    key=[fixture(root,seed,replica,f,c) for f,c in CASES]
    write(root/'public'/'manifest.json',sorted(t['id'] for t in key));write(root/'private'/'key.json',key)
    pins={}
    for k in ('public','private'):lock(root,pins,k)
    oracle_key={t['id']:t for t in key}
    for tag in read(root/'public'/'manifest.json'):
        s,p,a,b,g,cal=inputs(root,tag);t=oracle_key[tag];tri,_=shape(s,p,t);o=Oracle(tri)
        for arm in ARMS:
            r,raws=evaluate(s,p,a,b,g,cal,arm,lambda pp,q,sc:response(o,pp,q,t['condition'],sc))
            write(root/'decisions'/f'{tag}-{arm}.json',r)
            for j,raw in enumerate(raws):
                if raw:(root/'decisions'/f'{tag}-{arm}-{j}.glb').write_bytes(raw)
        print(tag,t['family'],t['condition'],flush=True)
    lock(root,pins,'decisions');write(root/'pins.json',pins);write(root/'score.json',score(root,pins,False))

def score(root,pins,replay=True):
    for k in STAGES:pinned_inventory(root,k,pins)
    rows=[]
    for t in read(root/'private'/'key.json'):
        tag=t['id'];s,p,a,b,g,cal=inputs(root,tag);tri,vols=shape(s,p,t);o=Oracle(tri)
        for arm in ARMS:
            r=read(root/'decisions'/f'{tag}-{arm}.json')
            if replay:
                # Replay from the frozen observations, not the private target.
                obs=[v for j in r['journals'] for v in (j.get('scout_response'),j.get('response')) if v is not None]
                it=iter(obs);rr,raws=evaluate(s,p,a,b,g,cal,arm,lambda pp,q,sc:next(it))
                need(next(it,None) is None and rr==r,'decision replay mismatch')
            need(not r['authorized'],'authorization')
            reg=r['registration'];d=r['discovery'];cs=[c for c in d['components'] if c['interface']] if d else []
            exact=sum(any(all(c['interface'][k]==z[k] for k in ('upper_faces','lower_faces')) for c in cs) for z in t['expected_pairs'])
            previews=[];statuses=[];reasons=[]
            for i,j in enumerate(r['journals']):
                f=root/'decisions'/f'{tag}-{arm}-{i}.glb';raw=f.read_bytes() if f.exists() else None
                if replay:need(raw==raws[i],'candidate replay mismatch')
                need((sha(raw) if raw else None)==j['candidate_sha256'] and not j['authorized'],'candidate pin')
                statuses.append(j['status']);reasons.append(j.get('reason') or j.get('decision',{}).get('reason'))
                if raw is None:continue
                cand=load_bytes(raw);cc=next(c['interface'] for c in cs if c['index']==j['component'])
                match=next((i for i,z in enumerate(t['expected_pairs']) if all(cc[k]==z[k] for k in ('upper_faces','lower_faces'))),None)
                qq=(cand.positions-p['origin'])@np.asarray(p['basis'])/p['scale'];co=Oracle(qq[cand.faces])
                poly=np.array(cc['rim_xy']);lo=poly.min(0);hi=poly.max(0);mid=np.mean(j['scout']['source_z_bounds'])
                bad=0;err=[]
                for x in np.linspace(.038,.962,7):
                    for y in np.linspace(.049,.951,7):
                        pt=np.r_[lo+(hi-lo)*[x,y],mid]
                        for dd in unit(np.array([[.17,-.38,1.],[-.31,-.21,1.]])):
                            for sign in (1,-1):
                                v=o.hit(pt,dd*sign);w=co.hit(pt,dd*sign)
                                if v['state']!=w['state']:bad+=1
                                elif v['state']=='hit':err.append(abs(v['value']-w['value']))
                removed=signed_volume(s.positions,s.faces)-signed_volume(cand.positions,cand.faces)
                expected=vols[match] if match is not None and t['target'] in ('through','pocket') else 0.
                # Range-noisy planar depth is approximate; retain a declared
                # volume tolerance equivalent to 1e-5 relative or 1e-6 absolute.
                correct=bool(j['decision']['selected']==t['target'] and match is not None and bad==0 and max(err,default=0)<TOL and abs(removed-expected)<max(1e-6,abs(expected)*1e-5))
                previews.append(dict(correct=correct,selected=j['decision']['selected'],holdout_rays=196,state_disagreements=bad,
                                     max_range_error=max(err,default=0.),removed_volume=removed,expected_volume=expected))
            rows.append(dict(id=tag,family=t['family'],condition=t['condition'],target=t['target'],arm=arm,
                registration_status=reg['status'] if reg else None,registration_reason=reg['reason'] if reg else None,
                recovered_shifts=[reg['cameras'][v]['shift_xy'] for v in ('upper','lower_native')] if reg and reg['status']=='registered' else None,
                true_integer_shifts=t['shifts'] if t['condition'] not in ('scale_error','half_pixel') else None,
                exact_pairs=exact,discovered=len(cs),statuses=statuses,reasons=reasons,previews=previews,authorized=False))
    def total(arm):
        rr=[r for r in rows if r['arm']==arm]
        return dict(cases=len(rr),exact_pairs=sum(r['exact_pairs'] for r in rr),discovered=sum(r['discovered'] for r in rr),
            registration_withheld=sum(r['registration_status']=='withheld' for r in rr),
            correct_previews=sum(x['correct'] for r in rr for x in r['previews']),
            wrong_previews=sum(not x['correct'] for r in rr for x in r['previews']),
            no_edit=sum(r['statuses'].count('no_edit_supported') for r in rr),
            holdout_rays=sum(x['holdout_rays'] for r in rr for x in r['previews'] if x['correct']))
    return dict(schema='ns23-score-v1',case_count=len(rows)//2,rows=rows,totals={a:total(a) for a in ARMS},authorized_count=0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=2304026)
    ap.add_argument('--replica',type=int,choices=[0,1],default=0);ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path)
    a=ap.parse_args()
    if a.rescore:
        need(a.expected_pins is not None,'external pins required');pins=read(a.expected_pins)
        need(pins==read(a.out/'pins.json'),'pin inventory');r=score(a.out,pins)
        need(r==read(a.out/'score.json'),'score replay');print('exact replay',r['totals'])
    else:run(a.out,a.seed,a.replica)
if __name__=='__main__':main()
