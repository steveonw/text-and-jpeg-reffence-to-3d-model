"""09A.8 public-only sparse calibrated first-hit acquisition, no truth imports.

All scores are candidate-derived priorities, not measurements. The old gate is
unchanged; unrequested rays are never converted to a foreground/background mask.
"""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy import ndimage as ndi
from fixture_views import N, AXES, project, calibration, read_packet
from fixture_edits import constraints, make_proposal, verify_proposal, commit, rollback, hash_grid, LIMIT, json_hash
from fixture_hypotheses import require
from agent_trial import input_identity, deterministic_view
from observation_policy import alternatives

QUOTAS=(1,4,8,16)
POLICIES=('spread','random','targeted','adaptive')
KIND='exact_calibrated_synthetic_first_hit'

def read(p):return json.loads(Path(p).read_bytes())

def legal(p):
    options=read(p/'availability.json')['options']
    return sorted(v for v in AXES if 'range:'+v in options)

def request(p,view,pixels,quota):
    r=dict(version=1,camera=view,quota=quota,pixels=pixels,input_sha256=input_identity(p))
    validate_request(p,r)
    return r

def validate_request(p,r):
    require(type(r) is dict and set(r)=={'version','camera','quota','pixels','input_sha256'} and
        type(r['version']) is int and r['version']==1 and r['input_sha256']==input_identity(p),'Bad request identity')
    q=r['quota'];v=r['camera'];xy=r['pixels']
    require(type(q) is int and q in (0,*QUOTAS,N*N) and type(xy) is list and len(xy) in (0,q),'Bad sample quota')
    if v=='none':
        require(not xy and (q==0 or not legal(p)),'Unexpected abstention');return
    require(q>0 and v in legal(p) and len(xy)==q,'Unavailable camera or unfulfilled quota')
    require(all(type(k) is list and len(k)==2 and all(type(i) is int and 0<=i<N for i in k) for k in xy),'Invalid pixel')
    require(len(set(map(tuple,xy)))==q,'Duplicate pixel')

def samples(p,r,reply):
    validate_request(p,r)
    require(type(reply) is dict and set(reply)=={'request_sha256','kind','calibration','codes'} and
        reply['request_sha256']==json_hash(r) and reply['kind']==KIND,'Wrong source response')
    v=r['camera'];codes=reply['codes']
    require(reply['calibration']==(None if v=='none' else calibration(v)) and
        type(codes) is list and len(codes)==len(r['pixels']) and all(type(c) is int and 0<=c<=N for c in codes),'Invalid sample data')
    old=read(p/'range.json');require(old.get('kind')==KIND and old.get('version')==1,'Invalid initial sample data')
    all_samples={}
    for s in old['samples']:
        k=(s['camera'],*s['pixel_xy']);require(k not in all_samples,'Repeated initial sample');all_samples[k]=s
    for xy,c in zip(r['pixels'],codes):
        k=(v,*xy);s=dict(camera=v,pixel_xy=xy,code=c)
        require(k not in all_samples or all_samples[k]==s,'Conflicting remeasurement')
        all_samples[k]=s
    return dict(version=1,kind=KIND,samples=list(all_samples.values()))

def empty_reply(r):
    return dict(request_sha256=json_hash(r),kind=KIND,calibration=None,codes=[])

def context(p,r,reply):
    axis,b,obs=read_packet(p/'packet',allow_unknown=True)
    ev=constraints(axis,b,obs,samples(p,r,reply),json_hash([input_identity(p),r,reply]))
    return b,ev

def rays(a,v):
    axes=AXES[v];axes=(axes[1],axes[0],axes[2])
    return np.flip(a.transpose([abs(i)-1 for i in axes]),axis=tuple(j for j,i in enumerate(axes) if i<0))

def actionable(b,depth,v):
    """Number of base discrepancies that a hypothetical code could directly certify."""
    a=rays(b,v);d=depth.astype('i2');z=np.arange(N)[None,None,:]
    return (a&(z>=d[:,:,None])).sum(2)+((d>0)&~np.take_along_axis(a,np.maximum(d-1,0)[:,:,None],axis=2)[:,:,0])

def priorities(b,ev,worlds,v):
    depth=project(b,v).astype('i2');fg=depth>0
    # Candidate recess and internal aperture cues; no inference of source depth.
    enclosed=ndi.binary_fill_holes(fg)&~fg
    local=np.maximum(ndi.maximum_filter(depth,size=11)-depth,0)* (fg|enclosed)
    recess=np.maximum(ndi.grey_closing(depth,size=(9,9))-depth,0)*(fg|enclosed)
    score=2*local+4*recess+5*ndi.distance_transform_edt(enclosed)
    # Initial missing silhouette: any feasible cell along the unlocated ray.
    dim='xyz'.index(ev.axis)
    missing=ev.foreground&~b.any(dim)
    feasible=np.broadcast_to(np.expand_dims(missing,dim),b.shape)&~ev.free
    score=score+12*rays(feasible,v).any(2)
    if worlds:
        gain=np.mean([actionable(b,project(w,v),v) for w in worlds],axis=0)
        score=score+35*gain
    # Candidate silhouettes delimit useful area; no unobserved rays assumed empty.
    score=score+0.01*fg
    return score

def rank_pixels(score,allowed,n):
    """Deterministic nonmax suppression with a soft local redundancy penalty."""
    s=score.copy();s[~allowed]=-np.inf
    yy,xx=np.indices(s.shape);chosen=[];quality=0.
    for i in range(n):
        y,x=np.unravel_index(np.argmax(s),s.shape)
        require(np.isfinite(s[y,x]),'Not enough available pixels')
        quality+=float(s[y,x]);chosen.append([int(x),int(y)])
        s*=1-.65*np.exp(-((xx-x)**2+(yy-y)**2)/8)
        s[y,x]=-np.inf
    return chosen,quality

def eligible_pixels(b,v,ev):
    depth=project(b,v)>0;idx=np.argwhere(depth)
    lo=np.maximum(idx.min(0)-2,0);hi=np.minimum(idx.max(0)+3,N)
    mask=np.zeros((N,N),bool);mask[lo[0]:hi[0],lo[1]:hi[1]]=True
    # Exclude previously measured signed rays in sparse arms.
    for s in ev.samples:
        if s['camera']==v:
            x,y=s['pixel_xy'];mask[y,x]=False
    return mask

def plan(p,g,variants):
    base_request=request(p,'none',[],0);b,ev=context(p,base_request,empty_reply(base_request))
    views=legal(p);out={}
    if not views:
        return {f'{policy}-{q}':request(p,'none',[],q) for policy in POLICIES for q in QUOTAS}|{k:request(p,'none',[],N*N) for k in ('full-legacy','full-adaptive')}
    orth=[v for v in views if v[0]!=ev.axis] or views
    gg=dict(g,availability=['range:'+v for v in orth]);legacy=deterministic_view(gg)
    old=legacy.split(':')[-1] if legacy!='none' else max(orth,key=lambda v:(int((project(b,v)>0).sum()),v))
    worlds=alternatives(b,ev,variants)
    scores={v:priorities(b,ev,worlds,v) for v in views}
    masks={v:eligible_pixels(b,v,ev) for v in views}
    for v in views:
        # Permit target cues outside candidate bounding box (missing outlines).
        masks[v]|=scores[v]>0
        for s in ev.samples:
            if s['camera']==v:
                x,y=s['pixel_xy'];masks[v][y,x]=False
        if masks[v].sum()<max(QUOTAS):masks[v]=np.ones((N,N),bool)
    # Shared candidate bbox for random and spread, without priority expansion.
    uniform=eligible_pixels(b,old,ev)
    if uniform.sum()<max(QUOTAS):uniform=masks[old]
    pixels=np.argwhere(uniform)
    rng=np.random.default_rng(int(sha256(('09a8-random-v1'+input_identity(p)).encode()).hexdigest()[:16],16))
    random=pixels[rng.permutation(len(pixels))]
    # Farthest-point coverage, starting near center, independent of priorities.
    ds=((pixels-pixels.mean(0))**2).sum(1);i=int(ds.argmin());spread=[];dist=np.full(len(pixels),np.inf)
    for _ in range(max(QUOTAS)):
        spread.append(pixels[i]);dist=np.minimum(dist,((pixels-pixels[i])**2).sum(1));dist[i]=-1;i=int(dist.argmax())
    convert=lambda rows:[[int(x),int(y)] for y,x in rows]
    for q in QUOTAS:
        out['spread-'+str(q)]=request(p,old,convert(spread[:q]),q)
        out['random-'+str(q)]=request(p,old,convert(random[:q]),q)
        ranked={v:rank_pixels(scores[v],masks[v],q) for v in views}
        out['targeted-'+str(q)]=request(p,old,ranked[old][0],q)
        best=min(views,key=lambda v:(-ranked[v][1],v!=old,v))
        out['adaptive-'+str(q)]=request(p,best,ranked[best][0],q)
    full=[[x,y] for y in range(N) for x in range(N)]
    out['full-legacy']=request(p,old,full,N*N)
    out['full-adaptive']=request(p,out['adaptive-16']['camera'],full,N*N)
    return out

def edit(p,r,reply):
    b,e=context(p,r,reply)
    options=[];eligible=[]
    a=(b&~e.free)|e.occupied
    for name,result in [('all',a),('subtract',b&~e.free),('restore',b|e.occupied)]:
        if int((b!=result).sum())>LIMIT:
            options.append(dict(id=name,skipped='cell_budget'));continue
        prop=make_proposal(b,result,e,name);_,verdict=verify_proposal(b,prop,e)
        options.append(dict(id=name,proposal=prop,verdict=verdict))
        if verdict['eligible']:
            improvement=sum(verdict['before'].values())-sum(verdict['after'].values())
            eligible.append((-improvement,int((b!=result).sum()),name,prop))
    if not eligible:return b.copy(),dict(choice='none',options=options,journal=None,rollback_sha256=hash_grid(b))
    _,_,name,prop=min(eligible)
    final,journal=commit(b,prop,e);require(np.array_equal(rollback(final,journal),b),'Rollback failed')
    return final,dict(choice=name,options=options,journal=journal,rollback_sha256=hash_grid(b))
