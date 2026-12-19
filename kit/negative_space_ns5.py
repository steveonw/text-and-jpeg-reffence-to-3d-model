"""NS.5 sparse calibrated range, varied opening orientations, scratch brush.

World prior/scale and calibration are supplied. Opening face/shape are not.
Hypothetical reading priorities never authorize a removal. Real sparse
intervals certify prefix cells and protect the entire possible first hit.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import numpy as np
from scipy import ndimage
import negative_space_ns2 as m
import negative_space_ns3 as b

FACES=("xp","xn","yp","yn","zp","zn")
FACE_VECTOR={f:np.eye(3)[i//2]*(1 if i%2==0 else -1) for i,f in enumerate(FACES)}
def frame(face):
    n=FACE_VECTOR[face];i=int(np.flatnonzero(n)[0]);u=np.eye(3)[(i+1)%3];v=np.cross(n,u);return n,u,v
ACQUIRE={};REVIEW={}
for f in FACES:
    n,u,v=frame(f)
    ACQUIRE[f"ns5_{f}_a"]=tuple(n+.12*u+.14*v)
    ACQUIRE[f"ns5_{f}_b"]=tuple(n-.20*u+.09*v)
    REVIEW[f"ns5_review_{f}_a"]=tuple(n+.06*u-.18*v)
    REVIEW[f"ns5_review_{f}_b"]=tuple(n-.08*u+.22*v)
INITIAL={"ns5_initial_a":(.8,.55,1.),"ns5_initial_b":(-.8,.45,.75),"ns5_initial_top":(0.,1.,0.)}
QUOTAS=(24,48)
ARMS=("spread","static","adaptive")
STROKE=64;LIMIT=1024;CAP=32
STRUCT=ndimage.generate_binary_structure(3,1)
_STATIC={}
CENTER=np.array(m.GRID)/2;XYZ=m.CENTERS-CENTER
PROTOCOL=dict(schema="ns5-v1",acquire=ACQUIRE,review=REVIEW,initial=INITIAL,face=FACES,
    quotas=QUOTAS,arms=ARMS,view_count=2,review_views=2,review_quota="Q/2 each, acquisition Q each; total 3Q",
    planning="identity-free generic candidate bank and initial RGB/mask weights; spread shares static-view pair, static predicts first support, adaptive sees only actual first reply",
    authority="at least two distinct directions, one acquired, reject possible-hit intervals; sampled rays only",
    brush=dict(stroke_limit=STROKE,total_limit=LIMIT,attempt_limit=CAP),review_rule="targeted sparse independent review, veto never edit authority",
    limits="known registered cube size and calibration, unknown cavity orientation/shape; DDA ordinal interval, not metric distance; no real photos")

@contextmanager
def registered():
    old=m.VIEWS;m.VIEWS=dict(old,**INITIAL,**ACQUIRE,**REVIEW)
    try:yield
    finally:m.VIEWS=old;m.camera.cache_clear();ray_data.cache_clear();scenarios.cache_clear();features.cache_clear();worlds.cache_clear();_STATIC.clear()

def prior(size):
    if type(size)!=int or size not in (10,12,14):raise ValueError("invalid prior size")
    return (np.abs(XYZ)<size/2).all(1).reshape(m.GRID)

def geometry(size,h):
    """Parameterized cube-face cavity/paint; slope translates center with depth.
    Voxel-center samples, known prior. Hidden control used only by private generator."""
    base=prior(size)
    kind,face,radius,depth,slope,stretch=h
    if kind=="flat":return base,np.zeros((m.N,6),bool)
    if kind=="hidden":
        occ=base&~((XYZ**2).sum(1).reshape(m.GRID)<(size*.22)**2)
        return occ,np.zeros((m.N,6),bool)
    n,u,v=frame(face);d=size/2-XYZ@n;x=XYZ@u-slope*(d-.5);y=XYZ@v
    ellipse=(x/radius)**2+(y/(radius*stretch))**2<=1
    region=base.ravel()&ellipse
    inner=np.zeros((m.N,6),bool)
    if kind=="paint":
        f=int(np.flatnonzero((m.NORMALS==n).all(1))[0]);inner[:,f]=region&(d<1)
        return base,inner
    rem=(region&(d<=depth)).reshape(m.GRID);occ=base&~rem
    for f,nn in enumerate(m.NORMALS.astype(int)):
        ax=int(np.flatnonzero(nn)[0]);inner[:,f]=(occ&np.roll(rem,-int(nn[ax]),axis=ax)).ravel()
    return occ,inner

def hypotheses(size):
    out=[("flat","yp",1.,0,0.,1.)]
    for f in FACES:
        out.append(("paint",f,size*.29,0,0.,.85))
        for rad in (.25,.34):
            for kind,depth in (("pocket",int(size*.5)),("through",size)):
                out.append((kind,f,size*rad,depth,0.,1.))
        out.append(("pocket",f,size*.31,int(size*.7),.22,.80))
        out.append(("groove",f,size*.30,2,0.,.85))
    return out

@lru_cache(None)
def worlds(size):
    return tuple(geometry(size,h) for h in hypotheses(size))

@lru_cache(None)
def features(size,rig,views):
    roi=np.stack([ray_data(size,v)[3].reshape(m.H,m.W) for v in views])
    fs=[]
    for occ,inner in worlds(size):
        f=m.render_geometry(occ,inner,rig,views)
        fs.append(m.Features(f.mask,f.shade,f.inner,roi))
    return tuple(fs)

@lru_cache(None)
def ray_data(size,view):
    idx=m.camera(view).idx
    inside=np.r_[prior(size).ravel(),False][idx]
    roi=inside.any(1);pixels=np.flatnonzero(roi)
    return idx,inside,pixels,roi

def axis(view):
    d=m._unit(m.VIEWS[view]);k=np.flatnonzero(np.abs(d)>1e-10)[0]
    if d[k]<0:d=-d
    return tuple(np.round(d,10))

def code_grid(occ,view):
    idx=m.camera(view).idx;hit=np.r_[occ.ravel(),False][idx];fg=hit.any(1)
    return np.where(fg,hit.argmax(1),-1).astype(np.int16)

@lru_cache(None)
def scenarios(size,view):
    """Per-hypothesis predicted first hit at every ray; strictly hypothetical."""
    return np.stack([code_grid(occ,view) for occ,_ in worlds(size)])

def legal_pixels(size,view):
    return ray_data(size,view)[2]

def validate_read(size,rec):
    if set(rec)!={"view","pixel","lo","hi","available"}:raise ValueError("reading schema")
    v=rec["view"];p=rec["pixel"];lo=rec["lo"];hi=rec["hi"];av=rec["available"]
    if v not in set(ACQUIRE)|set(REVIEW) or type(p)!=int or not 0<=p<m.H*m.W or not ray_data(size,v)[3][p]:raise ValueError("reading calibration or ray")
    if type(av)!=bool or type(lo)!=int or type(hi)!=int:raise ValueError("reading type")
    n=int((m.camera(v).idx[p]!=m.N).sum())
    if not ((not av and lo==hi==-2) or (av and (lo==hi==-1 or 0<=lo<=hi<n))):raise ValueError("invalid range interval")
    return v,p,lo,hi,av

def ray_cells(size,rec):
    v,p,lo,hi,av=validate_read(size,rec);ray=m.camera(v).idx[p];ray=ray[ray!=m.N]
    if not av:return ray[:0],ray[:0]
    if lo==-1:return ray,ray[:0]
    return ray[:lo],ray[lo:hi+1]

def evid(size,o,reads):
    axes={};positive=np.zeros(m.N,bool);fresh=np.zeros(m.N,bool)
    for v,mask,av in zip(o.views,o.mask,o.available):
        q=axes.setdefault(axis(v),np.zeros(m.N+1,bool));q[m.camera(v).idx[(~mask&av).ravel()].ravel()]=True
    seen=set()
    for rec in reads:
        v,p,*_=validate_read(size,rec)
        if (v,p) in seen:raise ValueError("repeat sampled ray")
        seen.add((v,p));empty,protected=ray_cells(size,rec)
        axes.setdefault(axis(v),np.zeros(m.N+1,bool))[empty]=True
        fresh[empty]=True;positive[protected]=True
    count=np.zeros(m.N,np.uint8)
    for q in axes.values():count+=q[:m.N]
    return count,fresh,positive

def initial_weights(size,o,reads):
    scores=[]
    for k,f in enumerate(features(size,o.rig,o.views)):
        s,_=m.score_features(f,o);s=0. if s is None else s
        bad=0;valid=0
        for r in reads:
            v,p,lo,hi,av=validate_read(size,r)
            if av:
                valid+=1;code=int(scenarios(size,v)[k,p])
                bad+=not (code==-1 if lo==-1 else lo<=code<=hi)
        if valid:s+=.35*bad/valid
        scores.append(s)
    z=np.array(scores);w=np.exp(-(z-z.min())/.045)+.025;return w/w.sum()

def model_missing(size,w):
    p=np.zeros(m.N,float)
    for weight,(occ,_) in zip(w,worlds(size)):p+=weight*(~occ.ravel())
    return p

def ray_expectation(size,view,w):
    idx,inside,pixels,_=ray_data(size,view)
    ray=idx[pixels];steps=np.arange(ray.shape[1])
    codes=scenarios(size,view)[:,pixels]
    pe=np.tensordot(w,(codes[:,:,None]==-1)|(steps[None,None,:]<codes[:,:,None]),axes=(0,0))
    return pixels,ray,pe*inside[pixels]

def rank_view(size,view,w,value,q,overlap=None):
    pixels,ray,pe=ray_expectation(size,view,w)
    if len(pixels)<q:raise ValueError("insufficient legal ray inventory")
    # Each ray is selected at most once. Subtract overlapping expected
    # evidence as the selection grows, avoiding redundant adjacent rays.
    value=np.r_[value.copy(),0.]
    score=(pe*value[ray]).sum(1)
    orders=[];gain=0.;expected=np.zeros(m.N+1,float)
    for _ in range(q):
        k=int(np.argmax(score));g=float(score[k])
        if not np.isfinite(g):raise ValueError("short ranked request")
        orders.append(int(pixels[k]));gain+=g
        idx=ray[k];probs=pe[k];np.maximum.at(expected,idx,probs)
        value[idx]*=(1-.55*probs)
        # Adjacent/oblique rays may traverse the same cells.
        score=(pe*value[ray]).sum(1);score[np.isin(pixels,orders)]=-np.inf
    return orders,round(gain,8),expected[:m.N]

def spread(size,view,q):
    pix=legal_pixels(size,view);pts=np.stack(np.unravel_index(pix,(m.H,m.W)),1)
    center=pts.mean(0);dist=((pts-center)**2).sum(1);pos=int(np.argmin(dist))
    selected=[];nearest=np.full(len(pix),np.inf)
    for _ in range(q):
        selected.append(int(pix[pos]));nearest=np.minimum(nearest,((pts-pts[pos])**2).sum(1));nearest[np.isin(pix,selected)]=-np.inf
        pos=int(np.argmax(nearest))
    return selected

def best(size,views,w,val,q):
    ranks=[]
    for v in views:
        p,g,e=rank_view(size,v,w,val,q);ranks.append((v,p,g,e))
    return min(ranks,key=lambda z:(-z[2],list(ACQUIRE).index(z[0])))

def values(size,w,count,positive):
    p=model_missing(size,w);scope=prior(size).ravel()&~positive
    return scope*(.08+p+2*p*(1-p))*(1+.5*(count==1))

def plan(size,o,legal,q,arm,wave,reads):
    if arm not in ARMS or q not in QUOTAS or wave not in (1,2) or len(reads)!=(wave-1)*q:raise ValueError("invalid request budget")
    if len(set(legal))!=len(legal) or not set(legal)<=set(ACQUIRE) or len(legal)<2:raise ValueError("bad legal views")
    legal=tuple(v for v in ACQUIRE if v in legal)
    key=(size,m.signature(o),legal,q)
    if key not in _STATIC:
        c,fr,p=evid(size,o,[]);w=initial_weights(size,o,[]);val=values(size,w,c,p)
        v1,px1,g1,exp=best(size,legal,w,val,q)
        rem=[v for v in legal if axis(v)!=axis(v1)]
        # Static second wave uses the expected, NOT measured, support pattern.
        v2,px2,g2,_=best(size,rem,w,val*(.25+3.0*exp+1.2*(c==1)),q)
        _STATIC[key]=(v1,px1,g1,v2,px2,g2)
    v1,px1,g1,v2,px2,g2=_STATIC[key]
    rem=[v for v in legal if axis(v)!=axis(v1)]
    if arm=="spread":px1=spread(size,v1,q);px2=spread(size,v2,q)
    if wave==1:return dict(view=v1,pixels=px1,planned_second=v2,priority=g1)
    if any(r["view"]!=v1 or r["pixel"]!=px for r,px in zip(reads,px1)):raise ValueError("unexpected first reply")
    if arm!="adaptive":return dict(view=v2,pixels=px2,planned_second=v2,priority=g2)
    c,fr,p=evid(size,o,reads);w=initial_weights(size,o,reads);val=values(size,w,c,p)
    # Prefer rays able to overlap actual first-wave witnesses. If first
    # acquisition is missing, keep a small uncertainty search instead.
    val*=.24+3.5*((c==1)&fr)+1.0*(c==1)+.35*(c==0)
    val[(c>=2)&fr]=0
    v,pix,g,_=best(size,rem,w,val,q)
    return dict(view=v,pixels=pix,planned_second=v2,priority=g)

def component_spans(base,empty):
    """Opposite faces of the supplied cube, per connected void component."""
    labs,n=ndimage.label(base&empty,STRUCT);pairs=[]
    coords=np.argwhere(base);lo=coords.min(0);hi=coords.max(0)
    for dim in range(3):
        x=np.unique(np.take(labs,lo[dim],axis=dim));y=np.unique(np.take(labs,hi[dim],axis=dim))
        for k in np.intersect1d(x[x>0],y[y>0]):pairs.append((dim,labs==k))
    return pairs

def spans(base,empty,dim):
    return any(d==dim for d,_ in component_spans(base,empty))

def new_lost(before,after,o,reads):
    if b.new_loss(before,after,o):return True
    for r in reads:
        if r["available"] and r["lo"]>=0:
            ids=m.camera(r["view"]).idx[r["pixel"]];ids=ids[ids!=m.N]
            if before.ravel()[ids].any() and not after.ravel()[ids].any():return True
    return False

def propose(size,o,reads,q,arm):
    if arm not in ARMS or q not in QUOTAS or len(reads)!=2*q:raise ValueError("incorrect acquisition count")
    vs={r["view"] for r in reads}
    if len(vs)!=2 or len({axis(v) for v in vs})!=2:raise ValueError("two independent view requests required")
    if any(v not in ACQUIRE or sum(r["view"]==v for r in reads)!=q for v in vs):raise ValueError("acquisition inventory")
    base=prior(size);current=base.copy();count,fresh,protected=evid(size,o,reads)
    allowed=(base.ravel()&(count>=2)&fresh&~protected).reshape(m.GRID)
    labs,n=ndimage.label(allowed,STRUCT)
    components=sorted([np.flatnonzero(labs.ravel()==i) for i in range(1,n+1)],key=lambda x:(-len(x),x[0]))
    strokes=[]
    for ids in components:
        for start in range(0,len(ids),STROKE):
            left=LIMIT-int((base!=current).sum())
            if len(strokes)>=CAP or left<=0:break
            chunk=ids[start:start+min(STROKE,left)];after=current.copy();after.ravel()[chunk]=False
            reason=[]
            if new_lost(current,after,o,reads):reason.append("foreground_loss")
            if b.components(after)>b.components(current):reason.append("solid_disconnection")
            # Every opposite-face empty component must contain its own direct
            # witnessed path; also preserve topology of the supplied outer body.
            for dim,region in component_spans(base,~after):
                if not spans(base,region&allowed,dim):reason.append("unsupported_opposite_face_path");break
            strokes.append(dict(ids=chunk.tolist(),before=b.grid_digest(current),after=b.grid_digest(after) if not reason else b.grid_digest(current),reasons=reason))
            if not reason:current=after
        if len(strokes)>=CAP or int((base!=current).sum())>=LIMIT:break
    removed=base&~current
    if (removed&~allowed).any():raise ValueError("outside authority")
    tx=dict(schema="ns5-transaction-v1",prior_size=size,arm=arm,quota=q,
            source=b.obj_digest(dict(initial=m.signature(o),readings=reads)),
            base=b.grid_digest(base),result=b.grid_digest(current),ids=np.flatnonzero(removed).tolist(),strokes=strokes,
            allowed=int(allowed.sum()),conflicts=int((base.ravel()&(count>0)&protected).sum()),
            unresolved=int((allowed&current).sum()))
    tx["sha256"]=b.obj_digest(tx);return current,tx

def rollback(current,tx):
    q=dict(tx);sha=q.pop("sha256",None)
    if q.get("schema")!="ns5-transaction-v1" or sha!=b.obj_digest(q):raise ValueError("transaction changed")
    ids=q["ids"]
    if type(ids)!=list or any(type(i)!=int or not 0<=i<m.N for i in ids) or ids!=sorted(set(ids)) or len(ids)>LIMIT or not prior(q["prior_size"]).ravel()[ids].all():raise ValueError("invalid edit IDs")
    if b.grid_digest(current)!=q["result"] or current.ravel()[ids].any():raise ValueError("stale model")
    out=current.copy();out.ravel()[ids]=True
    if b.grid_digest(out)!=q["base"]:raise ValueError("rollback mismatch")
    return out

def review_plan(size,tx,q,legal):
    """Target frozen edited cells without using private answer or review replies."""
    if q not in QUOTAS or len(set(legal))!=len(legal) or not set(legal)<=set(REVIEW) or len(legal)<2:raise ValueError("review inventory")
    base=prior(size);after=base.copy();after.ravel()[tx["ids"]]=False;delta=(base&~after).ravel()
    val=np.r_[delta.astype(float),0.];chosen=[];used=set()
    for _ in range(2):
        options=[]
        for v in legal:
            if axis(v) in used:continue
            px=legal_pixels(size,v);idx=m.camera(v).idx[px]
            diff=(code_grid(base,v)[px]!=code_grid(after,v)[px])
            score=val[idx].sum(1)+3*diff
            order=np.lexsort((px,-score))[:q//2];quality=float(score[order].sum())
            p=px[order].tolist() if quality>0 else spread(size,v,q//2)
            options.append((v,p,quality))
        v,p,g=min(options,key=lambda z:(-z[2],list(REVIEW).index(z[0])))
        chosen.append(dict(view=v,pixels=p,priority=round(g,8)));used.add(axis(v))
        val[m.camera(v).idx[p].ravel()]*=.4
    return chosen

def review_veto(size,tx,reads,q):
    if len(reads)!=q or len({r["view"] for r in reads})!=2 or any(r["view"] not in REVIEW for r in reads):raise ValueError("review ray budget")
    if any(sum(x["view"]==v for x in reads)!=q//2 for v in {r["view"] for r in reads}):raise ValueError("review imbalance")
    base=prior(size);after=base.copy();after.ravel()[tx["ids"]]=False;delta=(base&~after).ravel()
    relevant=False
    seen=set()
    for r in reads:
        v,p,lo,hi,av=validate_read(size,r)
        if (v,p) in seen:raise ValueError("duplicate review ray")
        seen.add((v,p))
        if not av:continue
        ray=m.camera(v).idx[p];ray=ray[ray!=m.N]
        relevant|=bool(delta[ray].any())
        if lo>=0 and delta[ray[lo:hi+1]].any():return "review_surface_conflict"
        if lo>=0 and base.ravel()[ray].any() and not after.ravel()[ray].any():return "review_foreground_loss"
    if not delta.any():return "no-edit"
    return "accepted" if relevant else "review_unavailable"

def metrics(size,after,true):
    base=prior(size);target=base&~true;removed=base&~after
    good=int((target&removed).sum());wrong=int((removed&~target).sum())
    return dict(correct=good,false=wrong,target=int(target.sum()),missed=int(target.sum())-good,exact=bool(np.array_equal(after,true)),
                path=bool(component_spans(base,~after)),true_path=bool(component_spans(base,~true)),
                iou=float((after&true).sum()/max(1,(after|true).sum())))
