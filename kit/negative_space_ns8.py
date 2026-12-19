"""NS.8: local bidirectional repair and appearance proposals on canonical voxel grids.

A proposal is a reversible, hash-bound experiment, never edit authorization.
Orthographic pixel coordinates use ascending remaining voxel axes for BOTH
opposite cameras. A registered art mask/semantic cue remains a hypothesis.
This does not authenticate source provenance or supersede NS.5–7 review.
"""
from dataclasses import dataclass
import hashlib,json
import numpy as np
from scipy import ndimage as ndi

UNKNOWN,BG,FG=0,1,2
MODES=("add","remove","reconcile","paint","semantic_add")
SCHEMA="ns8-packet-v1"
JOURNAL="ns8-proposal-v1"
MAX_CELLS=128**3

def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def array_digest(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256();h.update(canonical([str(a.dtype),list(a.shape)]).encode());h.update(a.tobytes());return h.hexdigest()
def model_digest(g,c):return digest([array_digest(g),array_digest(c)])
def count(a):return int(np.count_nonzero(a))
def axis_shape(shape,axis):return tuple(s for k,s in enumerate(shape) if k!=axis)
def expand(a,axis,shape):return np.broadcast_to(np.expand_dims(a,axis),shape)
def mask(g,axis):return g.any(axis=axis)
def components(g):return int(ndi.label(g)[1])

@dataclass(frozen=True)
class View:
    id:str
    family:str
    axis:int
    near:int # +1 = highest index is near, -1 = lowest index is near
    modality:str # mask: independently justified labels; art: conditional proposal
    labels:np.ndarray
    rgb:np.ndarray|None=None
    semantic:np.ndarray|None=None

@dataclass(frozen=True)
class Packet:
    grid:np.ndarray
    color:np.ndarray
    roi:np.ndarray
    protected:np.ndarray
    views:tuple

def validate(p):
    g=p.grid
    if not isinstance(g,np.ndarray) or g.ndim!=3 or g.dtype!=np.bool_ or g.size>MAX_CELLS or min(g.shape)<2:raise ValueError("grid shape/type")
    if p.color.shape!=g.shape+(3,) or p.color.dtype!=np.uint8:raise ValueError("RGB grid")
    for a in (p.roi,p.protected):
        if a.shape!=g.shape or a.dtype!=np.bool_:raise ValueError("region mask")
    if not 1<=len(p.views)<=32:raise ValueError("view count")
    seen=set()
    for v in p.views:
        if not isinstance(v.id,str) or not v.id or v.id in seen or not isinstance(v.family,str) or not v.family or len(v.id)>120 or len(v.family)>120:raise ValueError("view identity")
        seen.add(v.id)
        if type(v.axis)!=int or v.axis not in (0,1,2) or type(v.near)!=int or v.near not in (-1,1) or v.modality not in ("mask","art"):raise ValueError("view metadata")
        s=axis_shape(g.shape,v.axis)
        if v.labels.shape!=s or v.labels.dtype!=np.uint8 or not np.isin(v.labels,(UNKNOWN,BG,FG)).all():raise ValueError("pixel labels")
        if v.rgb is not None and (v.rgb.shape!=s+(3,) or v.rgb.dtype!=np.uint8):raise ValueError("pixel RGB")
        if v.semantic is not None and (v.semantic.shape!=s or v.semantic.dtype!=np.bool_ or np.any(v.semantic&(v.labels!=FG))):raise ValueError("semantic mask must be foreground subset")
    return p

def packet_digest(p):
    validate(p)
    return digest(dict(schema=SCHEMA,base=model_digest(p.grid,p.color),roi=array_digest(p.roi),protected=array_digest(p.protected),
        views=[dict(id=v.id,family=v.family,axis=v.axis,near=v.near,modality=v.modality,labels=array_digest(v.labels),rgb=None if v.rgb is None else array_digest(v.rgb),semantic=None if v.semantic is None else array_digest(v.semantic)) for v in p.views]))

def axes(p):
    out=[]
    for a in range(3):
        s=axis_shape(p.grid.shape,a);bg=np.zeros(s,bool);fg=bg.copy();trusted_bg=bg.copy();trusted_fg=bg.copy()
        sems=[];families=set()
        for v in p.views:
            if v.axis!=a:continue
            families.add(v.family);bg|=v.labels==BG;fg|=v.labels==FG
            if v.modality=="mask":trusted_bg|=v.labels==BG;trusted_fg|=v.labels==FG
            if v.semantic is not None:sems.append(v.semantic)
        conflict=bg&fg
        out.append(dict(axis=a,bg=bg&~conflict,fg=fg&~conflict,conflict=conflict,
            trusted_bg=trusted_bg&~conflict,trusted_fg=trusted_fg&~conflict,
            semantic=np.logical_and.reduce(sems) if sems else None,families=sorted(families)))
    return out

def inspect(p):
    validate(p);g=p.grid;rows=[]
    for a,z in enumerate(axes(p)):
        m=mask(g,a);rows.append(dict(axis=a,missing=count(z["fg"]&~m),excess=count(z["bg"]&m),conflicting=count(z["conflict"]),unknown=count(~(z["fg"]|z["bg"]|z["conflict"])),trusted_empty_excess=count(z["trusted_bg"]&m),families=z["families"],semantic=z["semantic"] is not None))
    return dict(schema="ns8-inspection-v1",packet=packet_digest(p),shape=list(g.shape),editable=count(p.roi&~p.protected),components=components(g),axes=rows,
        recommendations=["inspect_conflicting_rays_and_source_lineage"] if any(r["conflicting"] for r in rows) else [],
        missing_depth="foreground only establishes existence along a ray; no addition depth is authorized",
        geometry_authorized=False)

def _shape_geometry(p,mode,margin):
    g=p.grid;s=g.shape;zs=axes(p);fgvotes=np.zeros(s,np.uint8);blocked=np.zeros(s,bool);hazard=blocked.copy();missing=blocked.copy();semantic=np.ones(s,bool);sem_axes=0
    for a,z in enumerate(zs):
        f=z["fg"];b=z["bg"];hazard|=expand(z["conflict"],a,s)
        relaxed=ndi.binary_dilation(f,iterations=margin) if margin else f
        # Comparison margins may include known background. Guard later refuses any
        # new contradictory foreground. A dilation cannot make unknown a measurement.
        fgvotes+=expand(relaxed,a,s)
        blocked|=expand(b&~relaxed,a,s)
        missing|=expand(f&~mask(g,a),a,s)
        if mode=="semantic_add" and z["semantic"] is not None:
            sem_axes+=1;semantic&=expand(z["semantic"],a,s)
    if mode=="semantic_add" and sem_axes<2:raise ValueError("semantic_add requires at least two nonparallel material views")
    editable=p.roi&~p.protected&~hazard
    add=(~g)&editable&~blocked&(fgvotes>=2)&missing&semantic if mode in ("add","reconcile","semantic_add") else np.zeros_like(g)
    # Remove only on actual explicit/hypothesized background rays, never RGB
    # darkness or semantic non-membership. Opposite conflicting rays quarantine.
    empty=np.zeros(s,bool)
    for a,z in enumerate(zs):empty|=expand(z["bg"],a,s)
    remove=g&editable&empty if mode in ("remove","reconcile") else np.zeros_like(g)
    return add,remove,hazard,fgvotes

def visible_ids(g,axis,near):
    a=np.moveaxis(g,axis,0);m=a.any(0);idx=(a.shape[0]-1-np.argmax(a[::-1],0)) if near==1 else np.argmax(a,0)
    # -1 denotes no hit; remaining axes are canonical ascending order.
    coord=np.indices(m.shape);coords=list(coord);coords.insert(axis,idx)
    return np.where(m,np.ravel_multi_index(tuple(coords),g.shape),-1)

def appearance(p):
    g=p.grid;c=p.color;zs=axes(p);edit=(p.roi&~p.protected).ravel();samples={}
    # Limit one sample per upstream family and camera orientation per cell.
    for v in sorted(p.views,key=lambda v:v.id):
        if v.rgb is None:continue
        z=zs[v.axis];hits=visible_ids(g,v.axis,v.near);valid=(hits>=0)&(v.labels==FG)&~z["conflict"]
        for k,rgb in zip(hits[valid],v.rgb[valid]):
            k=int(k)
            if not edit[k]:continue
            samples.setdefault(k,{}).setdefault((v.family,v.axis,v.near),[]).append(np.asarray(rgb,dtype=np.int16))
    out=c.copy().reshape(-1,3);changed=[];abstain=0
    for k,records in sorted(samples.items()):
        groups=[np.array(x,dtype=np.int16) for x in records.values()]
        if any(np.max(np.ptp(x,axis=0))>45 for x in groups):abstain+=1;continue
        colors=np.array([np.rint(np.median(x,axis=0)) for x in groups],dtype=np.int16)
        # A strong disagreement is a request for better appearance observations,
        # not a reason to cut or sculpt. No confidence from duplicate images.
        if np.max(np.ptp(colors,axis=0))>45:abstain+=1;continue
        new=np.rint(np.median(colors,axis=0)).astype(np.uint8)
        if not np.array_equal(new,out[k]):changed.append([k,out[k].tolist(),new.tolist()]);out[k]=new
    return out.reshape(c.shape),changed,dict(sampled_cells=len(samples),appearance_conflicts=abstain)

def _guard(p,raw):
    reasons=[];rows=[]
    for a,z in enumerate(axes(p)):
        m0=mask(p.grid,a);m1=mask(raw,a)
        lost=count(z["fg"]&m0&~m1);extra=count(z["bg"]&~m0&m1)
        rows.append(dict(axis=a,new_foreground_loss=lost,new_background_excess=extra))
        if lost:reasons.append("new_foreground_loss")
        if extra:reasons.append("new_background_excess")
    if components(raw)!=components(p.grid):reasons.append("component_count_change")
    if np.any((raw!=p.grid)&(~p.roi|p.protected)):reasons.append("protected_region_change")
    return sorted(set(reasons)),rows

def propose(p,mode,margin=0):
    validate(p)
    if mode not in MODES or type(margin)!=int or not 0<=margin<=2 or (margin and mode not in ("add","reconcile","semantic_add")):raise ValueError("proposal policy")
    g=p.grid;c=p.color;after=g.copy();paint=c.copy();changes=[];meta={}
    if mode=="paint":
        paint,changes,meta=appearance(p);raw=after;hazard=np.zeros(g.shape,bool)
    else:
        add,remove,hazard,votes=_shape_geometry(p,mode,margin)
        raw=(g|add)&~remove
    reasons,projection=_guard(p,raw)
    # Only guarded candidates may be staged. They remain unapproved previews.
    if not reasons:after=raw.copy()
    else:paint=c.copy();changes=[]
    j=dict(schema=JOURNAL,packet=packet_digest(p),policy=dict(mode=mode,margin=margin),base=model_digest(g,c),
        result=model_digest(after,paint),state="rejected" if reasons else "proposal_only",authorized=False,
        raw_add=np.flatnonzero(raw&~g).tolist(),raw_remove=np.flatnonzero(g&~raw).tolist(),
        add=np.flatnonzero(after&~g).tolist(),remove=np.flatnonzero(g&~after).tolist(),paint=changes,
        guards=reasons,projections=projection,quarantined_editable_cells=count(hazard&p.roi&~p.protected),appearance=meta,
        limitations=["registered canonical axis masks only","art and semantic cues are conditional","foreground does not localize occupied depth","no application authority; use independent reviewed authorization"])
    j["sha256"]=digest(j)
    return after,paint,j

def verify(p,j):
    if not isinstance(j,dict):raise ValueError("journal")
    x=dict(j);sha=x.pop("sha256",None)
    if sha!=digest(x) or j.get("schema")!=JOURNAL or j.get("authorized") is not False:raise ValueError("changed journal or authority")
    if j["packet"]!=packet_digest(p):raise ValueError("changed packet")
    a,c,expected=propose(p,**j["policy"])
    if canonical(expected)!=canonical(j):raise ValueError("proposal does not replay")
    return a,c

def rollback(p,g,c,j):
    a,b=verify(p,j)
    if model_digest(g,c)!=model_digest(a,b):raise ValueError("changed candidate")
    grid=g.copy();color=c.copy();grid.ravel()[j["add"]]=False;grid.ravel()[j["remove"]]=True
    for k,old,new in j["paint"]:color.reshape(-1,3)[k]=old
    if model_digest(grid,color)!=j["base"]:raise ValueError("rollback mismatch")
    return grid,color

def independent_review(p,j,external):
    """Mask-only veto/escalation, not permission. External masks cannot prove depth."""
    candidate,_=verify(p,j);validate(external)
    if model_digest(p.grid,p.color)!=model_digest(external.grid,external.color) or not np.array_equal(p.roi,external.roi) or not np.array_equal(p.protected,external.protected):raise ValueError("external packet base/region mismatch")
    families={v.family for v in p.views};eligible=[v for v in external.views if v.family not in families and v.modality=="mask"]
    conflicts=[];veto=set();fg_loss=[];removal_conflict=set();removal_empty=set()
    ignored=len(external.views)-len(eligible)
    if eligible:
        q=Packet(p.grid,p.color,p.roi,p.protected,tuple(eligible));zs=axes(q)
        for a,z in enumerate(zs):
            added=candidate&~p.grid;blocked=expand(z["bg"]|z["conflict"],a,p.grid.shape)
            veto.update(np.flatnonzero(added&blocked).tolist())
            lost=z["fg"]&mask(p.grid,a)&~mask(candidate,a)
            if lost.any():fg_loss.append(dict(axis=a,pixels=count(lost)))
            if z["conflict"].any():conflicts.append(dict(axis=a,pixels=count(z["conflict"])))
            removed=p.grid&~candidate
            removal_conflict.update(np.flatnonzero(removed&expand(z["conflict"],a,p.grid.shape)).tolist())
            removal_empty.update(np.flatnonzero(removed&expand(z["bg"],a,p.grid.shape)).tolist())
            # For removals on conflicting external rays, keep them unresolved.
    return dict(schema="ns8-mask-review-v1",parent=j["sha256"],external=packet_digest(external),eligible_views=len(eligible),ignored_views=ignored,
        new_addition_veto=sorted(veto),new_foreground_loss=fg_loss,external_conflicts=conflicts,removal_mask_witness=sorted(removal_empty-removal_conflict),removal_conflict=sorted(removal_conflict),
        next_action="request_independently_calibrated_range_or_abstain",authorized=False,
        caveat="declared source lineage is not authenticated; masks cannot certify added depth")
