"""09A.9 non-editing artist-inspired diagnostics.

Only candidate geometry, supplied RGB/ternary masks and explicit external
calibration correspondences are inspected. No source depth, source truth,
auto-registration to candidate outline, or geometry mutation. Signed opposite
views share silhouette rays but retain independent appearance.
"""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from fixture_views import N,AXES,calibration,project,read_packet,grid,write
from fixture_evidence import pixel_indices
from spot_range import rank_pixels

THRESHOLDS=dict(raw_rgb=30,luma=18,gradient=14,gradient_strong=32,chroma=12,anchor_residual=0.35)
ANCHORS=np.array([[4,4],[59,4],[4,59],[59,59]],float)
NAMES=('raw_rgb','aligned_rgb','outline','shape_hint','triage','appearance','chroma','candidate_jump','conflict','unavailable','edge_uncertain')
QUOTAS=(4,16)

def require(ok,msg):
    if not ok:raise ValueError(msg)

def read(p):return json.loads(Path(p).read_bytes())

def registration(rows):
    """Fit source = scale * canonical + translation from supplied external
    corresponding fiducial centers only. No object-shape registration."""
    bad=dict(status='unregistered',scale=None,translation=None,residual=None,tolerance=None)
    if not isinstance(rows,list) or len(rows)<3 or len(rows)>4:return bad
    try:
        a=np.asarray([r['canonical_xy'] for r in rows],float)
        b=np.asarray([r['source_xy'] for r in rows],float)
    except (ValueError,KeyError,TypeError):return bad
    if a.shape!=(len(rows),2) or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():return bad
    if len(np.unique(a,axis=0))!=len(a) or any(not np.any(np.all(ANCHORS==v,axis=1)) for v in a):return bad
    if np.linalg.matrix_rank(a-a.mean(0))<2:return bad
    ac=a-a.mean(0);bc=b-b.mean(0);s=float((ac*bc).sum()/(ac*ac).sum());t=b.mean(0)-s*a.mean(0)
    residual=float(np.max(np.linalg.norm(s*a+t-b,axis=1)))
    if not .80<=s<=1.20 or residual>THRESHOLDS['anchor_residual'] or np.max(np.abs(t))>12:return bad
    # Only precisely calibrated lattice translation permits a zero pixel band.
    lattice=abs(s-1)<1e-8 and np.max(np.abs(t-np.rint(t)))<1e-8 and residual<1e-8
    if lattice:s=1.;t=np.rint(t)
    return dict(status='aligned',scale=s,translation=t.tolist(),residual=residual,tolerance=0 if lattice else 1)

def warp(rgb,mask,r):
    require(rgb.shape==(N,N,3) and rgb.dtype==np.uint8 and mask.shape==(N,N) and np.isin(mask,[0,128,255]).all(),'Bad image')
    if r['status']!='aligned':return np.zeros_like(rgb),np.full(mask.shape,128,np.uint8),np.zeros(mask.shape,bool)
    s=r['scale'];tx,ty=r['translation'];yy,xx=np.indices(mask.shape,dtype=float)
    x=s*xx+tx;y=s*yy+ty
    valid=(x>=0)&(x<=N-1)&(y>=0)&(y<=N-1)
    aligned=np.stack([ndi.map_coordinates(rgb[:,:,i].astype(float),(y,x),order=1,mode='constant',cval=0,prefilter=False) for i in range(3)],axis=-1)
    m=ndi.map_coordinates(mask,(y,x),order=0,mode='constant',cval=128,prefilter=False);m[~valid]=128
    return np.clip(np.rint(aligned),0,255).astype(np.uint8),m,valid

def grad(a):
    dy,dx=np.gradient(a.astype(float))
    return dy,dx

def rendered(depth):
    """Public candidate-only illustrative RGB, fixed material and light.
    This is a simple depth-gradient renderer, not CPU3D production output."""
    d=depth.astype(float);hit=d>0;dy,dx=grad(d)
    light=(1+.42*dx+.56*dy)/np.sqrt(1+dx*dx+dy*dy)
    shade=151+58*light
    rgb=np.stack([shade+9,shade,shade-12],axis=-1)
    return np.where(hit[:,:,None],np.clip(np.rint(rgb),0,255),np.array([230,233,235])).astype(np.uint8)

def candidate_scores(depth):
    f=depth>0;d=depth.astype(float)
    local=(ndi.maximum_filter(d,size=9)-d)*f
    gy,gx=grad(d);g=np.hypot(gy,gx)*f
    # Recess/edge scores are candidate geometry cues, not evidence.
    return 2*local+g+0.01*f, (g>=3)&f

def world(a,v):
    return a[pixel_indices(v)]
def screen(a,v):
    out=np.empty_like(a);out[pixel_indices(v)]=a;return out

def compare_view(depth,raw_rgb,raw_mask,anchors):
    pred=rendered(depth);fg=depth>0;r=registration(anchors);ref,m,valid=warp(raw_rgb,raw_mask,r)
    sourcefg=m==255;known=(m!=128)&valid
    raw=np.max(np.abs(raw_rgb.astype(float)-pred),axis=2)>=THRESHOLDS['raw_rgb']
    raw&=(raw_mask==255)|fg
    delta=ref.astype(float)-pred.astype(float)
    aligned=np.max(np.abs(delta),axis=2)>=THRESHOLDS['raw_rgb']
    aligned&=known&(sourcefg|fg)
    missing=known&sourcefg&~fg;extra=known&~sourcefg&fg
    decisive=missing|extra
    if r['tolerance']:
        # A resampled boundary only within one pixel of the other outline is uncertain.
        decisive=(missing&(ndi.distance_transform_edt(~fg)>1))|(extra&(ndi.distance_transform_edt(~sourcefg)>1))
        decisive&=ndi.binary_erosion(known,structure=np.ones((3,3),bool))
    uncertain=(missing|extra)&~decisive
    inside=ndi.binary_erosion(known&sourcefg&fg,structure=np.ones((3,3),bool))
    if inside.any():offset=np.median(delta[inside],axis=0)
    else:offset=np.zeros(3)
    residual=delta-offset;lum=residual.mean(2);chrom=np.max(np.abs(residual-lum[:,:,None]),axis=2)
    ly,lx=grad(lum);contrast=np.hypot(ly,lx)
    appearance=inside&(np.max(np.abs(residual),axis=2)>=THRESHOLDS['luma'])
    chroma=inside&(chrom>THRESHOLDS['chroma'])
    shape=inside&~chroma&(((np.abs(lum)>=THRESHOLDS['luma'])&(contrast>=THRESHOLDS['gradient']))|(contrast>=THRESHOLDS['gradient_strong']))
    score,jump=candidate_scores(depth)
    flags=dict(raw_rgb=raw,aligned_rgb=aligned,outline=decisive,shape_hint=shape,triage=decisive|shape,
       appearance=appearance,chroma=chroma,candidate_jump=jump,conflict=np.zeros_like(fg),unavailable=~known,edge_uncertain=uncertain)
    summary=dict(registration=r,global_rgb_offset=offset.tolist(),common_interior=int(inside.sum()),
         photometric_warning=bool(inside.any() and (aligned&inside).sum()/inside.sum()>.25))
    return flags,summary,ref,m,score

def inspect_pair(candidate,views):
    require(candidate.shape==(N,)*3 and candidate.dtype==bool and candidate.any(),'Invalid candidate')
    keys=sorted(views);require(len(keys)==2 and keys[0][0]==keys[1][0] and set(keys)=={keys[0][0]+'+',keys[0][0]+'-'} and all(k in AXES for k in keys),'Opposite calibrated cameras required')
    results={}
    for view in keys:
        raw,mask,anchors=views[view]
        d=project(candidate,view)
        flags,summary,ref,m,score=compare_view(d,raw,mask,anchors)
        results[view]=dict(flags=flags,summary=summary,aligned_rgb=ref,aligned_mask=m,
            prediction_rgb=rendered(d),prediction_mask=(d>0).astype(np.uint8)*255,candidate_priority=score)
    a,b=keys;m1=world(results[a]['aligned_mask'],a);m2=world(results[b]['aligned_mask'],b)
    conflict=(m1!=128)&(m2!=128)&(m1!=m2)
    for v in keys:
        row=results[v];f=row['flags'];c=screen(conflict,v);f['conflict']=c
        for k in ('outline','shape_hint','triage','appearance','chroma'):f[k]&=~c
        f['triage']=f['outline']|f['shape_hint']
        # Same 4/16 requested pixel quotas from full FOV. Unregistered source
        # contributes no hint; candidate-only priority remains a fallback.
        base=row.pop('candidate_priority');hint=base+150*f['outline']+75*f['shape_hint']
        allowed=np.ones((N,N),bool)
        row['requests']={p:{str(q):rank_pixels(s,allowed,q)[0] for q in QUOTAS} for p,s in [('candidate',base),('visual',hint)]}
        row['summary']['pixels']={k:int(f[k].sum()) for k in NAMES}
        row['summary']['authorizes_edits']=False
    return results,int(conflict.sum())

def load_case(path):
    path=Path(path);doc=read(path/'reference.json')
    require(type(doc) is dict and set(doc)=={'version','cameras'} and doc['version']==1 and type(doc['cameras']) is dict,'Invalid reference document')
    candidate=grid(path/'candidate.npy');views={}
    for v,row in doc['cameras'].items():
        require(v in AXES and type(row) is dict and set(row)=={'calibration','anchors'} and row['calibration']==calibration(v),'Invalid view calibration')
        with Image.open(path/f'{v}-rgb.png') as im:
            require(im.mode=='RGB' and im.size==(N,N),'Bad RGB');rgb=np.array(im)
        with Image.open(path/f'{v}-mask.png') as im:
            require(im.mode=='L' and im.size==(N,N),'Bad mask');mask=np.array(im)
        require(np.isin(mask,[0,128,255]).all(),'Bad mask labels')
        views[v]=(rgb,mask,row['anchors'])
    expected={'candidate.npy','reference.json'}|{f'{v}-{k}.png' for v in views for k in ('rgb','mask')}
    require({p.name for p in path.iterdir()}==expected and all(p.is_file() and not p.is_symlink() for p in path.iterdir()),'Unexpected public case contents')
    return candidate,views

def triangle_quality(vertices,faces):
    """Mesh-local aspect/degeneracy only; high quality does not imply correct shape."""
    v=np.asarray(vertices,float);f=np.asarray(faces)
    require(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all() and f.ndim==2 and f.shape[1]==3 and np.issubdtype(f.dtype,np.integer) and ((f>=0)&(f<len(v))).all(),'Invalid mesh')
    pts=v[f];ab=pts[:,1]-pts[:,0];ac=pts[:,2]-pts[:,0];bc=pts[:,2]-pts[:,1]
    area2=np.linalg.norm(np.cross(ab,ac),axis=1)
    den=(ab*ab).sum(1)+(ac*ac).sum(1)+(bc*bc).sum(1)
    quality=np.divide(2*np.sqrt(3)*area2,den,out=np.zeros_like(area2),where=den>0)
    return dict(quality=quality,sliver=quality<.1,degenerate=area2<=1e-12)

def mesh_demo():
    """Same square surface triangulated normally vs thin sliver; a shifted
    square changes location without altering triangle quality."""
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float);f=np.array([[0,1,2],[0,2,3]])
    vv=np.vstack([v,[.5,.001,0]]);ff=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    rows={}
    for name,verts,faces in [('normal',v,f),('same_surface_sliver',vv,ff),('shifted_surface',v+[0,0,1],f)]:
        x=triangle_quality(verts,faces)
        rows[name]=dict(quality=x['quality'].tolist(),slivers=int(x['sliver'].sum()),degenerate=int(x['degenerate'].sum()),triangles=len(faces))
    return rows
