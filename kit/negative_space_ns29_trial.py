"""Procedural orthographic planar scene benchmark. No character assets."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from negative_space_ns29 import Evidence,classify,proposal,LUMA,PERSIST_DARK,PERSIST_BRIGHT,SILHOUETTE,DECISION_NAMES

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def camera(yaw,pitch,size,scale):
    a,b=np.deg2rad([yaw,pitch]);d=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
    right=np.array([np.cos(a),0,-np.sin(a)]);up=np.cross(d,right)
    xx,yy=np.meshgrid((np.arange(size)+.5-size/2)/scale,(size/2-np.arange(size)-.5)/scale)
    origins=xx[...,None]*right+yy[...,None]*up
    return d,right,up,origins
def hit(cam,z):
    d,_,_,o=cam;t=(z-o[...,2])/d[2];return o+t[...,None]*d,t

def scene(seed,rep):
    rng=np.random.default_rng(np.random.SeedSequence([seed,rep]))
    return dict(center=float(rng.uniform(-.12,.12)),curve=float(rng.uniform(.06,.095)),
                phase=float(rng.uniform(-1,1)),half=float(rng.uniform(.035,.043)),
                base=np.array([rng.integers(166,186),rng.integers(173,193),rng.integers(179,199)],np.uint8),
                dark=np.array([45,50,58],np.uint8),bright=np.array([248,249,250],np.uint8))
def line_x(y,s,shift=0):
    return s['center']+s['curve']*np.sin(5*y+s['phase'])+shift
def line_color(x,y,s,shift=0,bright=False):
    distance=np.abs(x-line_x(y,s,shift))
    alpha=np.clip((s['half']+.008-distance)/.016,0,1)
    color=s['bright'] if bright else s['dark']
    return np.rint(s['base']+(color.astype(float)-s['base'])*alpha[...,None]).astype(np.uint8)
def surface_color(x,y,s,kind,view,light,novel=False,intrinsic=False):
    flat=np.broadcast_to(s['base'],(*x.shape,3)).copy()
    if kind in ('painted_line','occluded_paint','registration_shift'):return line_color(x,y,s)
    if kind=='persistent_bright':return line_color(x,y,s,bright=True)
    if intrinsic:return flat
    if kind=='moving_shadow':return line_color(x,y,s,shift=[-.22,.10,.25,-.31,.17,.32][light])
    if kind=='view_highlight':return line_color(x,y,s,shift=.0055*view[0],bright=True)
    if kind=='static_shadow_twin':return line_color(x,y,s,shift=0 if not novel else [.25,-.27,.31][light-3])
    if kind=='opposite_polarity':return line_color(x,y,s,bright=light%2==1)
    return flat

def render(cfg,s,kind,view,*,target=False,novel=False,edit=None):
    yaw,pitch,light=view;cam=camera(yaw,pitch,cfg['image_size'],cfg['world_scale'])
    p,depth=hit(cam,0.);x,y=p[...,0],p[...,1]; panel=(np.abs(x)<=.83)&(np.abs(y)<=.59)
    if target and kind=='open_gap':panel &= np.abs(x-line_x(y,s))>s['half']+.008
    z=np.where(panel,depth,np.nan);part=np.where(panel,1,0).astype(np.uint8)
    rgb=np.empty((*panel.shape,3),np.uint8);rgb[:]=[230,235,240]
    c=surface_color(x,y,s,kind,view,light,novel) if target else np.broadcast_to(s['base'],rgb.shape).copy()
    if edit is not None:
        pts,cols=edit
        if len(pts):
            dist,i=cKDTree(pts).query(np.column_stack([x.ravel(),y.ravel()]),distance_upper_bound=.028)
            ok=np.isfinite(dist);flat=c.reshape(-1,3);flat[ok]=cols[i[ok]]
    rgb[panel]=c[panel]
    if kind=='occluded_paint':
        q,d2=hit(cam,.27);occ=(np.abs(q[...,0]-s['center'])<.16)&(q[...,1]>-.38)&(q[...,1]<.10)
        rgb[occ]=[112,119,130];z[occ]=d2[occ];part[occ]=2
    fg=part>0
    if target and kind=='registration_shift' and not novel:
        # Simulated calibration error. The estimator is not given the shift.
        dx,dy=[(-7,2),(0,0),(7,-3),(4,4),(-5,-2),(0,0),(0,0)][cfg['fit_views'].index(view)]
        rgb=np.roll(rgb,(dy,dx),axis=(0,1));fg=np.roll(fg,(dy,dx),axis=(0,1))
        if dy>0:fg[:dy]=False
        if dy<0:fg[dy:]=False
        if dx>0:fg[:,:dx]=False
        if dx<0:fg[:,dx:]=False
        rgb[~fg]=[230,235,240]
    return rgb,fg,z,part,p,cam

def anchors(cfg):
    # Fixed regular source-surface lattice, unrelated to the hidden line.
    st=cfg['anchor_step'];x,y=np.meshgrid(np.arange(-.65,.6501,st),np.arange(-.48,.4801,st))
    return np.column_stack([x.ravel(),y.ravel()])
def samples(cfg,s,kind,view,pts):
    ref,fg,*_=render(cfg,s,kind,view,target=True)
    src,_,z,part,_,cam=render(cfg,s,kind,view)
    d,right,up,_=cam;offset=cfg['flank_distance'];K=len(cfg['registration_offsets_px'])
    xyz=np.zeros((len(pts),3,3));xyz[:,:,:2]=pts[:,None,:];xyz[:,:,0]+=np.array([-offset,0,offset])
    x=(xyz@right)*cfg['world_scale']+cfg['image_size']/2-.5
    y=cfg['image_size']/2-.5-(xyz@up)*cfg['world_scale'];depth=xyz@d
    xi=np.rint(x).astype(int);yi=np.rint(y).astype(int)
    colors=[];vis=[];available=[];fgs=[]
    # Source visibility is evaluated at the nominal projected ray. Perturb only
    # reference sampling, representing bounded calibration uncertainty.
    nominal=(xi>=0)&(xi<cfg['image_size'])&(yi>=0)&(yi<cfg['image_size']);nx=np.clip(xi,0,cfg['image_size']-1);ny=np.clip(yi,0,cfg['image_size']-1)
    visible=nominal&(part[ny,nx]==1)&(np.abs(z[ny,nx]-depth)<=cfg['depth_tolerance'])
    for dx,dy in cfg['registration_offsets_px']:
        xx=xi+dx;yy=yi+dy;ok=(xx>=0)&(xx<cfg['image_size'])&(yy>=0)&(yy<cfg['image_size'])
        xx=np.clip(xx,0,cfg['image_size']-1);yy=np.clip(yy,0,cfg['image_size']-1)
        colors.append(ref[yy,xx]);vis.append(visible);available.append(ok);fgs.append(fg[yy,xx])
    return np.stack(colors,1),np.stack(vis,1),np.stack(available,1),np.stack(fgs,1),d

def build(cfg,out,seed,reps):
    out.mkdir(parents=True,exist_ok=False);pts=anchors(cfg);keys=[];all_cases=[(r,k) for r in range(reps) for k in cfg['test_cases']]
    np.random.default_rng(seed+1).shuffle(all_cases)
    for i,(rep,kind) in enumerate(all_cases):
        name=f'case-{i:03d}';s=scene(seed,rep)
        rows=[samples(cfg,s,kind,v,pts) for v in cfg['fit_views']]
        rgb,visible,available,fg,directions=[np.stack(x) for x in zip(*rows)]
        np.savez_compressed(out/f'{name}.npz',rgb=rgb,visible=visible,available=available,foreground=fg,directions=directions,lights=np.asarray([v[2] for v in cfg['fit_views']]),anchors=pts,source_rgb=np.tile(s['base'],(len(pts),1)))
        keys.append(dict(id=name,rep=rep,kind=kind))
    return keys

def predict(cfg,inp,out):
    out.mkdir(parents=True,exist_ok=False);summary={}
    for f in sorted(inp.glob('case-*.npz')):
        with np.load(f,allow_pickle=False) as a:
            e=Evidence(a['rgb'],a['visible'],a['available'],a['foreground'])
            r=classify(e,a['directions'],a['lights'].tolist(),minimum_contrast=cfg['min_abs_contrast'],quiet=cfg['quiet_abs_contrast'],min_axes=cfg['min_distinct_axes'],min_lights=cfg['min_light_states'],axis_tolerance_deg=cfg['axis_tolerance_deg'])
            new=proposal(e,r,a['source_rgb'])
            # Naive arm: first strong, fully visible signed contrast sample,
            # ignoring contradictory views, light groups, and perturbations.
            y=e.rgb@LUMA;left=y[...,0]-y[...,1];right=y[...,2]-y[...,1]
            valid=(e.visible&e.available&e.foreground).all(-1)
            q=cfg['min_abs_contrast'];line=valid&(((left>=q)&(right>=q))|((left<=-q)&(right<=-q)))
            naive=a['source_rgb'].copy()
            for j in np.flatnonzero(line.any((0,2))):
                v,k=np.argwhere(line[:,j])[0];naive[j]=e.rgb[v,j,k,1]
            np.savez_compressed(out/f.name,decision=r['decision'],axes=r['support_axes'],lights=r['support_lights'],background=r['background_samples'],any_contrast=r['any_contrast'],source=a['source_rgb'],preview=new,naive=naive,states=r['states'],axis_states=r['axis_states'])
            summary[f.stem]=dict(input_sha256=sha(f),prediction_sha256=sha(out/f.name),counts={DECISION_NAMES[k]:int((r['decision']==k).sum()) for k in DECISION_NAMES},groups=r['groups'],authorized=False)
    write(out/'freeze.json',summary)

def score(cfg,inp,pred,key,out,seed,board=None):
    freeze=json.loads((pred/'freeze.json').read_text());pts=anchors(cfg);rows=[]
    for item in key:
        name,rep,kind=item['id'],item['rep'],item['kind'];s=scene(seed,rep)
        assert sha(pred/f'{name}.npz')==freeze[name]['prediction_sha256'] and sha(inp/f'{name}.npz')==freeze[name]['input_sha256']
        with np.load(pred/f'{name}.npz',allow_pickle=False) as f:
            d=f['decision'];accepted=np.isin(d,[PERSIST_DARK,PERSIST_BRIGHT]);naive=(f['naive']!=f['source']).any(1)
            edits={'naive':(pts[naive],f['naive'][naive]),'gated':(pts[accepted],f['preview'][accepted])}
            nbg=int(f['background'].sum());sil=int((d==SILHOUETTE).sum());counts=freeze[name]['counts']
        # Ground-truth intrinsic painted region, NOT supplied to predict.
        true_line=(np.abs(pts[:,0]-line_x(pts[:,1],s))<=s['half']+.008) if kind in ('painted_line','occluded_paint','registration_shift','persistent_bright') else np.zeros(len(pts),bool)
        result={label:{'rgb_sum':0.,'intrinsic_sum':0.,'line_rgb_sum':0.,'pixels':0,'line_pixels':0,'quiet_pixels':0,'quiet_rgb_sum':0.} for label in ('source','naive','gated')}
        for j,v in enumerate(cfg['novel_views']):
            target,tf,_,tp,p,_=render(cfg,s,kind,v,target=True,novel=True)
            original,fo,z,sp,_,_=render(cfg,s,kind,v)
            common=(tp==1)&(sp==1)
            intrinsic=surface_color(p[...,0],p[...,1],s,kind,v,v[2],novel=True,intrinsic=True)
            line_pix=common&(np.abs(target.astype(float)-s['base']).max(2)>22)
            quiet_pix=common&~line_pix
            for label in result:
                rr,ff,zz,pp,_,_=render(cfg,s,kind,v,edit=edits.get(label))
                assert np.array_equal(zz,z,equal_nan=True) and np.array_equal(ff,fo)
                err=np.abs(rr.astype(float)-target).mean(2);intr=np.abs(rr.astype(float)-intrinsic).mean(2)
                z1=result[label];z1['rgb_sum']+=float(err[common].sum());z1['intrinsic_sum']+=float(intr[common].sum());z1['line_rgb_sum']+=float(err[line_pix].sum());z1['quiet_rgb_sum']+=float(err[quiet_pix].sum());z1['pixels']+=int(common.sum());z1['line_pixels']+=int(line_pix.sum());z1['quiet_pixels']+=int(quiet_pix.sum())
                if board is not None and rep==0 and j==0:Image.fromarray(rr).save(board/f'{kind}-{label}.png')
            if board is not None and rep==0 and j==0:
                Image.fromarray(target).save(board/f'{kind}-reference.png')
        row=dict(id=name,rep=rep,kind=kind,anchors=len(pts),true_intrinsic_line=int(true_line.sum()),naive=int(naive.sum()),gated=int(accepted.sum()),naive_off_intrinsic=int((naive&~true_line).sum()),gated_off_intrinsic=int((accepted&~true_line).sum()),gated_true_intrinsic=int((accepted&true_line).sum()),background_witness_anchors=nbg,silhouette_consensus=sil,states=counts,novel=result,authorized=False)
        rows.append(row)
    summary={}
    for kind in cfg['test_cases']:
        rs=[r for r in rows if r['kind']==kind]
        counts={k:sum(r[k] for r in rs) for k in ('anchors','true_intrinsic_line','naive','gated','naive_off_intrinsic','gated_off_intrinsic','gated_true_intrinsic','background_witness_anchors','silhouette_consensus')}
        novel={}
        for label in ('source','naive','gated'):
            sums={k:sum(r['novel'][label][k] for r in rs) for k in rs[0]['novel'][label]}
            novel[label]={'rgb_mae':sums['rgb_sum']/sums['pixels'],'intrinsic_mae':sums['intrinsic_sum']/sums['pixels'],'line_rgb_mae':sums['line_rgb_sum']/sums['line_pixels'] if sums['line_pixels'] else None,'quiet_rgb_mae':sums['quiet_rgb_sum']/sums['quiet_pixels'] if sums['quiet_pixels'] else None,'pixels':sums['pixels']}
        summary[kind]={'counts':counts,'novel':novel}
    twins=[]
    for rep in sorted({r['rep'] for r in key}):
        names=[next(r['id'] for r in key if r['rep']==rep and r['kind']==k) for k in ('painted_line','static_shadow_twin')]
        with np.load(inp/f'{names[0]}.npz') as a,np.load(inp/f'{names[1]}.npz') as b:
            same=all(np.array_equal(a[k],b[k]) for k in a.files)
        with np.load(pred/f'{names[0]}.npz') as a,np.load(pred/f'{names[1]}.npz') as b:
            same_pred=all(np.array_equal(a[k],b[k]) for k in a.files)
        assert same and same_pred
        twins.append({'rep':rep,'fit_inputs_identical':same,'predictions_identical':same_pred})
    write(out,dict(schema='ns29-synthetic-v1',seed=seed,cases=len(rows),fit_views=len(cfg['fit_views']),novel_views=len(cfg['novel_views']),summary=summary,rows=rows,twins=twins,geometry_unchanged=True,authorized=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=['build','predict','score','all'],required=True);p.add_argument('--development',action='store_true');p.add_argument('--board',action='store_true');a=p.parse_args()
    c=json.loads(a.protocol.read_text());seed=c['development_seed'] if a.development else c['evaluation_seed'];reps=1 if a.development else c['evaluation_replicates'];r=a.root;r.mkdir(exist_ok=True,parents=True);inp=r/'inputs';pred=r/'predictions'
    if a.mode in ('build','all'):
        key=build(c,inp,seed,reps);write(r/'answer-key.json',key);write(r/'input-seal.json',{p.name:sha(p) for p in sorted(inp.glob('*.npz'))})
    if a.mode in ('predict','all'):
        seal=json.loads((r/'input-seal.json').read_text());assert all(sha(inp/n)==h for n,h in seal.items())
        predict(c,inp,pred);(r/'prediction.sha256').write_text(sha(pred/'freeze.json')+'\n')
    if a.mode in ('score','all'):
        assert sha(pred/'freeze.json')==(r/'prediction.sha256').read_text().strip()
        board=r/'images' if a.board else None
        if board:board.mkdir(exist_ok=True)
        score(c,inp,pred,json.loads((r/'answer-key.json').read_text()),r/'measurements.json',seed,board)
if __name__=='__main__':main()
