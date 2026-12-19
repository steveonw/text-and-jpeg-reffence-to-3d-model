"""Read-only optical diagnostics -> registered metric displacement -> NS.13 brush.

The returned GLB is at most an UNAPPROVED synthetic preview. Distinct declared
lineages are not proof of independence. Do not treat generated imagery as range.
"""
import numpy as np
from negative_space_ns12 import EPS,digest,need,frame,ids
from negative_space_ns13 import SceneIndex,request,preview,rollback,RayIndex
from negative_space_ns11 import sha
from negative_space_ns30 import classify, Gates as MaterialGates, DIFFUSE_CANDIDATE, CORROBORATED
from negative_space_ns31 import infer, Gates as NormalGates, rim_mask, SHAPE_NAMES, RANGE_NAMES, NORMAL_OK, NO_DEPTH, NONINTEGRABLE, RANGE_AGREES, unit

ROLES=('optical','metric','range_b','range_c','holdout')
def registry(meta):
    reg=meta.get('registry');need(isinstance(reg,dict) and set(reg)==set(ROLES),'missing acquisition roles')
    lines=[]
    for role in ROLES:
        r=reg[role];need(isinstance(r,dict) and r.get('verified') is True,'unverified acquisition')
        line=r.get('lineage');need(isinstance(line,str) and 0<len(line)<=80,'lineage')
        need(r.get('modality')==('calibrated_optical' if role=='optical' else 'simulated_range'),'range modality not eligible')
        lines.append(line)
    need(len(set(lines))==len(lines),'shared declared lineage')
    return reg

def holdout_request(meta,cfg):
    o,b=frame(meta);scale=meta['scale']
    ds=unit(cfg['holdout_directions']);rows=[]
    # Predeclared grid relative to measured source frame, irrespective of
    # candidate size/shape; distinct directions from NS.13 request.
    for x in np.linspace(-.69,.69,7):
        for y in np.linspace(-.67,.67,7):
            for d in ds:
                rows.append(dict(point=(np.array([x,y,0.])*scale@b.T+o).tolist(),direction=(d@b.T).tolist(),protected=False))
    for a in np.linspace(-.72,.72,5):
        for x,y in ((-.91,a),(.91,a),(a,-.91),(a,.91)):
            rows.append(dict(point=(np.array([x,y,0.])*scale@b.T+o).tolist(),direction=b[:,2].tolist(),protected=True))
    return dict(schema='ns32-holdout-request-v1',source_sha256=meta['source_sha256'],lineage=meta['registry']['holdout']['lineage'],scale=scale,rows=rows)

def prepare(index,meta,data,cfg):
    """Read packet only; never reads withheld model. Return sealed proposal/request or reason."""
    diag={};out=lambda status,reason:dict(status=status,reason=reason,diagnostics=diag,authorized=False)
    try:
        need(meta.get('source_sha256')==index.s.source_sha256,'source digest')
        o,b=frame(meta);scale=meta['scale'];need(type(scale) in (int,float) and np.isfinite(scale) and scale>0,'scale')
        n=cfg['patch_grid'];g_ids=ids(meta['grid_ids'],len(index.v),'grid vertex IDs').reshape(n,n)
        q=(index.v-o)@b/scale;xy=q[g_ids,:2];axis=(np.arange(n)-(n-1)/2)*cfg['spacing'];x,y=np.meshgrid(axis,axis)
        need(np.max(np.abs(xy-np.stack([x,y],axis=-1)))<EPS/4,'grid/model registration mismatch')
        patch=ids(meta['patch_faces'],len(index.f),'patch IDs')
        need(np.array_equal(np.unique(index.f[patch]),np.sort(g_ids.ravel())),'patch/grid correspondence')
        reg=registry(meta)
        light=data['lights'];rad=data['radiance'];valid=data['valid'];rz=data['metric_z'];rv=data['metric_valid']
        cert=data['certified'];need(cert.shape==() and cert.dtype==bool,'lighting certification')
        # The independent material reading is not used for geometry proposal magnitude.
        mg=MaterialGates(ambient=cfg['ambient'],diffuse=cfg['diffuse'])
        mat=classify((index.s.parts[0].attrs['NORMAL'][g_ids.ravel()]@b),data['source_albedo'].ravel(),light,rad.reshape(len(light),-1),valid.reshape(len(light),-1),data['material_witness'].ravel(),data['material_valid'].ravel(),bool(cert),mg)
        p=infer(light,rad,valid,cfg['spacing'],rz,rv,bool(cert),NormalGates(ambient=cfg['ambient'],diffuse=cfg['diffuse']))
        diag.update(normal_points=int((p['point_state']==NORMAL_OK).sum()),optical_shape=SHAPE_NAMES[int(p['shape'])],range_state=RANGE_NAMES[int(p['range_state'])],
                    material_candidates=int((mat['state']==DIFFUSE_CANDIDATE).sum()),material_corroborated=int((mat['witness_state']==CORROBORATED).sum()))
        if int(p['shape']) in (NO_DEPTH,NONINTEGRABLE):return out('overlay_only','optical_relief_unresolved')
        if not rv.all():return out('overlay_only','registered_range_incomplete')
        if int(p['range_state'])!=RANGE_AGREES:return out('overlay_only','relative_range_conflict_or_unavailable')
        # The same metric packet is not counted twice for independence.
        rim=rim_mask(n);src=q[g_ids,2];delta=rz-src
        if np.max(abs(delta[rim]))>cfg['rim_tolerance']:return out('overlay_only','absolute_rim_registration_conflict')
        opt=p['height']-(src-src[rim].mean());diag['max_optical_metric_disagreement']=float(np.max(abs(opt-delta)))
        if diag['max_optical_metric_disagreement']>cfg['optical_metric_tolerance']:return out('overlay_only','optical_metric_disagreement')
        chosen=abs(delta)>=cfg['min_displacement'];core=abs(delta)>=cfg['core_displacement']
        if not chosen.any():return out('no_geometry_change','no_metric_displacement')
        if not core.any() or np.max(abs(opt))<cfg['min_optical_signal'] or np.any(np.sign(opt[core])!=np.sign(delta[core])):return out('overlay_only','no_signed_optical_support')
        if np.any(chosen&rim):return out('overlay_only','rim_edit')
        # No range interpolation, guessed displacements or unconfirmed RGB changes.
        directions=unit(cfg['proposal_directions'])@b.T
        proposal=dict(source_sha256=index.s.source_sha256,origin=meta['origin'],basis=meta['basis'],scale=scale,patch_faces=meta['patch_faces'],
                      protected_faces=meta['protected_faces'],vertices=g_ids[chosen].tolist(),delta=delta[chosen].tolist(),max_displacement=cfg['max_displacement'],
                      brush_center=[0.,0.],brush_radius=cfg['brush_radius'],directions=directions.tolist(),families=[reg[k]['lineage'] for k in ('range_b','range_c')])
        qreq=request(index,proposal);hreq=holdout_request(meta,cfg)
        return out('requested','guarded_mesh_request')|dict(proposal=proposal,request=qreq,holdout_request=hreq)
    except (ValueError,KeyError,TypeError,IndexError,RuntimeError) as e:return out('overlay_only','guard: '+str(e))

def verify_holdout(index,raw,hreq,hrsp,cfg):
    """Compare frozen independent geometric ranges and protected rays."""
    need(hrsp.get('schema')=='ns32-holdout-response-v1' and hrsp.get('request_sha256')==digest(hreq) and hrsp.get('lineage')==hreq['lineage'],'holdout binding')
    vals=hrsp.get('values');need(isinstance(vals,list) and len(vals)==len(hreq['rows']),'holdout cardinality')
    from negative_space_ns11 import load
    from pathlib import Path
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as d:
        path=Path(d)/'preview.glb';path.write_bytes(raw);a=load(path)
    need(np.array_equal(index.f,a.faces),'candidate connectivity')
    old_cache={};new_cache={};bad=[];protected_bad=[];improved=0;maxerr=0.;scale=hreq['scale'];tol=cfg['holdout_tolerance']
    for i,(r,measured) in enumerate(zip(hreq['rows'],vals)):
        d=np.asarray(r['direction']);k=tuple(d);p=np.asarray(r['point'])
        if k not in old_cache:old_cache[k]=RayIndex(index.v,index.f,d);new_cache[k]=RayIndex(a.positions,a.faces,d)
        x=old_cache[k].hit(p);y=new_cache[k].hit(p)
        if x is None or y is None:bad.append(i);continue
        x/=scale;y/=scale
        if r['protected'] and abs(x-y)>tol:protected_bad.append(i)
        if type(measured) not in (int,float) or not np.isfinite(measured):bad.append(i);continue
        err=abs(y-measured);maxerr=max(maxerr,err)
        if err>tol:bad.append(i)
        if abs(x-measured)>tol and err<=tol:improved+=1
    return dict(samples=len(vals),protected_samples=sum(r['protected'] for r in hreq['rows']),failures=bad,protected_failures=protected_bad,improved=improved,max_error=maxerr,passed=not bad and not protected_bad and improved>0)

def stage(index,meta,data,cfg,plan,res,hrsp):
    need(prepare(index,meta,data,cfg)==plan,'proposal replay mismatch')
    if plan['status']!='requested':return dict(status=plan['status'],reason=plan['reason'],authorized=False,conditional=False,rollback_exact=True),None
    p,q,h=plan['proposal'],plan['request'],plan['holdout_request']
    receipt,raw=preview(index,p,q,res,digest(q),digest(res))
    rb=rollback(index,p,q,res,digest(q),digest(res),receipt,raw)
    need(rb==index.s.raw,'rollback bytes')
    if raw is None:return dict(status='overlay_only',reason='proposal_range_conflict',conditional=False,rollback_exact=True,authorized=False,brush_receipt=receipt),None
    hcheck=verify_holdout(index,raw,h,hrsp,cfg)
    status='unapproved_preview' if hcheck['passed'] else 'holdout_rejected'
    return dict(status=status,reason='synthetic_gates_only' if hcheck['passed'] else 'independent_holdout_failed',conditional=True,rollback_exact=True,authorized=False,brush_receipt=receipt,holdout=hcheck,candidate_sha256=sha(raw)),raw
