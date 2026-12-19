"""Bounded paired-interface topology preview. Three competing hypotheses:
unchanged, blind pocket, through-opening. Explicit full-line clear vs unknown.
Synthetic range gate only; no application, arbitrary Boolean or target depth.
"""
import numpy as np
from negative_space_ns11 import sha,topology
from negative_space_ns12 import need,arr,frame,ids,disk,canonical,digest,cross2,EPS
from negative_space_ns13 import packed,clear_prism
from negative_space_ns17 import Source,link_audit
from negative_space_ns19 import transfer,MAX_SOURCE
from negative_space_ns18 import _append_glb

HYPOTHESES=('unchanged','pocket','through')
SCHEMA={'source_sha256','origin','basis','scale','upper_faces','lower_faces','normal_scope','protected_faces','floor_z','directions','families'}
MAX_PATCH=512;MAX_SCOPE=4096;MAX_ROWS=512
TOL=5*EPS;MARGIN=8*EPS

def contract(s,p):
    need(isinstance(p,dict) and set(p)==SCHEMA,'proposal schema')
    need(p['source_sha256']==s.source_sha256,'source pin')
    need(len(s.faces)<=MAX_SOURCE and len(s.positions)<=MAX_SOURCE,'dense source cap')
    need(len(s.parts)==1,'single primitive required')
    at=s.parts[0].attrs
    need('NORMAL' in at and at['NORMAL'].dtype==np.dtype('<f4') and at['NORMAL'].shape==(len(s.positions),3),'packed float32 NORMAL required')
    packed(s,'NORMAL')
    need(np.isfinite(at['NORMAL']).all(),'nonfinite source normals')
    need(all(k in ('POSITION','NORMAL') or k.startswith(('TEXCOORD_','COLOR_')) for k in at),'tangent/custom transfer unsupported')
    need(not any('normalTexture' in m for m in s.document.get('materials',[])),'normal map transfer unsupported')
    need(all(a.dtype.kind=='f' or (a.dtype.kind=='u' and s.document['accessors'][s.parts[0].accessor_ids[k]].get('normalized')) for k,a in at.items()),'attribute encoding')
    idx=Source(s);need(idx.valid,'invalid source indexed topology')
    o,b=frame(p);scale=p['scale'];floor=p['floor_z']
    need(type(scale) in (int,float) and np.isfinite(scale) and 1e-8<=scale<=1e5,'scale bounds')
    need(type(floor) in (int,float) and np.isfinite(floor),'floor bounds')
    q=(s.positions-o)@b/scale;need(np.isfinite(q).all() and abs(q).max()<1e5,'frame bounds')
    up=np.sort(ids(p['upper_faces'],len(s.faces),'upper faces'));dn=np.sort(ids(p['lower_faces'],len(s.faces),'lower faces'))
    scope=ids(p['normal_scope'],len(s.faces),'normal scope');protected=ids(p['protected_faces'],len(s.faces),'protected faces')
    need(1<=len(up)<=MAX_PATCH and 1<=len(dn)<=MAX_PATCH and len(scope)<=MAX_SCOPE,'patch or normal scope budget')
    touched=np.union1d(up,dn);need(len(touched)==len(up)+len(dn),'overlapping interface patches')
    need(np.isin(touched,scope).all() and not np.isin(touched,protected).any(),'protected or unscoped interface faces')
    u,ul,_,poly,dv,ln=disk(q,s.faces,up)
    # Lower disk has the reverse winding in the same physical frame.
    l,ll,*_=disk(q*np.array([1.,-1.,-1.]),s.faces,dn)
    need(not np.intersect1d(u,l).size,'overlapping interface vertices')
    need(len(ul)==len(ll),'unmatched interface count')
    dxy=np.linalg.norm(q[ul,None,:2]-q[ll][None,:,:2],axis=2)
    j=np.argmin(dxy,axis=1);need(len(np.unique(j))==len(ll) and (dxy[np.arange(len(ul)),j]<EPS/8).all(),'unmatched projected interface')
    lower=ll[j]
    need(np.all((np.roll(j,-1)-j)%len(ll)==len(ll)-1),'unmatched cyclic interface winding')
    need(np.max(np.ptp(poly,axis=0))<=4. and q[u,2].max()-q[l,2].min()<=2.0,'bounded opening extent')
    need(q[l,2].max()+MARGIN<floor<q[u,2].min()-MARGIN,'floor not strictly between separated interfaces')
    for i,neigh in zip(np.r_[u,l],idx.tree.query_ball_point(s.positions[np.r_[u,l]],scale*EPS)):
        need(all(j==i for j in neigh),'coincident or near-coincident seam')
    clear=clear_prism(q,s.faces,touched,np.r_[u,l],np.r_[ul,lower],poly,dv,ln,q)
    dirs=arr(p['directions'],(2,3),'two directions');local=dirs@b
    need(np.allclose(np.linalg.norm(dirs,axis=1),1,rtol=0,atol=1e-9) and abs(dirs[0]@dirs[1])<.95 and (local[:,2]>.5).all(),'independent nonopposite directions')
    fam=p['families'];need(isinstance(fam,list) and len(fam)==2 and all(isinstance(x,str) and 0<len(x)<=80 for x in fam) and len(set(fam))==2,'distinct declared lineages')
    return dict(idx=idx,q=q,o=o,b=b,scale=scale,up=up,dn=dn,scope=scope,protected=protected,used=u,lower_used=l,ul=ul,ll=lower,poly=poly,dv=dv,ln=ln,clear=clear,dirs=local)

def build_one(s,p,c,mode):
    need(mode in ('pocket','through'),'candidate mode')
    q=c['q'];nv=len(q);up=c['up'];dn=c['dn'];ul=c['ul'];ll=c['ll'];at=s.parts[0].attrs
    removed=up if mode=='pocket' else np.union1d(up,dn)
    kept=np.setdiff1d(np.arange(len(s.faces)),removed)
    if mode=='pocket':
        old=c['used'];new=np.arange(nv,nv+len(old));floor=q[old].copy();floor[:,2]=p['floor_z']
        world=(floor*c['scale']@c['b'].T+c['o']).astype('<f4')
        actual=(world.astype(float)-c['o'])@c['b']/c['scale']
        need(np.max(abs(actual-floor))<EPS/8,'floor float32 drift')
        attrs={k:np.concatenate([v,world if k=='POSITION' else v[old].copy()]) for k,v in at.items()}
        bot=new[np.searchsorted(old,ul)];cap=new[np.searchsorted(old,s.faces[up])]
        qq=np.r_[q,actual];new_records=[dict(index=int(i),source_vertex=int(j)) for i,j in zip(new,old)]
    else:
        attrs={k:v.copy() for k,v in at.items()};bot=ll;cap=np.empty((0,3),np.int64);qq=q.copy();new_records=[]
    walls=[]
    for u,v,a,b in zip(ul,np.roll(ul,-1),bot,np.roll(bot,-1)):
        walls.extend(((u,v,b),(u,b,a)))
    walls=np.asarray(walls,np.int64);f=np.r_[s.faces[kept],walls,cap];v=attrs['POSITION'].astype(float)
    audit=topology(v,f);need(not any(audit[k] for k in ('boundary','nonmanifold','winding','degenerate','duplicate')),'invalid stitched topology')
    need(link_audit(f,len(v))==0,'stitched vertex links')
    before=c['idx'].audit;delta=0 if mode=='pocket' else -2
    need(audit['components']==before['components'] and audit['euler']==before['euler']+delta,'unexpected topology intent')
    need(np.array_equal(f[:len(kept)],s.faces[kept]),'retained face identity')
    # Rim normals may change only inside the explicit normal-support scope.
    # Unlike NS19 outer trim loop, a newly exposed rim is intentionally curved
    # in shading; complete incidence (including adjacent retained faces) required.
    na=transfer(s,c['idx'],c['scope'],c['protected'],removed,np.array([],int),v,f,attrs)
    need(all(np.array_equal(a[:nv],at[k]) for k,a in attrs.items() if k!='NORMAL'),'original nonnormal vertex prefix')
    cert=dict(mode=mode,source_sha256=s.source_sha256,proposal_sha256=digest(p),retained_faces=kept.tolist(),removed_faces=removed.tolist(),
              upper_loop=ul.tolist(),paired_lower_loop=ll.tolist(),wall_lower_loop=bot.tolist(),wall_face_start=len(kept),wall_count=len(walls),
              floor_count=len(cap),new_vertices=new_records,audit_before=before,audit_after=audit,euler_delta=delta,
              clearance_candidates=c['clear'],normal_audit=na,authorized=False)
    raw=_append_glb(s,attrs,f,dict(source_sha256=s.source_sha256,proposal_sha256=digest(p),certificate_sha256=digest(cert),authorized=False),'ns20_preview')
    return dict(raw=raw,cert=cert,v=v,q=qq,f=f)

def build(s,p):
    c=contract(s,p)
    return c,{mode:build_one(s,p,c,mode) for mode in ('pocket','through')}

class TriRay:
    """Tri-state full-line test. A degenerate/grazing projection or near-edge
    intersection is UNAVAILABLE, not a successfully observed clear line.
    Both opposite rays share the same intersection set and lineage."""
    def __init__(self,q,f,d):
        self.f=f;self.d=d;self.u=np.cross(d,np.eye(3)[np.argmin(abs(d))]);self.u/=np.linalg.norm(self.u);self.w=np.cross(d,self.u)
        self.xy=np.c_[q@self.u,q@self.w];self.z=q@d
        t=self.xy[f];self.lo=t.min(1)-EPS;self.hi=t.max(1)+EPS
    def cast(self,pt):
        xy=np.array([pt@self.u,pt@self.w]);ind=np.flatnonzero(((self.lo<=xy)&(self.hi>=xy)).all(1))
        empty=({'state':'clear','value':None},None)
        if not len(ind):return empty,empty
        fs=self.f[ind];t=self.xy[fs]-xy;e=t[:,1]-t[:,0];g=t[:,2]-t[:,0];det=cross2(e,g)
        # Near-parallel projected face anywhere near the ray is ambiguous.
        if (abs(det)<1e-12).any():
            na=({'state':'unavailable','value':None},None);return na,na
        a=cross2(-t[:,0],g)/det;b=cross2(e,-t[:,0])/det
        weights=np.c_[1-a-b,a,b]
        near=(weights>=-1e-8).all(1)
        if (near&(weights.min(1)<1e-8)).any():
            na=({'state':'unavailable','value':None},None);return na,na
        use=np.flatnonzero(near)
        if not len(use):return empty,empty
        z=(self.z[fs]*weights).sum(1)-pt@self.d
        hi=use[np.argmax(z[use])];lo=use[np.argmin(z[use])]
        return ({'state':'hit','value':float(z[hi])},int(ind[hi])),({'state':'hit','value':float(-z[lo])},int(ind[lo]))

def role(result,m):
    state,face=result
    if state['state']!='hit':return state['state']
    if m is None:return 'source'
    c=m['cert'];first=c['wall_face_start'];end=first+c['wall_count']
    return 'retained' if face<first else 'wall' if face<end else 'floor'

def distinct(a,b):
    return a['state']!=b['state'] or (a['state']=='hit' and abs(a['value']-b['value'])>4*TOL)

def request(s,p,model=None,*,scan_z=None):
    c,models=build(s,p) if model is None else model
    poly=c['poly'];lo=poly.min(0);hi=poly.max(0);mid=(c['q'][c['used'],2].min()+c['q'][c['lower_used'],2].max())/2
    if scan_z is not None:
        need(type(scan_z) in (int,float) and np.isfinite(scan_z) and c['q'][c['lower_used'],2].max()+MARGIN<scan_z<c['q'][c['used'],2].min()-MARGIN,'scan slice bounds')
        mid=scan_z
    # Fixed candidate-neutral 9x9 scan across footprint, non-lattice offsets.
    # Additional side-wall coverage is required instead of presuming darkness.
    xs=(.013,.057,.18,.32,.47,.64,.80,.943,.987);ys=(.017,.061,.19,.34,.51,.66,.82,.939,.983)
    pts=[np.r_[lo+(hi-lo)*[x,y],mid] for x in xs for y in ys]
    rows=[];coverage=[]
    for k,d in enumerate(c['dirs']):
        scanners={h:TriRay(c['q'] if h=='unchanged' else models[h]['q'],s.faces if h=='unchanged' else models[h]['f'],d) for h in HYPOTHESES}
        fam=p['families'][k];local=[]
        for j,pt in enumerate(pts):
            results={h:scan.cast(pt) for h,scan in scanners.items()}
            if any(z[0]['state']=='unavailable' for rs in results.values() for z in rs):continue
            for side,sgn in enumerate((1,-1)):
                pred={h:rs[side][0] for h,rs in results.items()}
                roles={h:role(rs[side],models.get(h)) for h,rs in results.items()}
                local.append(dict(index=len(rows)+len(local),line=j,family=fam,side='upper' if side==0 else 'lower',point=(pt*c['scale']@c['b'].T+c['o']).tolist(),direction=(sgn*d@c['b'].T).tolist(),predictions=pred,roles=roles))
        clear=sum(r['side']=='upper' and r['roles']['through']=='clear' and r['roles']['pocket']=='floor' and r['roles']['unchanged']=='source' for r in local)
        upper_w=sum(r['side']=='upper' and r['roles']['through']=='wall' for r in local)
        lower_w=sum(r['side']=='lower' and r['roles']['through']=='wall' for r in local)
        pocket_w=sum(r['side']=='upper' and r['roles']['pocket']=='wall' for r in local)
        need(clear>=2 and upper_w>=1 and lower_w>=1 and pocket_w>=1,'insufficient clear/floor/wall evidence geometry')
        for i,h in enumerate(HYPOTHESES):
            for g in HYPOTHESES[i+1:]:need(any(distinct(r['predictions'][h],r['predictions'][g]) for r in local),'indistinguishable hypotheses')
        coverage.append(dict(family=fam,clear_vs_floor_lines=clear,through_upper_wall_rows=upper_w,through_lower_wall_rows=lower_w,pocket_upper_wall_rows=pocket_w,rows=len(local)))
        rows.extend(local)
    need(len(rows)<=MAX_ROWS,'range budget')
    return dict(schema='ns20-request-v1',source_sha256=s.source_sha256,proposal_sha256=digest(p),
        candidates={h:dict(candidate_sha256=sha(m['raw']),certificate_sha256=digest(m['cert'])) for h,m in models.items()},coverage=coverage,rows=rows,authorized=False)

def preview(s,p,q,res,expected_q,expected_res,*,scan_z=None):
    need(digest(q)==expected_q and digest(res)==expected_res,'external range pins')
    model=build(s,p);need(request(s,p,model,scan_z=scan_z)==q,'request replay');_,models=model
    need(isinstance(res,dict) and set(res)=={'schema','request_sha256','rows'} and res['schema']=='ns20-response-v1' and res['request_sha256']==expected_q,'range response binding')
    need(isinstance(res['rows'],list) and len(res['rows'])==len(q['rows']),'range inventory')
    fits={fam:{h:[] for h in HYPOTHESES} for fam in p['families']};missing=[]
    for a,r in zip(q['rows'],res['rows']):
        need(isinstance(r,dict) and set(r)=={'index','family','state','value','uncertainty'} and r['index']==a['index'] and r['family']==a['family'],'range row identity')
        state=r['state'];value=r['value'];u=r['uncertainty'];need(state in ('hit','clear','unavailable'),'range state')
        if state=='hit':need(type(value) in (int,float) and np.isfinite(value) and type(u) in (int,float) and np.isfinite(u) and 0<=u<=TOL,'range/uncertainty')
        else:need(value is None and u is None,'clear or unavailable requires null range and uncertainty')
        if state=='unavailable':missing.append(a['index'])
        for h,pr in a['predictions'].items():
            ok=state==pr['state'] and (state=='clear' or state=='hit' and abs(value-pr['value'])+u<=TOL)
            if not ok:fits[a['family']][h].append(a['index'])
    common=[h for h in HYPOTHESES if all(not fits[fam][h] for fam in p['families'])]
    # An unavailable row cannot be interpreted as no surface. Each declared
    # family must independently distinguish the winning hypothesis.
    winners={fam:[h for h in HYPOTHESES if not fits[fam][h]] for fam in p['families']}
    selected=common[0] if len(common)==1 and not missing and all(v==common for v in winners.values()) else None
    raw=models[selected]['raw'] if selected in models else None
    cert=models[selected]['cert'] if selected in models else None
    status='unapproved_preview' if raw else 'no_edit_supported' if selected=='unchanged' else 'overlay_only'
    rec=dict(schema='ns20-preview-v1',source_sha256=s.source_sha256,proposal_sha256=digest(p),request_sha256=expected_q,response_sha256=expected_res,
             status=status,selected=selected,certificate=cert,candidate_sha256=sha(raw) if raw else None,missing=missing,mismatches=fits,family_winners=winners,authorized=False,physical_evidence=False)
    return rec|dict(sha256=digest(rec)),raw

def verify(s,p,q,res,qpin,rpin,receipt,candidate,expected):
    need(receipt.get('sha256')==expected,'receipt pin')
    r,raw=preview(s,p,q,res,qpin,rpin)
    need(canonical(r)==canonical(receipt) and raw==candidate,'preview replay mismatch')
    return s.raw
