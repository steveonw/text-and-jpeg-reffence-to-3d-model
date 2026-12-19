"""NS.24: compose 2-3 independently replayed NS.22 previews, never apply.

Same source and calibrated packet/frame. Reject shared full interface halos,
protected faces and touching padded XY prism boxes. Rebuild subsets from the
original source, not from previously edited meshes. Two additional nonparallel
range families must distinguish the full combination from every proper subset.
All emitted meshes are unapproved synthetic previews.
"""
import itertools
import numpy as np
from negative_space_ns11 import sha,topology
from negative_space_ns12 import need,digest,ids,EPS
from negative_space_ns17 import Source,link_audit
from negative_space_ns19 import transfer
from negative_space_ns18 import _append_glb
from negative_space_ns20 import contract as local_contract,build_one,TriRay,TOL,distinct
from negative_space_ns21 import verify as verify_discovery
from negative_space_ns22 import plan,decide,seal,pinned

FAMILIES=['joint-D','joint-E']
MAX_COMPONENTS=3
MAX_ROWS=1000
# Bound aggregate subset geometry, independently of local NS.20 budgets.
MAX_SUBSET_FACES=2_500_000
MAX_SUBSET_VERTICES=2_500_000
SCHEMA={'scout','scout_response','plan','request','response','decision'}

def check_pair(x,y):
    need(not np.intersect1d(x['faces'],y['faces']).size,'shared interface faces')
    need(not np.intersect1d(x['verts'],y['verts']).size,'shared interface vertices')
    need(not np.intersect1d(x['halo'],y['halo']).size,'shared full normal halo')
    # Same replayed packet frame. Conservative disjoint boxes imply
    # disjoint convex vertical prisms, including ALL new walls and floors.
    need(np.any(x['hi']+8*EPS<y['lo']) or np.any(y['hi']+8*EPS<x['lo']),'swept prism boxes overlap or approach')

def check_items(s,p,a,b,g,d,dpin,journals,pins,protected):
    verify_discovery(s,p,a,b,g,d,dpin)
    need(isinstance(journals,list) and 2<=len(journals)<=MAX_COMPONENTS and isinstance(pins,list) and len(pins)==len(journals),'composition component budget')
    need(all(isinstance(x,str) for x in pins),'external local journal pin')
    need(len(set(pins))==len(pins),'duplicate local journal')
    need(len(s.faces)*(1<<len(journals))<=MAX_SUBSET_FACES and len(s.positions)*(1<<len(journals))<=MAX_SUBSET_VERTICES,'aggregate subset geometry budget')
    protect=np.union1d(ids(protected,len(s.faces),'composition protected faces'),ids(p['protected_faces'],len(s.faces),'packet protected faces'))
    parts=[];components=set()
    for j,pin in zip(journals,pins):
        need(isinstance(j,dict) and set(j)==SCHEMA and digest(j)==pin,'external local journal pin')
        sc,sr,pl,q,rs,r=[j[k] for k in ('scout','scout_response','plan','request','response','decision')]
        # Replay discovery-bound scout and hypothesis before trusting the range receipt.
        need(plan(s,p,a,b,g,d,dpin,sc,sc['sha256'],sr,digest(sr))==pl,'local plan replay')
        need(pl['component'] not in components,'duplicate discovered component');components.add(pl['component'])
        need(pl['proposal'] is not None and q is not None and rs is not None,'local evidence withheld')
        rr,raw=decide(s,pl,pl['sha256'],q,rs,digest(q),digest(rs))
        need(rr==r and raw is not None and r['status']=='unapproved_preview' and not r['authorized'],'local decision not verified preview')
        need(r['selected'] in ('pocket','through'),'local topology mode')
        prop=pl['proposal'];c=local_contract(s,prop);m=build_one(s,prop,c,r['selected'])
        need(m['raw']==raw and m['cert']==r['gate_receipt']['certificate'],'local byte replay mismatch')
        all_faces=np.union1d(c['up'],c['dn']);verts=np.unique(s.faces[all_faces])
        halo=np.flatnonzero(np.isin(s.faces,verts).any(1))
        need(np.isin(halo,c['scope']).all(),'incomplete full interface halo')
        need(not np.isin(halo,protect).any(),'composition protected halo')
        need(not set(prop['families']+[sc['lineage'],p['lineage']])&set(FAMILIES),'joint lineage alias')
        parts.append(dict(component=pl['component'],pin=pin,proposal=prop,mode=r['selected'],c=c,m=m,
                          faces=all_faces,halo=halo,verts=verts,lo=c['poly'].min(0),hi=c['poly'].max(0)))
    parts.sort(key=lambda x:x['component'])
    for x,y in itertools.combinations(parts,2):check_pair(x,y)
    return parts,protect

def assemble(s,parts,protect,mask,export=False,request_pin=None):
    at=s.parts[0].attrs;nv=len(s.positions)
    chosen=[x for i,x in enumerate(parts) if mask&(1<<i)]
    if not chosen:return dict(v=s.positions,f=s.faces,cert=None,raw=None)
    removed=np.sort(np.concatenate([np.array(x['m']['cert']['removed_faces'],int) for x in chosen]))
    kept=np.setdiff1d(np.arange(len(s.faces)),removed)
    attrs={k:[a.copy()] for k,a in at.items()};add=[];offset=nv;layout=[]
    for x in chosen:
        c=x['m']['cert'];local_f=x['m']['f'][c['wall_face_start']:].copy()
        local_f[local_f>=nv]+=offset-nv
        add.append(local_f)
        # Floor vertex correspondence is already validated by NS.20; copy
        # original nonnormal attributes and recompute combined normals below.
        old=np.asarray([r['source_vertex'] for r in c['new_vertices']],int)
        n=len(old)
        if n:
            for k,a in at.items():
                attrs[k].append(x['m']['v'][nv:].astype(a.dtype) if k=='POSITION' else a[old].copy())
        layout.append(dict(component=x['component'],mode=x['mode'],face_start=len(kept)+sum(len(z) for z in add[:-1]),
                           face_count=len(local_f),new_vertex_start=offset,new_vertex_count=n))
        offset+=n
    attrs={k:np.concatenate(a,axis=0) for k,a in attrs.items()}
    v=attrs['POSITION'].astype(float);f=np.r_[s.faces[kept],*add]
    audit=topology(v,f);idx=Source(s);before=idx.audit;delta=-2*sum(x['mode']=='through' for x in chosen)
    need(not any(audit[k] for k in ('boundary','nonmanifold','winding','degenerate','duplicate')) and link_audit(f,len(v))==0,'combined topology or vertex link')
    need(audit['euler']==before['euler']+delta and audit['components']==before['components'],'combined topology intent')
    need(np.array_equal(f[:len(kept)],s.faces[kept]),'combined retained faces')
    scope=np.unique(np.concatenate([x['halo'] for x in chosen]))
    na=transfer(s,idx,scope,protect,removed,np.array([],int),v,f,attrs)
    need(all(np.array_equal(a[:nv],at[k]) for k,a in attrs.items() if k!='NORMAL'),'original nonnormal prefix')
    expected=np.unique(np.concatenate([np.asarray(x['m']['cert']['normal_audit']['refreshed_original_vertices'],int) for x in chosen]))
    need(na['refreshed_original_vertices']==expected.tolist(),'combined normal change inventory')
    cert=dict(schema='ns24-combined-certificate-v1',source_sha256=s.source_sha256,selected_components=[x['component'] for x in chosen],
              local_journal_pins=[x['pin'] for x in chosen],removed_faces=removed.tolist(),retained_faces=kept.tolist(),
              layout=layout,normal_scope=scope.tolist(),protected_faces=protect.tolist(),
              normal_audit=na,audit_before=before,audit_after=audit,euler_delta=delta,authorized=False)
    raw=_append_glb(s,attrs,f,dict(source_sha256=s.source_sha256,request_sha256=request_pin,certificate_sha256=digest(cert),authorized=False),'ns24_preview') if export else None
    return dict(v=v,f=f,cert=cert,raw=raw)

def models(s,p,a,b,g,d,dpin,journals,pins,protected):
    parts,protect=check_items(s,p,a,b,g,d,dpin,journals,pins,protected)
    n=1<<len(parts)
    fmax=n*len(s.faces)+(n//2)*sum(max(0,len(x['m']['f'])-len(s.faces)) for x in parts)
    vmax=n*len(s.positions)+(n//2)*sum(len(x['m']['v'])-len(s.positions) for x in parts)
    need(fmax<=MAX_SUBSET_FACES and vmax<=MAX_SUBSET_VERTICES,'aggregate subset geometry budget')
    return parts,protect,{mask:assemble(s,parts,protect,mask) for mask in range(n)}

def request(s,p,a,b,g,d,dpin,journals,pins,protected):
    parts,protect,ms=models(s,p,a,b,g,d,dpin,journals,pins,protected)
    B=np.asarray(p['basis']);o=np.asarray(p['origin']);scale=p['scale']
    full=(1<<len(parts))-1;labels=[str(i) for i in ms];dirs=np.array([[.19,-.31,1.],[-.27,-.24,1.]])
    dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    # New rays: same samples for all subsets. Inside/outside rim and additional
    # cross-space grid. No target or response influences sample selection.
    pts=[]
    for x in parts:
        z=(x['c']['q'][x['c']['used'],2].min()+x['c']['q'][x['c']['lower_used'],2].max())/2
        for u,v in itertools.product((-.03,.09,.27,.51,.73,.91,1.03),repeat=2):
            pts.append((x['component'],np.r_[x['lo']+(x['hi']-x['lo'])*[u,v],z]))
    lo=np.min([x['lo'] for x in parts],axis=0);hi=np.max([x['hi'] for x in parts],axis=0)
    mid=float(np.mean([pt[2] for _,pt in pts]))
    for u,v in itertools.product((.11,.29,.53,.72,.89),repeat=2):pts.append((None,np.r_[lo+(hi-lo)*[u,v],mid]))
    rows=[];coverage=[]
    for family,dd in zip(FAMILIES,dirs):
        scanners={str(k):TriRay((m['v']-o)@B/scale,m['f'],dd) for k,m in ms.items()};local=[]
        for j,(component,pt) in enumerate(pts):
            obs={k:x.cast(pt) for k,x in scanners.items()}
            if any(z[0]['state']=='unavailable' for r in obs.values() for z in r):continue
            for idx,sgn in enumerate((1,-1)):
                pr={k:r[idx][0] for k,r in obs.items()}
                local.append(dict(index=len(rows)+len(local),family=family,line=j,component=component,
                                  point=(pt*scale@B.T+o).tolist(),direction=(sgn*dd@B.T).tolist(),predictions=pr))
        counts={k:sum(distinct(r['predictions'][str(full)],r['predictions'][k]) for r in local) for k in labels if k!=str(full)}
        need(all(v>=2 for v in counts.values()),'insufficient independent joint subset distinction')
        coverage.append(dict(family=family,rows=len(local),full_vs_proper_subset=counts));rows.extend(local)
    need(len(rows)<=MAX_ROWS,'joint range row budget')
    return dict(schema='ns24-joint-request-v1',source_sha256=s.source_sha256,packet_sha256=digest(p),discovery_sha256=dpin,
                local_journal_pins=[x['pin'] for x in parts],components=[x['component'] for x in parts],
                protected_faces=protect.tolist(),full_subset=str(full),subsets={str(k):m['cert'] and digest(m['cert']) for k,m in ms.items()},
                coverage=coverage,rows=rows,authorized=False)

def preview(s,p,a,b,g,d,dpin,journals,pins,protected,q,res,qpin,rpin):
    need(digest(q)==qpin and digest(res)==rpin,'external joint request or response pin')
    need(request(s,p,a,b,g,d,dpin,journals,pins,protected)==q,'joint request replay')
    need(isinstance(res,dict) and set(res)=={'schema','request_sha256','rows'} and res['schema']=='ns24-joint-response-v1' and res['request_sha256']==qpin,'joint response binding')
    need(isinstance(res['rows'],list) and len(res['rows'])==len(q['rows']),'joint response inventory')
    keys=list(q['subsets']);fits={fam:{k:[] for k in keys} for fam in FAMILIES};missing=[]
    for a0,r in zip(q['rows'],res['rows']):
        need(isinstance(r,dict) and set(r)=={'index','family','state','value','uncertainty'} and type(r['index'])is int and r['index']==a0['index'] and r['family']==a0['family'],'joint row identity')
        st,v,u=r['state'],r['value'],r['uncertainty'];need(st in ('hit','clear','unavailable'),'joint range state')
        if st=='hit':
            need(type(v) in (int,float) and np.isfinite(v) and type(u) in (int,float) and np.isfinite(u) and 0<=u<=TOL,'joint range bounds')
        else:need(v is None and u is None,'joint nonhit must be null')
        if st=='unavailable':missing.append(r['index'])
        for k,t in a0['predictions'].items():
            if not (st==t['state'] and (st=='clear' or st=='hit' and abs(v-t['value'])+u<=TOL)):fits[r['family']][k].append(r['index'])
    winners={fam:[k for k in keys if not v[k]] for fam,v in fits.items()}
    complete=not missing and all(v==[q['full_subset']] for v in winners.values())
    if complete:
        parts,protect=check_items(s,p,a,b,g,d,dpin,journals,pins,protected)
        model=assemble(s,parts,protect,int(q['full_subset']),True,qpin)
        raw,cert=model['raw'],model['cert']
        need(digest(cert)==q['subsets'][q['full_subset']],'combined certificate replay')
    else:raw=cert=None
    rec=seal(dict(schema='ns24-joint-decision-v1',source_sha256=s.source_sha256,request_sha256=qpin,response_sha256=rpin,
        local_journal_pins=q['local_journal_pins'],status='unapproved_combined_preview' if raw else 'overlay_only',
        selected_subset=q['full_subset'] if raw else None,missing=missing,family_winners=winners,mismatches=fits,certificate=cert,
        candidate_sha256=sha(raw) if raw else None,authorized=False,physical_evidence=False))
    return rec,raw

def verify(s,p,a,b,g,d,dpin,journals,pins,protected,q,res,qpin,rpin,receipt,expected,candidate):
    pinned(receipt,expected)
    r,raw=preview(s,p,a,b,g,d,dpin,journals,pins,protected,q,res,qpin,rpin)
    need(receipt==r and candidate==raw,'combined decision replay mismatch')
    return s.raw
