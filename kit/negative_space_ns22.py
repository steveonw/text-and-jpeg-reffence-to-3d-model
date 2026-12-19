"""NS.22: bind discovered interfaces to independent simulated range gates.
Scout depth is measured (or a control-only depth), never inferred from color.
No apply, real sensor, or authorization.
"""
import numpy as np
from negative_space_ns11 import sha
from negative_space_ns12 import need,digest,cross2,EPS
from negative_space_ns21 import verify as verify_discovery
from negative_space_ns20 import TriRay,request as gate_request,preview as gate_preview,TOL,MARGIN

SCOUT='axial-range';FAMILIES=['oblique-B','oblique-C']
def seal(r):return r|dict(sha256=digest(r))
def pinned(r,h):need(isinstance(r,dict) and r.get('sha256')==h and digest({k:v for k,v in r.items() if k!='sha256'})==h,'sealed record pin')

def make_scout(s,p,a,b,g,discovery,dpin,component):
    verify_discovery(s,p,a,b,g,discovery,dpin)
    need(type(component)is int,'component ID')
    rows=[c for c in discovery['components'] if c['index']==component]
    need(len(rows)==1 and rows[0]['status']=='paired_rim_candidate' and rows[0]['interface'] is not None,'no discovered interface')
    c=rows[0];z=c['interface'];poly=np.asarray(z['rim_xy']);lo=poly.min(0);hi=poly.max(0)
    B=np.asarray(p['basis']);o=np.asarray(p['origin']);scale=p['scale'];q=(s.positions-o)@B/scale
    zlo=z['source_lower_z'][1];zhi=z['source_upper_z'][0];mid=(zlo+zhi)/2
    d=np.array([0.,0.,1.]);scan=TriRay(q,s.faces,d)
    dv=np.roll(poly,-1,axis=0)-poly;ln=np.linalg.norm(dv,axis=1)
    # Candidate-neutral axial scan at deliberately asymmetric interior points.
    points=[];rr=[]
    for x in (.321,.467,.613,.731):
        for y in (.293,.419,.587,.699):
            xy=lo+(hi-lo)*[x,y]
            if not (cross2(dv,xy-poly)/ln>8*EPS).all():continue
            pt=np.r_[xy,mid];obs=scan.cast(pt)
            if not all(h[0]['state']=='hit' for h in obs):continue
            if obs[0][1] not in z['upper_faces'] or obs[1][1] not in z['lower_faces']:continue
            points.append(pt.tolist())
            for side,sgn in enumerate((1,-1)):
                rr.append(dict(index=len(rr),line=len(points)-1,side='upper' if side==0 else 'lower',
                    family=SCOUT,point=(pt*scale@B.T+o).tolist(),direction=(sgn*d@B.T).tolist(),source=obs[side][0]))
    need(len(points)>=5,'insufficient interior scout lines')
    need(p['lineage'] not in FAMILIES+[SCOUT],'lineage alias')
    return seal(dict(schema='ns22-scout-v1',source_sha256=s.source_sha256,packet_sha256=digest(p),discovery_sha256=dpin,
        component=component,cue=c['kind'],lineage=SCOUT,source_z_bounds=[zlo,zhi],points=points,rows=rr,authorized=False))

def interpret(s,p,d,dpin,scout,spin,response,rpin):
    pinned(d,dpin);pinned(scout,spin);need(digest(response)==rpin,'scout response pin')
    need(scout['source_sha256']==s.source_sha256 and scout['packet_sha256']==digest(p) and scout['discovery_sha256']==dpin,'scout binding')
    need(isinstance(response,dict) and set(response)=={'schema','request_sha256','rows'} and response['schema']=='ns22-scout-response-v1' and response['request_sha256']==spin,'scout response binding')
    need(isinstance(response['rows'],list) and len(response['rows'])==len(scout['rows']),'scout row inventory')
    up=[];bottom=[];matches=[];clear=[];unavailable=[]
    low,high=scout['source_z_bounds'];mid=(low+high)/2
    for q,r in zip(scout['rows'],response['rows']):
        need(isinstance(r,dict) and set(r)=={'index','family','state','value','uncertainty'} and type(r['index'])is int and r['index']==q['index'] and r['family']==q['family'],'scout row identity')
        st,v,u=r['state'],r['value'],r['uncertainty'];need(st in ('hit','clear','unavailable'),'scout state')
        if st=='hit':
            need(type(v) in (int,float) and np.isfinite(v) and type(u) in (int,float) and np.isfinite(u) and 0<=u<=TOL,'scout range bounds')
            matches.append(abs(v-q['source']['value'])+u<=TOL)
            if q['side']=='upper':up.append((mid+v,u))
            else:bottom.append(matches[-1])
        else:
            need(v is None and u is None,'scout nonhit range must be null')
            matches.append(False)
        clear.append(st=='clear');unavailable.append(st=='unavailable')
    floor=None;mode=None;reason=None;provenance=None
    n=len(scout['points'])
    if any(unavailable):reason='scout unavailable'
    elif all(matches):mode='unchanged';floor=mid;provenance='control_only_midpoint'
    elif all(clear):mode='through';floor=mid;provenance='control_only_midpoint'
    elif len(up)==len(bottom)==n and all(bottom):
        v=np.asarray(up);est=float(np.median(v[:,0]))
        if low+MARGIN<est<high-MARGIN and np.max(abs(v[:,0]-est)+v[:,1])<=TOL:
            mode='pocket';floor=est;provenance='axial_range_estimate'
        else:reason='nonplanar or out-of-bounds floor'
    else:reason='mixed scout states or changed lower surface'
    # A range result can veto a mask cue. A contradictory mask never causes an edit.
    mismatch=(scout['cue']=='background_supported_candidate' and mode in ('unchanged','pocket')) or (scout['cue']=='appearance_only' and mode=='through')
    if mismatch and mode!='unchanged':reason='mask and scout disagree on occupancy';mode=None
    proposal=None
    if mode is not None:
        c=next(c for c in d['components'] if c['index']==scout['component']);z=c['interface']
        dirs=np.array([[.42,.12,1.],[-.43,.17,1.]])
        dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        dirs=dirs@np.asarray(p['basis']).T
        proposal={k:p[k] for k in ('source_sha256','origin','basis','scale','protected_faces')}
        proposal.update(upper_faces=z['upper_faces'],lower_faces=z['lower_faces'],normal_scope=z['proposed_normal_scope'],
                        floor_z=floor,directions=dirs.tolist(),families=FAMILIES.copy())
    return seal(dict(schema='ns22-plan-v1',source_sha256=s.source_sha256,discovery_sha256=dpin,scout_sha256=spin,response_sha256=rpin,
        component=scout['component'],cue=scout['cue'],scout_mode=mode,floor_z=floor,floor_provenance=provenance,mask_disagreement=mismatch,
        reason=reason,proposal=proposal,scan_z=float((floor+high)/2) if proposal is not None else None,authorized=False))

def plan(s,p,a,b,g,d,dpin,scout,spin,response,rpin):
    need(make_scout(s,p,a,b,g,d,dpin,scout['component'])==scout,'scout replay mismatch')
    return interpret(s,p,d,dpin,scout,spin,response,rpin)

def request(s,pl,ppin):
    pinned(pl,ppin);need(pl['source_sha256']==s.source_sha256 and pl['proposal'] is not None,'no admissible gate plan')
    return gate_request(s,pl['proposal'],scan_z=pl['scan_z'])

def decide(s,pl,ppin,q,res,qpin,rpin):
    pinned(pl,ppin);need(pl['source_sha256']==s.source_sha256,'source pin')
    if pl['proposal'] is None:
        need(q is None and res is None and qpin is None and rpin is None,'blocked plan has range rows')
        r=None;raw=None;reason=pl['reason'];status='scout_withheld';selected=None
    else:
        r,raw=gate_preview(s,pl['proposal'],q,res,qpin,rpin,scan_z=pl['scan_z'])
        selected=r['selected'];status=r['status'];reason=None
        if selected!=pl['scout_mode']:
            raw=None;selected=None;status='overlay_only';reason='scout and oblique gate disagree' if r['selected'] is not None else 'oblique evidence incomplete or contradictory'
        elif selected=='unchanged' and pl['mask_disagreement']:
            reason='range-supported no edit; mask contradiction retained'
    return seal(dict(schema='ns22-decision-v1',source_sha256=s.source_sha256,plan_sha256=ppin,gate_request_sha256=qpin,gate_response_sha256=rpin,
        status=status,selected=selected,reason=reason,gate_receipt=r,candidate_sha256=sha(raw) if raw is not None else None,
        authorized=False,physical_evidence=False,scope='single discovered component, not whole-object repair')),raw

def verify(s,p,a,b,g,d,dpin,scout,spin,sr,srpin,pl,ppin,q,res,qpin,rpin,decision,expected,candidate):
    need(plan(s,p,a,b,g,d,dpin,scout,spin,sr,srpin)==pl,'plan replay mismatch')
    r,raw=decide(s,pl,ppin,q,res,qpin,rpin)
    need(r==decision and r['sha256']==expected and raw==candidate,'decision replay mismatch')
    return s.raw
