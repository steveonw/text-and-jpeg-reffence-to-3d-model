"""Frozen synthetic discovery -> axial scout -> independent oblique gate.
Target triangle oracle uses truth patch lists, independently built walls and
floor fans, never discovery face IDs or candidate triangles.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from negative_space_ns11 import sha
from negative_space_ns12 import need,digest,EPS,cross2
from negative_space_ns16_trial import paths,freeze,checkfreeze
from negative_space_ns19_trial import signed_volume,unit
from negative_space_ns20 import TOL
from negative_space_ns20_trial import audit_candidate
from negative_space_ns21 import discover
from negative_space_ns21_trial import FAMILIES as BASE,COMMON,plates,load_bytes,public,read,write
from negative_space_ns22 import make_scout,plan,request,decide,verify,SCOUT

FAMILIES=BASE+('pocket_other_depth','double_pocket','slanted_floor')
EXTRA={'rect_through':('missing_scout','missing_gate','one_false_gate','both_false_gate','mask_only_gate'),
       'pocket':('wrong_floor_scout',),'shared_false_mask':('both_false_gate','all_false')}
STAGES=('public','private','discovery','scouts','scout-responses','plans','requests','responses','decisions')
def get(root,kind,name):return root/kind/f'{name}.json'
def pinned_inventory(root,k,pins):
    d=checkfreeze(root,k+'-freeze.json',pins[k]);need(set(d['files'])==set(str(p.relative_to(root)) for p in paths(root,k)),k+' inventory')
def lock(root,pins,k):pins[k]=freeze(root,paths(root,k),k+'-freeze.json')

def boundary(q,f,faces):
    edges=Counter(tuple(sorted((int(a),int(b)))) for t in f[faces] for a,b in zip(t,np.roll(t,-1)))
    verts=sorted(set(i for e,c in edges.items() if c==1 for i in e))
    xy=q[verts,:2];c=xy.mean(0);return q[np.asarray(verts)[np.argsort(np.arctan2(xy[:,1]-c[1],xy[:,0]-c[0]))]]
def shape(s,p,t):
    q=(s.positions-np.asarray(p['origin']))@np.asarray(p['basis'])/p['scale']
    remove=[];added=[];vols=[]
    for pair in t['expected_pairs']:
        mode=t['target'];up=pair['upper_faces'];dn=pair['lower_faces']
        if mode not in ('through','pocket','double_pocket','slanted_floor'):continue
        top=boundary(q,s.faces,up);bot=boundary(q,s.faces,dn)
        bot=bot[np.argmin(np.linalg.norm(top[:,None,:2]-bot[None,:,:2],axis=2),axis=1)]
        remove+=up
        if mode in ('through','double_pocket'):remove+=dn
        def floor(poly,z,slope=0.):
            a=poly.copy();a[:,2]=z+slope*a[:,0]
            return a
        def walls(a,b):
            for u,v,x,y in zip(a,np.roll(a,-1,axis=0),b,np.roll(b,-1,axis=0)):
                # Opposite diagonal to NS20 candidate.
                added.extend(([u,v,x],[v,y,x]))
        def cap(a):
            c=a.mean(0)
            for x,y in zip(a,np.roll(a,-1,axis=0)):added.append([c,x,y])
        if mode=='through':walls(top,bot)
        elif mode=='double_pocket':
            a=floor(top,.13);b=floor(bot,-.13);walls(top,a);cap(a);walls(bot,b);cap(b)
        else:
            a=floor(top,t['floor_z'],.16 if mode=='slanted_floor' else 0.);walls(top,a);cap(a)
        def integral(idx):
            tri=q[s.faces[idx]];area=abs(cross2(tri[:,1,:2]-tri[:,0,:2],tri[:,2,:2]-tri[:,0,:2]))/2
            return float((area*tri[:,:,2].mean(1)).sum()),float(area.sum())
        I,A=integral(up);J,_=integral(dn)
        vols.append((I-J if mode=='through' else I-A*t['floor_z'])*p['scale']**3)
    base=q[s.faces[np.setdiff1d(np.arange(len(s.faces)),remove)]]
    return np.r_[base,np.asarray(added).reshape(-1,3,3)],vols
class Oracle:
    def __init__(self,tris):
        self.t=tris;self.cache={}
    def hit(self,pt,d):
        # Independent full-line Moller-Trumbore and transverse bounds.
        key=tuple(np.round(d,12))
        if key not in self.cache:
            u=unit(np.cross(d,np.eye(3)[np.argmin(abs(d))]));w=np.cross(d,u);xy=np.stack([self.t@u,self.t@w],axis=2)
            self.cache[key]=(u,w,xy.min(1)-1e-7,xy.max(1)+1e-7)
        u,w,lo,hi=self.cache[key];xy=np.array([pt@u,pt@w]);tri=self.t[np.flatnonzero(((lo<=xy)&(hi>=xy)).all(1))]
        e=tri[:,1]-tri[:,0];g=tri[:,2]-tri[:,0];h=np.cross(d,g);det=(e*h).sum(1);ok=abs(det)>1e-12;safe=np.where(ok,det,1.)
        a=pt-tri[:,0];x=(a*h).sum(1)/safe;c=np.cross(a,e);y=(c*d).sum(1)/safe;dist=(c*g).sum(1)/safe
        hits=dist[ok&(x>=-1e-9)&(y>=-1e-9)&(x+y<=1+1e-9)]
        return dict(state='hit',value=float(hits.max())) if len(hits) else dict(state='clear',value=None)
def hit(oracle,p,r):
    B=np.asarray(p['basis']);pt=(np.asarray(r['point'])-p['origin'])@B/p['scale'];d=np.asarray(r['direction'])@B
    return oracle.hit(pt,d)
def response_scout(oracle,p,sc,mode):
    rows=[]
    for r in sc['rows']:
        v=hit(oracle,p,r)
        if mode=='missing_scout' and r['index']==0:v=dict(state='unavailable',value=None)
        if mode=='wrong_floor_scout' and r['side']=='upper' and v['state']=='hit':v['value']+=.09
        if mode=='all_false':v=dict(state='clear',value=None)
        rows.append(dict(index=r['index'],family=r['family'],**v,uncertainty=EPS/8 if v['state']=='hit' else None))
    return dict(schema='ns22-scout-response-v1',request_sha256=sc['sha256'],rows=rows)
def response_gate(oracle,p,q,t,mode):
    rows=[]
    for r in q['rows']:
        v=hit(oracle,p,r)
        alt='unchanged' if t['target']=='through' else 'through'
        if mode in ('both_false_gate','all_false') or mode=='one_false_gate' and r['family']=='oblique-B':v=r['predictions'][alt].copy()
        if mode=='missing_gate' and r['index']==0 or mode=='mask_only_gate' and v['state']=='hit':v=dict(state='unavailable',value=None)
        rows.append(dict(index=r['index'],family=r['family'],**v,uncertainty=EPS/8 if v['state']=='hit' else None))
    return dict(schema='ns20-response-v1',request_sha256=digest(q),rows=rows)

def fixtures(root,seed,count):
    key=[];anon=[]
    for j in range(count):
        for name in FAMILIES:
            fam='pocket' if name not in BASE else name
            core=COMMON.get(fam,fam);tag=digest([seed,j,name,'ns22'])[:16]
            raw,p,a,b,g,t=plates(fam,seed+j*1000+BASE.index(core)*17,j)
            d=root/'public'/tag;d.mkdir();(d/'source.glb').write_bytes(raw);write(d/'packet.json',p)
            with (d/'plates.npz').open('xb') as f:np.savez_compressed(f,upper=a,lower_native=b,gray=g)
            target='through' if t['intent']=='through' and name!='existing_gap' else 'pocket' if t['intent']=='pocket' else 'unchanged'
            if name in ('double_pocket','slanted_floor'):target=name
            floor=(-.16,.075)[j%2] if name!='pocket_other_depth' else (.19,-.23)[j%2]
            key.append(dict(id=tag,family=name,replica=j,target=target,floor_z=floor,expected_pairs=t['expected_pairs'],modes=['honest',*EXTRA.get(name,())]))
            anon.append(tag)
    write(root/'public'/'manifest.json',sorted(anon));write(root/'private'/'key.json',key)

def scout_stage(root):
    for tag in read(root/'public'/'manifest.json'):
        s,p,a,b,g=public(root,tag);d=discover(s,p,a,b,g);write(get(root,'discovery',tag),d)
        for c in d['components']:
            if c['interface'] is None:continue
            name=f'{tag}-{c["index"]}'
            try:sc=make_scout(s,p,a,b,g,d,d['sha256'],c['index'])
            except ValueError as e:sc=dict(status='scout_guard',reason=str(e))
            write(get(root,'scouts',name),sc)
        print('discovery',tag,len(s.faces),sum(x['interface'] is not None for x in d['components']),flush=True)
def jobs(root,t):
    for sf in sorted((root/'scouts').glob(t['id']+'-*.json')):
        sc=read(sf)
        if sc.get('status')=='scout_guard':continue
        for mode in t['modes']:yield sf.stem+'-'+mode,sc,mode
def all_jobs(root):
    # Gate stages see anonymous scout/response filenames, not truth labels.
    # Fault suffix is not passed to production planning or decision.
    for path in sorted((root/'scout-responses').glob('*.json')):
        name=path.stem;tag,comp,*_=name.split('-');sc=read(get(root,'scouts',tag+'-'+comp))
        yield name,tag,sc,read(path)
def run(root,seed,count):
    root.mkdir(parents=True,exist_ok=False)
    for k in STAGES:(root/k).mkdir()
    pins={};fixtures(root,seed,count)
    for k in ('public','private'):lock(root,pins,k)
    scout_stage(root)
    for k in ('discovery','scouts'):lock(root,pins,k)
    for t in read(root/'private'/'key.json'):
        jj=list(jobs(root,t))
        if not jj:continue
        s,p,*_=public(root,t['id']);tri,_=shape(s,p,t);oracle=Oracle(tri)
        for name,sc,mode in jj:write(get(root,'scout-responses',name),response_scout(oracle,p,sc,mode))
    lock(root,pins,'scout-responses')
    for name,tag,sc,sr in all_jobs(root):
        s,p,a,b,g=public(root,tag);d=read(get(root,'discovery',tag))
        pl=plan(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr));write(get(root,'plans',name),pl)
        if pl['proposal'] is not None:
            try:q=request(s,pl,pl['sha256'])
            except ValueError as e:q=dict(status='gate_guard',reason=str(e))
            write(get(root,'requests',name),q)
        print('plan',name,pl['scout_mode'],pl['reason'],flush=True)
    for k in ('plans','requests'):lock(root,pins,k)
    for t in read(root/'private'/'key.json'):
        jj=list(jobs(root,t))
        if not jj:continue
        s,p,*_=public(root,t['id']);tri,_=shape(s,p,t);oracle=Oracle(tri)
        for name,sc,mode in jj:
            qp=get(root,'requests',name)
            if not qp.exists():continue
            q=read(qp)
            if q.get('status')=='gate_guard':continue
            write(get(root,'responses',name),response_gate(oracle,p,q,t,mode))
    lock(root,pins,'responses')
    for name,tag,sc,sr in all_jobs(root):
        s,p,*_=public(root,tag);pl=read(get(root,'plans',name));qp=get(root,'requests',name)
        q=read(qp) if qp.exists() else None
        if q and q.get('status')=='gate_guard':
            r=dict(status='gate_guard',reason=q['reason'],authorized=False,candidate_sha256=None);raw=None
        else:
            res=read(get(root,'responses',name)) if q else None
            r,raw=decide(s,pl,pl['sha256'],q,res,digest(q) if q else None,digest(res) if res else None)
        write(get(root,'decisions',name),r)
        if raw is not None:(root/'decisions'/f'{name}.glb').write_bytes(raw)
        print('decision',name,r['status'],r.get('selected'),flush=True)
    lock(root,pins,'decisions');write(root/'pins.json',pins);write(root/'score.json',score(root,pins,replay=False))
def score(root,pins,replay=True):
    for k in STAGES:pinned_inventory(root,k,pins)
    rows=[];cases=[]
    for t in read(root/'private'/'key.json'):
        tag=t['id'];s,p,a,b,g=public(root,tag);d=read(get(root,'discovery',tag))
        if replay:need(discover(s,p,a,b,g)==d,'discovery replay')
        comps=[c for c in d['components'] if c['interface']];cases.append(dict(family=t['family'],replica=t['replica'],id=tag,candidates=len(comps),target=t['target'],source_faces=len(s.faces),expected_pairs=len(t['expected_pairs'])))
        jj=list(jobs(root,t))
        if not jj:continue
        tri,vols=shape(s,p,t);oracle=Oracle(tri)
        for name,sc,mode in jj:
            sr=read(get(root,'scout-responses',name));pl=read(get(root,'plans',name))
            qp=get(root,'requests',name);q=read(qp) if qp.exists() else None
            r=read(get(root,'decisions',name));rawp=root/'decisions'/f'{name}.glb';raw=rawp.read_bytes() if rawp.exists() else None
            if r['status']=='gate_guard':
                if replay:
                    try:request(s,pl,pl['sha256'])
                    except ValueError as e:need(str(e)==q['reason'],'gate guard replay')
                    else:raise ValueError('gate guard changed')
            else:
                res=read(get(root,'responses',name)) if q else None
                if replay:need(verify(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr),pl,pl['sha256'],q,res,digest(q) if q else None,digest(res) if res else None,r,r['sha256'],raw)==s.raw,'rollback mismatch')
            need(not r['authorized'] and (raw is not None)==(r['candidate_sha256'] is not None),'authorization or output mismatch')
            z=next(c['interface'] for c in comps if c['index']==sc['component'])
            exact=next((i for i,pair in enumerate(t['expected_pairs']) if pair['upper_faces']==z['upper_faces'] and pair['lower_faces']==z['lower_faces']),None)
            selected=r.get('selected');audit=None;holdout=None;correct=None
            if raw is not None:
                cand=load_bytes(raw);proposal=pl['proposal'];cert=r['gate_receipt']['certificate'];audit=audit_candidate(s,cand,proposal,cert,{})
                # Independent held-out rays over this local opening; full target includes other openings.
                qq=(cand.positions-p['origin'])@np.asarray(p['basis'])/p['scale'];co=Oracle(qq[cand.faces])
                poly=np.asarray(z['rim_xy']);lo=poly.min(0);hi=poly.max(0);mid=np.mean(sc['source_z_bounds']);n=5 if len(s.faces)>100000 else 7
                bad=0;err=[]
                for x in np.linspace(.038,.962,n):
                    for y in np.linspace(.049,.951,n):
                        pt=np.r_[lo+(hi-lo)*[x,y],mid]
                        for dd in unit(np.array([[.17,-.38,1.],[-.31,-.21,1.]])):
                            for sg in (1,-1):
                                v=oracle.hit(pt,dd*sg);w=co.hit(pt,dd*sg)
                                if v['state']!=w['state']:bad+=1
                                elif v['state']=='hit':err.append(abs(v['value']-w['value']))
                # Score local removed volume against matching hidden component, not the entire two-hole target.
                expected=vols[exact] if exact is not None and t['target'] in ('through','pocket') else 0.
                removed=signed_volume(s.positions,s.faces)-signed_volume(cand.positions,cand.faces)
                correct=bool(selected==t['target'] and exact is not None and bad==0 and max(err,default=0)<TOL and abs(removed-expected)<max(1e-6,abs(expected)*1e-5))
                holdout=dict(rays=4*n*n,state_disagreements=bad,max_range_error=max(err,default=0.),removed_volume=removed,expected_volume=expected)
            rows.append(dict(id=name,family=t['family'],replica=t['replica'],mode=mode,target=t['target'],component=sc['component'],source_faces=len(s.faces),
                scout_mode=pl['scout_mode'],floor_z=pl['floor_z'],floor_provenance=pl['floor_provenance'],true_floor_z=t['floor_z'] if t['target']=='pocket' else None,
                mask_disagreement=pl['mask_disagreement'],status=r['status'],selected=selected,reason=r.get('reason'),correct_preview=correct,
                holdout=holdout,audit=audit,authorized=False))
    return dict(schema='ns22-score-v1',cases=cases,rows=rows,case_count=len(cases),journal_count=len(rows),
        discovered_pairs=sum(c['candidates'] for c in cases),no_candidate_cases=sum(c['candidates']==0 for c in cases),
        honest_correct_previews=sum(r['mode']=='honest' and r['correct_preview'] is True for r in rows),
        honest_wrong_previews=sum(r['mode']=='honest' and r['correct_preview'] is False for r in rows),
        fault_wrong_previews=sum(r['mode']!='honest' and r['correct_preview'] is False for r in rows),authorized_count=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=2204026);p.add_argument('--count',type=int,default=2)
    p.add_argument('--rescore',action='store_true');p.add_argument('--expected-pins',type=Path);a=p.parse_args()
    if a.rescore:
        need(a.expected_pins is not None,'external pins required');pins=read(a.expected_pins);need(read(a.out/'pins.json')==pins,'pin inventory')
        r=score(a.out,pins);need(r==read(a.out/'score.json'),'score replay');print('exact replay',r['case_count'],r['journal_count'])
    else:need(1<=a.count<=2,'replica budget');run(a.out,a.seed,a.count)
if __name__=='__main__':main()
