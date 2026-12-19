"""Frozen synthetic local journals -> joint subsets -> independent range gate.
Private truth builds a separate analytic triangle target; no target passed to
production composition. No real sensor, agent, or source edit.
"""
import argparse,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from negative_space_ns11 import sha,topology
from negative_space_ns12 import digest,need,EPS,cross2
from negative_space_ns12_trial import slab
from negative_space_ns19_trial import unit,signed_volume,independent_normals,angle
from negative_space_ns20 import TOL
from negative_space_ns20_trial import mesh_glb
from negative_space_ns21 import packet,grid,discover,UNKNOWN
from negative_space_ns21_trial import load_bytes,read,write
from negative_space_ns22 import make_scout,plan,request as local_request,decide
from negative_space_ns22_trial import boundary,Oracle,hit,lock,pinned_inventory
from negative_space_ns23 import register,shift_image
from negative_space_ns23_trial import marks
from negative_space_ns24 import request,preview,verify,check_items,assemble

CASES=(
 ('two_through',['through','through'],'honest'),
 ('two_pockets',['pocket','pocket'],'honest'),
 ('mixed',['through','pocket'],'honest'),
 ('three_mixed',['through','pocket','through'],'honest'),
 ('three_pockets',['pocket','pocket','pocket'],'honest'),
 ('shifted',['through','pocket'],'registered'),
 ('near_halo',['through','through'],'honest'),
 ('duplicate',['through','through'],'duplicate'),
 ('late_protection',['through','pocket'],'protected'),
 ('missing_local',['through','pocket'],'local_missing'),
 ('false_local',['through','unchanged'],'local_false'),
 ('coordinated_false',['through','unchanged'],'all_false'),
 ('missing_joint',['through','pocket'],'joint_missing'),
 ('one_false_joint',['through','pocket'],'joint_one_false'),
 ('subset_joint',['through','pocket'],'joint_subset'),
 ('small_joint_noise',['through','pocket'],'joint_noise'),
 ('biased_joint',['through','pocket'],'joint_bias'),
)
STAGES=('public','private','local','requests','responses','decisions')

def fixture(root,seed,replica,family,modes,fault):
    # Same source geometry across all 2-/3-opening and fault controls in a seed.
    rng=np.random.default_rng(seed);x=np.linspace(-5,5,21)+rng.integers(-12,13,21)/1024
    y=np.linspace(-2,2,9)+rng.integers(-12,13,9)/1024;v,f,cells=slab(x,y,lambda X,Y:np.round((.52+.018*X-.022*Y+.003*X**2-.004*Y**2)*4096)/4096,-.5)
    nt=2*(len(x)-1)*(len(y)-1);starts=[2,8,14][:len(modes)];ys=[2]*len(modes)
    if family=='near_halo':starts=[2,7];ys=[2,3]
    # Orient the four exterior corner cells through the shared corner. The
    # legacy clear_prism rule cannot certify a triangle lying along both
    # extensions of a convex corner; do not weaken that guard.
    n=len(x);N=n*len(y);lookup={(i,j):(a,b) for i,j,a,b in cells};diags={}
    for i,j in zip(starts,ys):
        for ii,jj,ac in ((i-1,j-1,True),(i+4,j-1,False),(i+4,j+4,True),(i-1,j+4,False)):
            need((ii,jj) not in diags or diags[ii,jj]==ac,'fixture corner diagonal conflict');diags[ii,jj]=ac
    for (i,j),ac in diags.items():
        ia,ib=lookup[i,j];a=j*n+i;b=a+1;c=a+n+1;d=a+n;ff=np.array([[a,b,c],[a,c,d]] if ac else [[a,b,d],[b,c,d]])
        f[[ia,ib]]=ff;f[[ia+nt,ib+nt]]=ff[:,[0,2,1]]+N
    pairs=[];polys=[]
    for k,(i,j) in enumerate(zip(starts,ys)):
        up=[a for ii,jj,a,b in cells if i<=ii<i+4 and j<=jj<j+4 for a in (a,b)]
        poly=np.array([[x[i],y[j]],[x[i+4],y[j]],[x[i+4],y[j+4]],[x[i],y[j+4]]])
        pairs.append((up,[a+nt for a in up]));polys.append(poly)
    perm=rng.permutation(len(v));inv=np.argsort(perm);order=rng.permutation(len(f));fi=np.argsort(order)
    f=inv[f[order]];v=v[perm];B=np.eye(3) if replica==0 else np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    o=rng.integers(-2,3,3)/8.;scale=float(rng.choice([.5,1.,2.]))
    world=(v*scale@B.T+o).astype('<f4').astype(float);raw=mesh_glb(world,f);s=load_bytes(raw)
    viewport=[-5.6,-2.5,5.6,2.5];h,w=112,240;xx,yy=np.meshgrid(*grid(dict(shape=[h,w],viewport=viewport)))
    outline=(xx>=x[0])&(xx<=x[-1])&(yy>=y[0])&(yy<=y[-1]);a=outline.astype(np.uint8);g=np.where(outline,185,220).astype(np.uint8)
    truths=[]
    for k,((up,dn),poly,mode) in enumerate(zip(pairs,polys,modes)):
        up=sorted(map(int,fi[up]));dn=sorted(map(int,fi[dn]))
        hole=(xx>poly[0,0])&(xx<poly[2,0])&(yy>poly[0,1])&(yy<poly[2,1])
        # False mask is intentional foreground evidence corruption, not truth.
        cue='through' if mode=='unchanged' else mode
        if cue=='through':a[hole]=0;g[hole]=220
        else:g[hole]=42
        floor=[-.12,.14,-.04][k] if replica==0 else [.10,-.19,.03][k]
        truths.append(dict(upper_faces=up,lower_faces=dn,mode=mode,floor_z=floor))
    b=a[:,::-1].copy()
    p=packet(s,o.tolist(),B.tolist(),scale,viewport,a,b,g,'axial-pair')
    cal=None
    if fault=='registered':
        sh=((3,-2),(-2,3)) if replica==0 else ((-3,2),(2,-3))
        a=shift_image(a,*sh[0],UNKNOWN);b=shift_image(b,*sh[1],UNKNOWN);g=shift_image(g,*sh[0],0)
        p=packet(s,o.tolist(),B.tolist(),scale,viewport,a,b,g,'axial-pair')
        cal=marks(p,sh,'opposed_shift',rng)
    protected=[]
    if fault=='protected':
        verts=np.unique(f[truths[-1]['upper_faces']+truths[-1]['lower_faces']])
        halo=np.flatnonzero(np.isin(f,verts).any(1));protected=[int(np.setdiff1d(halo,truths[-1]['upper_faces']+truths[-1]['lower_faces'])[0])]
    tag=digest([seed,replica,family,'ns24'])[:16];d=root/'public'/tag;d.mkdir();(d/'source.glb').write_bytes(raw)
    write(d/'packet.json',p);write(d/'calibration.json',cal);write(d/'composition.json',dict(protected_faces=protected))
    with (d/'plates.npz').open('xb') as z:np.savez_compressed(z,upper=a,lower_native=b,gray=g)
    return dict(id=tag,family=family,fault=fault,pairs=truths)

def inputs(root,tag):
    d=root/'public'/tag;s=load_bytes((d/'source.glb').read_bytes());p=read(d/'packet.json');cal=read(d/'calibration.json');protected=read(d/'composition.json')['protected_faces']
    with np.load(d/'plates.npz',allow_pickle=False) as z:a,b,g=[z[k] for k in ('upper','lower_native','gray')]
    reg=None
    if cal:
        reg,cor=register(s,p,a,b,g,cal,digest(cal));need(cor is not None,'fixture registration')
        p,a,b,g=cor
    return s,p,a,b,g,reg,protected

def analytic(s,p,pairs):
    q=(s.positions-p['origin'])@np.array(p['basis'])/p['scale'];remove=[];added=[];vol=0.
    for z in pairs:
        up,dn=z['upper_faces'],z['lower_faces'];mode=z['mode']
        if mode=='unchanged':continue
        top=boundary(q,s.faces,up);bot=boundary(q,s.faces,dn)
        bot=bot[np.argmin(np.linalg.norm(top[:,None,:2]-bot[None,:,:2],axis=2),axis=1)]
        remove+=up
        if mode=='through':remove+=dn
        else:bot=top.copy();bot[:,2]=z['floor_z']
        # Independent opposite wall diagonal and fan floor, not candidate faces.
        for u,v,x,y in zip(top,np.roll(top,-1,axis=0),bot,np.roll(bot,-1,axis=0)):
            added.extend(([u,v,x],[v,y,x]))
        if mode=='pocket':
            center=bot.mean(0)
            for x,y in zip(bot,np.roll(bot,-1,axis=0)):added.append([center,x,y])
        def integral(ids):
            tri=q[s.faces[ids]];area=abs(cross2(tri[:,1,:2]-tri[:,0,:2],tri[:,2,:2]-tri[:,0,:2]))/2
            return float((area*tri[:,:,2].mean(1)).sum()),float(area.sum())
        I,A=integral(up);J,_=integral(dn);vol+=(I-J if mode=='through' else I-A*z['floor_z'])*p['scale']**3
    f=s.faces[np.setdiff1d(np.arange(len(s.faces)),remove)]
    return np.r_[q[f],np.asarray(added).reshape(-1,3,3)],vol,sorted(remove)

def acquisition(o,p,q,stage,fault='honest',false_component=False,subset=None):
    rows=[]
    for r in q['rows']:
        z=hit(o,p,r)
        if false_component and fault in ('local_false','all_false'):
            z=dict(state='clear',value=None) if stage=='scout' else r['predictions']['through'].copy()
        if fault=='local_missing' and stage=='local' and false_component and r['index']==0:z=dict(state='unavailable',value=None)
        if stage=='joint':
            if fault=='joint_missing' and r['index']==0:z=dict(state='unavailable',value=None)
            if fault=='joint_one_false' and r['family']=='joint-D' or fault=='joint_subset':z=hit(subset,p,r)
            if fault=='all_false':z=r['predictions'][q['full_subset']].copy()
            if z['state']=='hit' and fault=='joint_noise':z['value']+=TOL*.14*math.sin(r['index']*1.7)
            if z['state']=='hit' and fault=='joint_bias':z['value']+=.003
        u=TOL*.23 if fault=='joint_noise' and stage=='joint' else EPS/8
        rows.append(dict(index=r['index'],family=r['family'],**z,uncertainty=u if z['state']=='hit' else None))
    return dict(schema={'scout':'ns22-scout-response-v1','local':'ns20-response-v1','joint':'ns24-joint-response-v1'}[stage],
                request_sha256=q['sha256'] if stage=='scout' else digest(q),rows=rows)

def local(s,p,a,b,g,reg,acquire):
    d=discover(s,p,a,b,g);items=[];guards=[]
    for c in d['components']:
        if c['interface'] is None:continue
        try:
            sc=make_scout(s,p,a,b,g,d,d['sha256'],c['index']);sr=acquire(p,sc,'scout',c)
            pl=plan(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr))
            q=local_request(s,pl,pl['sha256']) if pl['proposal'] is not None else None
            rs=acquire(p,q,'local',c) if q else None
            dec,raw=decide(s,pl,pl['sha256'],q,rs,digest(q) if q else None,digest(rs) if rs else None)
            items.append(dict(scout=sc,scout_response=sr,plan=pl,request=q,response=rs,decision=dec))
        except ValueError as e:guards.append(dict(component=c['index'],reason=str(e)))
    return dict(registration=reg,discovery=d,journals=items,guards=guards,authorized=False)

def path(root,kind,tag):return root/kind/f'{tag}.json'

def run(root,seed,replica):
    root.mkdir(parents=True,exist_ok=False)
    for k in STAGES:(root/k).mkdir()
    key=[fixture(root,seed,replica,f,m,st) for f,m,st in CASES];write(root/'private'/'key.json',key);tags=sorted(t['id'] for t in key)
    write(root/'public'/'manifest.json',tags);pins={}
    for k in ('public','private'):lock(root,pins,k)
    truth={t['id']:t for t in key}
    for tag in tags:
        s,p,a,b,g,reg,protect=inputs(root,tag);t=truth[tag];tri,_,_=analytic(s,p,t['pairs']);o=Oracle(tri)
        def acquire(pp,q,stage,c):
            last=t['pairs'][-1];false_component=c['interface']['upper_faces']==last['upper_faces']
            return acquisition(o,pp,q,stage,t['fault'],false_component)
        L=local(s,p,a,b,g,reg,acquire)
        # Explicit caller inventory includes unsuccessful local journals: all-or-nothing.
        L['selection']=list(range(len(L['journals'])))
        if t['fault']=='duplicate' and L['selection']:L['selection'][-1]=L['selection'][0]
        write(path(root,'local',tag),L)
        print('local',t['family'],len(L['journals']),[j['decision']['status'] for j in L['journals']],L['guards'],flush=True)
    lock(root,pins,'local')
    for tag in tags:
        s,p,a,b,g,reg,protect=inputs(root,tag);L=read(path(root,'local',tag));d=L['discovery'];items=[L['journals'][i] for i in L['selection']];jp=[digest(j) for j in items]
        try:q=request(s,p,a,b,g,d,d['sha256'],items,jp,protect)
        except ValueError as exc:q=dict(status='guard',reason=str(exc))
        write(path(root,'requests',tag),q)
        print('request',truth[tag]['family'],q.get('reason'),len(q.get('rows',[])),flush=True)
    lock(root,pins,'requests')
    for tag in tags:
        q=read(path(root,'requests',tag))
        if q.get('status')=='guard':continue
        t=truth[tag];s,p,*_=inputs(root,tag);tri,_,_=analytic(s,p,t['pairs']);o=Oracle(tri)
        subset=None
        if t['fault'] in ('joint_one_false','joint_subset'):
            pairs=[z|dict(mode='unchanged') if i==len(t['pairs'])-1 else z for i,z in enumerate(t['pairs'])]
            subset=Oracle(analytic(s,p,pairs)[0])
        r=acquisition(o,p,q,'joint',t['fault'],subset=subset)
        write(path(root,'responses',tag),r)
    lock(root,pins,'responses')
    for tag in tags:
        q=read(path(root,'requests',tag));raw=None
        if q.get('status')=='guard':r=dict(status='guard',reason=q['reason'],authorized=False,candidate_sha256=None)
        else:
            s,p,a,b,g,reg,protect=inputs(root,tag);L=read(path(root,'local',tag));d=L['discovery'];items=[L['journals'][i] for i in L['selection']];jp=[digest(j) for j in items];rs=read(path(root,'responses',tag))
            r,raw=preview(s,p,a,b,g,d,d['sha256'],items,jp,protect,q,rs,digest(q),digest(rs))
        write(path(root,'decisions',tag),r)
        if raw:(root/'decisions'/f'{tag}.glb').write_bytes(raw)
        print('decision',truth[tag]['family'],r['status'],flush=True)
    lock(root,pins,'decisions');write(root/'pins.json',pins);write(root/'score.json',score(root,pins,False))

def independent_audit(s,cand,p,target,certificate):
    q=(cand.positions-p['origin'])@np.array(p['basis'])/p['scale'];oracle=Oracle(q[cand.faces])
    tri,expected,removed=analytic(s,p,target['pairs']);truth=Oracle(tri)
    cert=certificate;nv=len(s.positions);kept=cert['retained_faces']
    need(cand.binary[:len(s.binary)]==s.binary and np.array_equal(cand.faces[:len(kept)],s.faces[kept]),'source or retained face mismatch')
    for k,x in s.parts[0].attrs.items():
        if k!='NORMAL':need(np.array_equal(cand.parts[0].attrs[k][:nv],x),'nonnormal prefix')
    for k in ('materials','images','textures'):need(cand.document[k]==s.document[k],'material/image change')
    need(cand.document['accessors'][:len(s.document['accessors'])]==s.document['accessors'],'original accessor change')
    n=s.parts[0].attrs['NORMAL'];an=cand.parts[0].attrs['NORMAL'];changed=np.flatnonzero((an[:nv]!=n).any(1))
    need(changed.tolist()==cert['normal_audit']['refreshed_original_vertices'],'normal inventory')
    outside=np.setdiff1d(np.arange(len(s.faces)),cert['normal_scope'])
    need(np.array_equal(an[s.faces[outside]],n[s.faces[outside]]),'outside normal changed')
    touched=np.unique(s.faces[cert['removed_faces']]);active=np.bincount(cand.faces.ravel(),minlength=len(an))>0
    ids=np.r_[touched[active[touched]],np.arange(nv,len(an))]
    err=angle(an[ids],independent_normals(cand.positions,cand.faces,ids));need(err.max()<.001,'combined normal error')
    src=(s.positions-p['origin'])@np.array(p['basis'])/p['scale'];pts=[];bounds=[]
    for z in target['pairs']:
        top=boundary(src,s.faces,z['upper_faces']);bot=boundary(src,s.faces,z['lower_faces'])
        lo,hi=top[:,:2].min(0),top[:,:2].max(0);mid=(top[:,2].min()+bot[:,2].max())/2;bounds.append((lo,hi,mid))
        for u in np.linspace(.037,.963,7):
            for v in np.linspace(.049,.951,7):pts.append(np.r_[lo+(hi-lo)*[u,v],mid])
    # Independent samples across the whole multi-hole region, including gaps.
    lo=np.min([x[0] for x in bounds],0);hi=np.max([x[1] for x in bounds],0);mid=np.mean([x[2] for x in bounds])
    for u in np.linspace(.025,.975,11):
        for v in np.linspace(.07,.93,5):pts.append(np.r_[lo+(hi-lo)*[u,v],mid])
    bad=0;errors=[]
    for pt in pts:
        for dd in unit(np.array([[.13,.36,1.],[-.38,.09,1.]])):
            for sg in (1,-1):
                x,y=truth.hit(pt,dd*sg),oracle.hit(pt,dd*sg)
                if x['state']!=y['state']:bad+=1
                elif x['state']=='hit':errors.append(abs(x['value']-y['value']))
    vol=signed_volume(s.positions,s.faces)-signed_volume(cand.positions,cand.faces)
    maxerr=max(errors,default=0.);correct=bad==0 and maxerr<TOL and abs(vol-expected)<max(1e-6,abs(expected)*1e-5) and cert['removed_faces']==removed
    return dict(correct=bool(correct),rays=4*len(pts),state_disagreements=bad,max_range_error=maxerr,removed_volume=vol,expected_volume=expected,
                correct_removed_faces=cert['removed_faces']==removed,retained_faces=len(kept),outside_normal_faces=len(outside),changed_normals=len(changed),max_normal_error_deg=float(err.max()),euler_delta=cert['euler_delta'])

def score(root,pins,replay=True):
    for k in STAGES:pinned_inventory(root,k,pins)
    out=[]
    for t in read(root/'private'/'key.json'):
        tag=t['id'];s,p,a,b,g,reg,protect=inputs(root,tag);L=read(path(root,'local',tag));d=L['discovery']
        items=[L['journals'][i] for i in L['selection']];jp=[digest(j) for j in items];q=read(path(root,'requests',tag));r=read(path(root,'decisions',tag))
        rp=root/'decisions'/f'{tag}.glb';raw=rp.read_bytes() if rp.exists() else None;need(not r['authorized'] and (sha(raw) if raw else None)==r['candidate_sha256'],'decision candidate pin')
        if replay:
            need(reg==L['registration'] and discover(s,p,a,b,g)==d,'registered discovery replay')
            if q.get('status')=='guard':
                try:request(s,p,a,b,g,d,d['sha256'],items,jp,protect)
                except ValueError as e:need(str(e)==q['reason'],'guard replay')
                else:raise ValueError('guard replay mismatch')
            else:
                rs=read(path(root,'responses',tag));need(verify(s,p,a,b,g,d,d['sha256'],items,jp,protect,q,rs,digest(q),digest(rs),r,r['sha256'],raw)==s.raw,'rollback')
        audit=independent_audit(s,load_bytes(raw),p,t,r['certificate']) if raw else None
        out.append(dict(id=tag,family=t['family'],fault=t['fault'],target_modes=[z['mode'] for z in t['pairs']],discovered=len([c for c in d['components'] if c['interface']]),
            local_statuses=[j['decision']['status'] for j in L['journals']],local_guards=L['guards'],joint_rows=len(q.get('rows',[])),status=r['status'],reason=r.get('reason'),
            family_winners=r.get('family_winners'),audit=audit,authorized=False))
    return dict(schema='ns24-score-v1',cases=len(out),rows=out,totals=dict(correct_previews=sum(bool(x['audit'] and x['audit']['correct']) for x in out),
                wrong_previews=sum(bool(x['audit'] and not x['audit']['correct']) for x in out),guards=sum(x['status']=='guard' for x in out),overlays=sum(x['status']=='overlay_only' for x in out),
                approved=0,holdout_rays=sum(x['audit']['rays'] for x in out if x['audit'] and x['audit']['correct'])))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=2404026);ap.add_argument('--replica',type=int,choices=[0,1],default=0)
    ap.add_argument('--rescore',action='store_true');ap.add_argument('--expected-pins',type=Path);a=ap.parse_args()
    if a.rescore:
        need(a.expected_pins is not None,'external pins');ps=read(a.expected_pins);need(ps==read(a.out/'pins.json'),'pin inventory');r=score(a.out,ps);need(r==read(a.out/'score.json'),'score replay');print('exact replay',r['totals'])
    else:run(a.out,a.seed,a.replica)
if __name__=='__main__':main()
