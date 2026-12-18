"""09A.6 public paired-policy harness: shared diagnostics, budgets, gate and receipt.
No private fixture generator, evaluator labels, or truth access.
"""
import argparse, json, re, shutil
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from PIL import Image,ImageDraw
import numpy as np
from scipy import ndimage
from fixture_views import N, AXES, read_packet, packet_digest, project, images, calibration, write, digest
from fixture_evidence import pixel_indices
from fixture_clearance import inspect as clearance
from fixture_hypotheses import inspect as hypothesize, source_constraints, hash_grid
from fixture_edits import (constraints,range_ray, make_proposal,verify_proposal,commit,rollback,replay,
                           json_hash,require,LIMIT)

VERSION=1
ARMS=('deterministic','agent')

def file_hash(p):return sha256(Path(p).read_bytes()).hexdigest()

def tree_hash(root):
    h=sha256()
    for f in sorted(Path(root).rglob('*')):
        if f.is_symlink():raise ValueError('Symlink in evidence tree')
        if f.is_file():h.update(f.relative_to(root).as_posix().encode()+b'\0'+sha256(f.read_bytes()).digest())
    return h.hexdigest()

def input_identity(p):
    return json_hash([packet_digest(p/'packet'),file_hash(p/'range.json'),file_hash(p/'availability.json')])

def initial_group(p):return input_identity(p)[:16]

def paired_group(p,reply):return json_hash([input_identity(p),file_hash(reply)])[:16]

def grid_stats(a):
    pts=np.argwhere(a)
    result={}
    for i,axis in enumerate('xyz'):
        m=a.any(i);holes=ndimage.binary_fill_holes(m)&~m
        result[axis]=dict(projected_area=int(m.sum()),enclosed_air_pixels=int(holes.sum()))
    return dict(occupied=int(a.sum()),bounds=[[int(x),int(y)+1] for x,y in zip(pts.min(0),pts.max(0))],projection=result)

def figure(packet,out):
    axis,base,source=read_packet(packet,allow_unknown=True)
    w=760;h=235;img=Image.new('RGB',(w,h),'#f2f7f7');d=ImageDraw.Draw(img)
    items=[('Supplied source '+axis+'+',source[axis+'+']['mask'])]+[(f'Candidate {v}+',project(base,v+'+')>0) for v in 'xyz']
    for i,(label,m) in enumerate(items):
        rgb=np.zeros((N,N,3),np.uint8);rgb[:]=[222,234,235]
        rgb[m==255 if m.dtype!=bool else m]=[32,66,80]
        if m.dtype!=bool:rgb[m==128]=[232,182,87]
        xx=12+i*187;d.text((xx,12),label,fill='#193648')
        img.paste(Image.fromarray(rgb).resize((170,170),Image.Resampling.NEAREST),(xx,40))
    d.text((12,218),'Source: supplied mask only. Other views: candidate-only predictions, not reference evidence.',fill='#435e6b')
    img.save(out)

def parse_reply(a,reply,options,initial_axis):
    require(type(reply) is dict and reply.get('choice') in ['none',*options],'Invalid or unavailable request')
    if reply['choice']=='none':
        require(reply==dict(choice='none',status='declined'),'Invalid decline')
        return [],None
    sensor,view=reply['choice'].split(':')
    require(view in AXES and view[0]!=initial_axis and reply.get('status')=='fulfilled'
            and reply.get('calibration')==calibration(view),'Invalid source reply or calibration')
    v=np.array(reply['values'])
    require(v.shape==(N,N) and np.issubdtype(v.dtype,np.integer),'Bad source image')
    if sensor=='mask':
        require(reply['kind']=='trusted_binary_mask' and np.isin(v,[0,1]).all(),'Bad mask')
        samples=[]
    else:
        require(sensor=='range' and reply['kind']=='exact_calibrated_synthetic_first_hit' and ((v>=0)&(v<=N)).all(),'Bad range')
        samples=[dict(camera=view,pixel_xy=[x,y],code=int(v[y,x])) for y in range(N) for x in range(N)]
    return samples,(view,v>0)

def context(p,reply=None):
    axis,base,obs=read_packet(p/'packet',allow_unknown=True)
    initial=json.loads((p/'range.json').read_bytes())
    avail=json.loads((p/'availability.json').read_bytes())
    identity=input_identity(p)
    samples,other=parse_reply(base,reply,avail['options'],axis) if reply else ([],None)
    # Dedup same exact sample if initial range supplied a pixel of requested camera.
    by={}
    for s in [*initial['samples'],*samples]:
        k=(s['camera'],*s['pixel_xy'])
        require(k not in by or by[k]==s,'Conflicting repeated range sample')
        by[k]=s
    doc=dict(version=1,kind='exact_calibrated_synthetic_first_hit',samples=list(by.values()))
    identity=json_hash([identity,reply if reply is not None else dict(choice='none',status='declined')])
    ev=constraints(axis,base,obs,doc,identity)
    additional=None
    if other is not None:
        view,m=other;dim='xyz'.index(view[0]);fg=m[pixel_indices(view)];bg=~fg
        ev.free|=np.broadcast_to(np.expand_dims(bg,dim),base.shape)
        ev.protected|=base&np.expand_dims(fg&(base.sum(dim)==1),dim)
        ev.conflicts+=int((ev.free&ev.occupied).sum())+int((ev.foreground&ev.free.all('xyz'.index(axis))).sum())+int((fg&ev.free.all(dim)).sum())
        additional=(dim,fg,bg)
    return base,ev,additional

def mask_res(a,additional):
    if additional is None:return ()
    dim,fg,bg=additional;hit=a.any(dim)
    return hit&bg,~hit&fg

def verify(base,proposal,ev,additional):
    a,v=verify_proposal(base,proposal,ev)
    old=mask_res(base,additional);new=mask_res(a,additional)
    v['additional_before']=[int(x.sum()) for x in old]
    v['additional_after']=[int(x.sum()) for x in new]
    if any(np.any(y&~x) for x,y in zip(old,new)):
        v['reasons'].append('additional_mask_regression')
    v['eligible']=not v['reasons']
    return a,v

def menu(p,prior,hyp,reply):
    base,ev,extra=context(p,reply)
    variants=np.load(hyp/'variants.npy',allow_pickle=False)
    h=json.loads((hyp/'hypotheses.json').read_bytes())
    require(hash_grid(variants[0])==hash_grid(base),'Prior hypothesis mismatch')
    options=[('supported_all',(base&~ev.free)|ev.occupied),('subtract_only',base&~ev.free),('restore_only',base|ev.occupied)]
    options += [('hypothesis:'+r['id'],a) for r,a in zip(h['hypotheses'],variants) if r['id']!='no_change']
    rows=[];seen=set()
    for name,a in options:
        sig=hash_grid(a)
        if sig in seen or sig==hash_grid(base):continue
        seen.add(sig)
        count=int((a!=base).sum())
        if count>LIMIT:
            rows.append(dict(id=name,changed_cells=count,eligible=False,reasons=['patch_cell_budget_exceeded'],proposal=None,improvement=0));continue
        proposal=make_proposal(base,a,ev,name)
        result,v=verify(base,proposal,ev,extra)
        gain=sum(v['before'].values())-sum(v['after'].values())+sum(v['additional_before'])-sum(v['additional_after'])
        rows.append(dict(id=name,changed_cells=count,eligible=v['eligible'],reasons=v['reasons'],proposal=proposal,improvement=gain,verdict=v))
    return base,ev,extra,rows

def initial_dossier(initial,diagnostics,public):
    initial,diagnostics,public=map(Path,(initial,diagnostics,public))
    diagnostics.mkdir(parents=True,exist_ok=False);public.mkdir(parents=True,exist_ok=False)
    groups={};mapping={};stats={}
    for p in sorted(initial.iterdir()):
        k=p.name;g=initial_group(p)
        if g not in groups:
            diag=diagnostics/g;diag.mkdir()
            clearance(p/'packet',diag/'clearance');hypothesize(p/'packet',diag/'clearance',diag/'hyp')
            h=json.loads((diag/'hyp/hypotheses.json').read_bytes())
            avail=json.loads((p/'availability.json').read_bytes())
            base,ev,_,rows=menu(p,diag/'clearance',diag/'hyp',None)
            canonical=next((r for r in rows if r['id']=='supported_all' and r['eligible']),None)
            fixed=bool(canonical and not any(canonical['verdict']['after'].values()))
            entry=dict(group=g,initial_axis=h['observed_axis'],source_status=h['source_status'],
                       source_mask_counts=h['public_observation'],candidate=grid_stats(base),
                       range_sample_count=len(ev.samples),conflict_count=ev.conflicts,
                       availability=avail['options'],semantic_note=avail['semantic_note'],
                       candidate_features=h['features'],
                       camera_rankings=h['ranking'],recommendation=h['recommendation'],
                       initial_supported_patch_fixes_residuals=fixed,initial_eligible_edits=[r['id'] for r in rows if r['eligible']],
                       public_image=g+'.png')
            groups[g]=entry;figure(p/'packet',public/(g+'.png'))
            stats[g]=dict(diagnostic_hash=tree_hash(diag),input_identity=input_identity(p))
        mapping[k]=g
    write(public/'dossier.json',dict(version=1,phase='view_selection',groups=list(groups.values()),
          constraints='Candidate projections are not source observations. One source view or none. Semantic note is a prior. No truth or hidden views.'))
    write(diagnostics/'index.json',dict(mapping=mapping,groups=stats,public_hash=tree_hash(public)))
    return mapping

def choose_axis_note(note):
    m=re.search(r'\b([XYZ])-aligned\b',note);return m.group(1).lower() if m else None

def deterministic_view(g):
    if g['conflict_count'] or not g['availability'] or g['initial_supported_patch_fixes_residuals']:return 'none'
    note=choose_axis_note(g['semantic_note'])
    recommendation=g['recommendation']
    possible=g['availability']
    def on_axis(axis,primary=None):
        options=[x for x in possible if x.split(':')[1][0]==axis]
        if not options:return None
        return sorted(options,key=lambda x:(not x.startswith('range:'),x.split(':')[1]!=primary,x))[0]
    if note:
        preferred=on_axis(note,note+'+')
        if preferred:return preferred
    if recommendation:
        preferred=on_axis(recommendation['axis'],recommendation['primary_camera'])
        if preferred:return preferred
    if g['source_status'] in ('silhouette_disagreement','relief_disagreement','incomplete_observation'):
        axes=sorted({v.split(':')[1][0] for v in possible},key=lambda a:(-g['candidate']['projection'][a]['projected_area'],a))
        if axes:return on_axis(axes[0],axes[0]+'+')
    return 'none'

def choose_edits(rows):
    eligible=[r for r in rows if r['eligible']]
    return sorted(eligible,key=lambda r:(-r['improvement'],r['changed_cells'],r['id']))[0]['id'] if eligible else 'none'

def baseline(public,out,phase):
    doc=json.loads((Path(public)/'dossier.json').read_bytes())
    choices={g['group']:(deterministic_view(g) if phase=='view' else choose_edits(g['menu'])) for g in doc['groups']}
    write(Path(out),choices)

def freeze_views(initial,diagnostics,public,choice_file,out):
    initial,diagnostics,public,choice_file,out=map(Path,(initial,diagnostics,public,choice_file,out))
    idx=json.loads((diagnostics/'index.json').read_bytes());require(tree_hash(public)==idx['public_hash'],'Initial dossier changed')
    doc=json.loads((public/'dossier.json').read_bytes());groups={g['group']:g for g in doc['groups']}
    choices=json.loads(choice_file.read_bytes());require(set(choices)==set(groups),'View choice coverage mismatch')
    for g,c in choices.items():require(c in ['none',*groups[g]['availability']],'Invalid view choice or budget')
    for k,g in idx['mapping'].items():
        require(input_identity(initial/k)==idx['groups'][g]['input_identity'] and tree_hash(diagnostics/g)==idx['groups'][g]['diagnostic_hash'],'Initial input or diagnostic changed')
    write(out,{k:choices[g] for k,g in idx['mapping'].items()})

def stage2(initial,diagnostics,choices,replies,public,stage):
    initial,diagnostics,choices,replies,public,stage=map(Path,(initial,diagnostics,choices,replies,public,stage))
    idx=json.loads((diagnostics/'index.json').read_bytes());mapping=idx['mapping'];requests=json.loads(choices.read_bytes())
    require(set(requests)==set(mapping) and {x.stem for x in replies.iterdir()}==set(mapping),'Wrong source reply set')
    public.mkdir(parents=True,exist_ok=False);stage.mkdir(parents=True,exist_ok=False)
    groups={};rows={};mp={}
    for k,g in mapping.items():
        p=initial/k;rfile=replies/(k+'.json');reply=json.loads(rfile.read_bytes())
        require(reply['choice']==requests[k] and input_identity(p)==idx['groups'][g]['input_identity'] and tree_hash(diagnostics/g)==idx['groups'][g]['diagnostic_hash'],'Source selection changed')
        new=paired_group(p,rfile);mp[k]=new
        if new in groups:continue
        base,ev,extra,options=menu(p,diagnostics/g/'clearance',diagnostics/g/'hyp',reply)
        group=dict(group=new,initial_group=g,source_request=reply['choice'],source_status=reply['status'],conflict_count=ev.conflicts,
                   range_sample_count=len(ev.samples),new_source_axis=None if extra is None else 'xyz'[extra[0]],
                   menu=[{x:v for x,v in r.items() if x not in ('proposal','verdict')}|({'verdict_counts':{k:r['verdict'][k] for k in ('before','after','additional_before','additional_after')}} if r.get('verdict') else {}) for r in options])
        groups[new]=group
        entry=dict(group=new,initial_group=g,input_identity=input_identity(p),reply_hash=file_hash(rfile),options=options)
        write(stage/(new+'.json'),entry);rows[new]=file_hash(stage/(new+'.json'))
        if reply['status']=='fulfilled':
            v=np.array(reply['values']);img=Image.fromarray((v>0).astype('u1')*255)
            img.resize((256,256),Image.Resampling.NEAREST).save(public/(new+'.png'))
            group['public_source_image']=new+'.png'
    write(public/'dossier.json',dict(version=1,phase='edit_selection',groups=list(groups.values()),
        constraints='One selected menu proposal or none. Only eligible proposals pass common verifier; source images supplied by chosen sensor. No truth.'))
    write(stage/'index.json',dict(mapping=mp,rows=rows,public_hash=tree_hash(public),view_choices_sha256=file_hash(choices)))

def execute(initial,diagnostics,requests,replies,public,stage,choices,out):
    initial,diagnostics,requests,replies,public,stage,choices,out=map(Path,(initial,diagnostics,requests,replies,public,stage,choices,out))
    index=json.loads((stage/'index.json').read_bytes());prior=json.loads((diagnostics/'index.json').read_bytes())
    require(index['public_hash']==tree_hash(public) and index['view_choices_sha256']==file_hash(requests),'Stage or request changed')
    selected=json.loads(choices.read_bytes());require(set(selected)==set(index['rows']),'Edit choice coverage mismatch')
    out.mkdir(parents=True,exist_ok=False);receipt={}
    for k,g in index['mapping'].items():
        p=initial/k;old=prior['mapping'][k];rfile=replies/(k+'.json');reply=json.loads(rfile.read_bytes())
        require(file_hash(stage/(g+'.json'))==index['rows'][g],'Menu changed')
        entry=json.loads((stage/(g+'.json')).read_bytes())
        require(entry['initial_group']==old and input_identity(p)==entry['input_identity'] and file_hash(rfile)==entry['reply_hash'],'Input identity changed')
        base,ev,extra,opts=menu(p,diagnostics/old/'clearance',diagnostics/old/'hyp',reply)
        require(opts==entry['options'],'Menu did not reproduce')
        choice=selected[g];valid={r['id']:r for r in opts}
        require(choice=='none' or choice in valid,'Unknown edit or exceeds proposal budget')
        final=base.copy();journal=None
        if choice=='none':status='abstained'
        elif not valid[choice]['eligible']:status='rejected'
        else:
            proposal=valid[choice]['proposal'];a,verdict=verify(base,proposal,ev,extra)
            require(verdict['eligible'],'Inconsistent gate')
            final,journal=commit(base,proposal,ev)
            require(np.array_equal(a,final) and np.array_equal(rollback(final,journal),base) and np.array_equal(replay(base,journal,ev),final),'Rollback/replay failed')
            status='committed'
        dest=out/k;dest.mkdir();np.save(dest/'result.npy',final,allow_pickle=False)
        record=dict(version=1,initial_group=old,edit_group=g,input_identity=entry['input_identity'],reply_hash=entry['reply_hash'],
                    choice=choice,selected=valid.get(choice),status=status,journal=journal,base_sha256=hash_grid(base),
                    result_sha256=hash_grid(final),rollback_sha256=hash_grid(rollback(final,journal) if journal else final),
                    no_source_certification=True,menu_sha256=index['rows'][g])
        write(dest/'decision.json',record);receipt[k]=dict(output_sha256=digest(dest),input_identity=entry['input_identity'],reply_hash=entry['reply_hash'])
    write(out/'freeze.json',dict(version=1,edit_choices_sha256=file_hash(choices),view_choices_sha256=file_hash(requests),stage_sha256=tree_hash(stage),
          rows=receipt))
    return file_hash(out/'freeze.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('initial');[a.add_argument(x) for x in ('initial','diagnostics','public')]
    a=sub.add_parser('baseline');[a.add_argument(x) for x in ('public','out','phase')]
    a=sub.add_parser('freeze-views');[a.add_argument(x) for x in ('initial','diagnostics','public','choice_file','out')]
    a=sub.add_parser('stage2');[a.add_argument(x) for x in ('initial','diagnostics','choices','replies','public','stage')]
    a=sub.add_parser('execute');[a.add_argument(x) for x in ('initial','diagnostics','requests','replies','public','stage','choices','out')]
    a=p.parse_args();args=vars(a).copy();kind=args.pop('action');f={'initial':initial_dossier,'baseline':baseline,'freeze-views':freeze_views,'stage2':stage2,'execute':execute}[kind]
    result=f(**args)
    if kind=='execute':print(result)
