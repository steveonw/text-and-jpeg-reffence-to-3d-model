"""09A.13 selective review of a 09A.12 frozen measurement plan.
Use brush_certify_cli plan/follow for acquisition; this exports a separate
verified result and diagnostics, never overwriting the candidate.
"""
import argparse,json
from pathlib import Path
import numpy as np
from fixture_views import write
from fixture_hypotheses import require
from fixture_edits import hash_grid,json_hash
from comparative_brush import KIND,context,candidates
from brush_certify_cli import check_initial,ADAPTIVE,read
from brush_certification import plan,PREFIX
from selective_brush import CAP,POLICIES,search

def export(case,initial,source,out,followup=None,prefix_source=None,policy='split',cap=CAP):
    r=read(initial);v,i=check_initial(case,r);z=read(source)
    require(type(z) is dict and set(z)=={'version','kind','samples'} and z['version']==1 and z['kind']==KIND and type(z['samples']) is list,'Bad exact reply schema')
    if followup is not None:
        require(r['policy'] in ADAPTIVE and prefix_source is not None,'Missing adaptive prefix')
        pref=read(prefix_source);require(set(pref)=={'version','kind','samples'} and pref['version']==1 and pref['kind']==KIND and len(pref['samples'])==PREFIX,'Bad prefix')
        require(z['samples'][:PREFIX]==pref['samples'],'Changed prefix source replies')
        q=read(followup);require(q==plan(case,r['available'],r['policy'],v,i,r['rays'][:PREFIX],pref['samples']),'Stale follow-up');r=q
    require(len(z['samples']) in (0,PREFIX,len(r['rays'])),'Unexpected source quota')
    require([{k:s[k] for k in ('camera','pixel_xy')} for s in z['samples']]==r['rays'][:len(z['samples'])],'Unrequested source coordinates')
    require(r['policy'] not in ADAPTIVE or len(z['samples'])<=PREFIX or followup is not None,'Full adaptive review requires frozen follow-up')
    b,e,s=context(case,z);a,rec=search(b,e,s,policy,cap)
    authority=b!=candidates(b,e,s)['all']
    if e.conflicts:authority[:]=False
    out=Path(out);require(not out.resolve().is_relative_to(Path(case).resolve()),'Separate output required')
    out.mkdir(exist_ok=False)
    np.save(out/'verified.npy',a,allow_pickle=False)
    np.savez_compressed(out/'selective_layers.npz',remove_committed=b&~a,add_committed=~b&a,remove_supported_uncommitted=b&authority&(a==b),add_supported_uncommitted=~b&authority&(a==b))
    write(out/'review.json',dict(status='experimental_evidence_only',request_sha256=json_hash(r),source_sha256=json_hash(z),verified_sha256=hash_grid(a),review=rec))
    return rec

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case',type=Path);p.add_argument('initial',type=Path);p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--followup',type=Path);p.add_argument('--prefix',type=Path);p.add_argument('--repair',choices=POLICIES,default='split');p.add_argument('--cap',type=int,default=CAP)
    x=p.parse_args();r=export(x.case,x.initial,x.source,x.out,x.followup,x.prefix,x.repair,x.cap);print(r['termination'],r['committed_cells'],r['unresolved_supported'])
