"""Experimental review tool: choose signed rays, consume calibrated replies,
and export evidence-only verified occupancy. Never modifies input geometry.
The user is responsible for supplying trusted exact calibrated observations.
"""
import argparse
from pathlib import Path
import json,numpy as np
from fixture_views import AXES,write
from fixture_hypotheses import require
from fixture_edits import hash_grid,json_hash
from comparative_brush import KIND,load_case
from brush_certification import POLICIES,PREFIX,NEW,hypotheses,plan,review,ghost_arrays
from comparative_brush import context
ADAPTIVE=("staged",*NEW)

def read(p):return json.loads(Path(p).read_bytes())
def create(path,data):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def start(case,policy,views,out):
    _,b,_,s=load_case(case);v,i=hypotheses(b,s);r=plan(case,views,policy,v,i)
    create(out,r);return r
def check_initial(case,r):
    _,b,_,s=load_case(case);v,i=hypotheses(b,s)
    require(r==plan(case,r['available'],r['policy'],v,i),'Stale or changed initial measurement request')
    return v,i
def follow(case,initial,source,out):
    r=read(initial);v,i=check_initial(case,r)
    require(r['policy'] in ADAPTIVE,'Only adaptive policies use follow-up')
    z=read(source);require(set(z)=={'version','kind','samples'} and z['version']==1 and z['kind']==KIND,'Bad calibrated reply')
    require(len(z['samples'])==PREFIX,'Expected four source replies')
    q=plan(case,r['available'],r['policy'],v,i,r['rays'][:PREFIX],z['samples'])
    create(out,q);return q
def export(case,initial,source,out,followup=None,prefix_source=None):
    r=read(initial);v,i=check_initial(case,r);z=read(source)
    if followup is not None:
        require(r['policy'] in ADAPTIVE and prefix_source is not None,'Missing staged prefix')
        pref=read(prefix_source);require(pref.get('kind')==KIND and pref.get('version')==1 and len(pref['samples'])==PREFIX,'Bad staged prefix')
        require(z['samples'][:PREFIX]==pref['samples'],'Changed initial source readings')
        q=read(followup);require(q==plan(case,r['available'],r['policy'],v,i,r['rays'][:PREFIX],pref['samples']),'Stale follow-up plan');r=q
    require(z.get('kind')==KIND and z.get('version')==1 and len(z['samples']) in (0,PREFIX,len(r['rays'])),'Unexpected reply size or kind')
    require([{k:s[k] for k in ('camera','pixel_xy')} for s in z['samples']]==r['rays'][:len(z['samples'])],'Unexpected source reply coordinates')
    require(r['policy'] not in ADAPTIVE or len(z['samples'])<=PREFIX or followup is not None,'Full adaptive export requires frozen follow-up')
    a,d=review(case,z,v);b,e,s=context(case,z);layers=ghost_arrays(b,e,s,v);out=Path(out);out.mkdir(exist_ok=False)
    np.savez_compressed(out/'ghost_layers.npz',**layers)
    np.save(out/'verified.npy',a,allow_pickle=False);write(out/'review.json',dict(status='experimental_evidence_only',request_sha256=json_hash(r),range_sha256=json_hash(z),verified_sha256=hash_grid(a),review=d,variant_aliases=i['aliases']))
    return d
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('plan');a.add_argument('case',type=Path);a.add_argument('out',type=Path);a.add_argument('--policy',choices=POLICIES,default='certify_no_ghost');a.add_argument('--views',nargs='*',choices=list(AXES),default=list(AXES))
    b=s.add_parser('follow');b.add_argument('case',type=Path);b.add_argument('initial',type=Path);b.add_argument('prefix',type=Path);b.add_argument('out',type=Path)
    c=s.add_parser('review');c.add_argument('case',type=Path);c.add_argument('initial',type=Path);c.add_argument('source',type=Path);c.add_argument('out',type=Path);c.add_argument('--followup',type=Path);c.add_argument('--prefix',type=Path)
    x=p.parse_args()
    if x.cmd=='plan':r=start(x.case,x.policy,x.views,x.out);print(r['status'],len(r['rays']))
    elif x.cmd=='follow':r=follow(x.case,x.initial,x.prefix,x.out);print(r['status'],len(r['rays']))
    else:r=export(x.case,x.initial,x.source,x.out,x.followup,x.prefix);print(r['status'],r['verified']['choice'])
