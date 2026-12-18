"""Experimental comparative brush command-line review/export tool.

Run on a public 64^3 brush case (packet/ + stroke.json). Optional range document
must come from a trusted calibrated source; never provide candidate-rendered
or inferred depths as measurements. Creates a fresh review directory, does
not mutate source geometry or production meshes.
"""
import argparse
from pathlib import Path
import numpy as np
from fixture_views import write,grid
from fixture_raster import mesh
from fixture_edits import hash_grid,rollback
from fixture_hypotheses import require
from comparative_brush import METHODS,KIND,context,read,suggest,verified,preview,undo_preview

def export_obj(path,a):
    v,f=mesh(a)
    edges=f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    _,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    with path.open('w',encoding='ascii',newline='\n') as text:
        text.write('# CPU3D experimental voxel surface review; see receipt.json\n')
        np.savetxt(text,v,fmt='v %.8g %.8g %.8g');np.savetxt(text,f+1,fmt='f %d %d %d')
    return dict(vertices=len(v),triangles=len(f),non_two_incidence_edges=int((counts!=2).sum()))

def run(case,out,method='caliper',range_file=None,objs=False):
    require(method in METHODS,'Invalid method');case=Path(case);out=Path(out)
    doc=dict(version=1,kind=KIND,samples=[]) if range_file is None else read(range_file)
    b,e,s=context(case,doc);raw,profile=suggest(b,s,method)
    verified_grid,v=verified(b,e,s,raw);preview_grid,p=preview(b,raw,e,s)
    out.mkdir(parents=True,exist_ok=False)
    arrays=dict(original=b,verified=verified_grid,inferred_preview=preview_grid)
    for name,a in arrays.items():np.save(out/(name+'.npy'),a,allow_pickle=False)
    record=dict(status='experimental_review_only',method=method,stroke=s,evidence_sha256=e.identity,
      original_sha256=hash_grid(b),hashes={k:hash_grid(a) for k,a in arrays.items()},profile=profile,
      verified=v,preview=p,mesh_review={})
    if objs:
        for name,a in arrays.items():record['mesh_review'][name]=export_obj(out/(name+'.obj'),a)
    write(out/'receipt.json',record)
    return record

def undo(folder,kind,out):
    require(kind in ('verified','inferred_preview'),'Invalid revision type')
    folder=Path(folder);out=Path(out);r=read(folder/'receipt.json');a=grid(folder/(kind+'.npy'))
    require(hash_grid(a)==r['hashes'][kind],'Changed review grid')
    j=r['verified' if kind=='verified' else 'preview']['journal']
    if j is not None:a=rollback(a,j) if kind=='verified' else undo_preview(a,j)
    require(hash_grid(a)==r['original_sha256'],'Failed exact undo')
    require(not out.exists(),'Undo destination exists')
    with out.open('xb') as f:np.save(f,a,allow_pickle=False)
    return a

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('run');a.add_argument('case',type=Path);a.add_argument('out',type=Path);a.add_argument('--method',choices=METHODS,default='caliper');a.add_argument('--range-doc',type=Path);a.add_argument('--obj',action='store_true')
    u=sub.add_parser('undo');u.add_argument('folder',type=Path);u.add_argument('kind',choices=('verified','inferred_preview'));u.add_argument('out',type=Path)
    x=p.parse_args()
    if x.command=='run':
        r=run(x.case,x.out,x.method,x.range_doc,x.obj);print('Review only:',r['verified']['choice'],r['preview']['status'])
    else:undo(x.folder,x.kind,x.out);print('Original grid restored exactly')
