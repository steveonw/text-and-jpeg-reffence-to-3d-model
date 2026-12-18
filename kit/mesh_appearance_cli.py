"""Opt-in array mesh brush CLI. Outputs a new directory; never modifies inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from mesh_appearance import Guide, mesh, digest, paint, refine


def read_mesh(path):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'positions','faces','rgb'}:raise ValueError('expected positions, faces, rgb arrays')
        return mesh(z['positions'],z['faces'],z['rgb'])


def write_mesh(path,m):
    np.savez(path,positions=m.positions,faces=m.faces,rgb=m.rgb)


def load_guides(path):
    # Strict schema; local image arrays are explicitly supplied, not downloaded.
    rows=json.loads(Path(path).read_text());out=[]
    for row in rows:
        if set(row)!={'name','arrays','origin','right','down','toward','scale','centre'}:raise ValueError('invalid guide entry')
        p=Path(path).parent/row['arrays']
        with np.load(p,allow_pickle=False) as z:
            if set(z.files)!={'rgb','valid'}:raise ValueError('expected rgb, valid arrays')
            out.append(Guide(row['name'],z['rgb'],z['valid'],tuple(row['origin']),tuple(row['right']),tuple(row['down']),tuple(row['toward']),row['scale'],tuple(row['centre'])))
    return out


def commit(output,edit):
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    stage=Path(tempfile.mkdtemp(prefix='.mesh-brush-',dir=p.parent))
    try:
        write_mesh(stage/'before.npz',edit.before);write_mesh(stage/'after.npz',edit.after)
        receipt=dict(before_hash=edit.before_hash,after_hash=edit.after_hash,report=edit.report)
        if edit.parent_face is not None:np.save(stage/'parent_face.npy',edit.parent_face,allow_pickle=False);receipt['parent_face_sha256']=hashlib.sha256((stage/'parent_face.npy').read_bytes()).hexdigest()
        (stage/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        if digest(read_mesh(stage/'after.npz'))!=edit.after_hash or digest(read_mesh(stage/'before.npz'))!=edit.before_hash:raise ValueError('serialization changed arrays')
        if p.exists():raise FileExistsError(p)
        stage.rename(p)
    finally:
        if stage.exists():shutil.rmtree(stage)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='op',required=True)
    for name in ('refine','paint'):
        a=sub.add_parser(name);a.add_argument('source');a.add_argument('selection');a.add_argument('output')
        if name=='refine':
            a.add_argument('--max-edge',type=float,required=True);a.add_argument('--face-budget',type=int,default=250000);a.add_argument('--passes',type=int,default=8)
        else:
            a.add_argument('--guides',required=True);a.add_argument('--strength',type=float,default=1.);a.add_argument('--conflict',type=float,default=.12)
    a=sub.add_parser('rollback');a.add_argument('transaction');a.add_argument('output')
    opt=ap.parse_args(argv)
    if opt.op=='rollback':
        p=Path(opt.transaction);r=json.loads((p/'receipt.json').read_text());old=read_mesh(p/'before.npz');new=read_mesh(p/'after.npz')
        if digest(old)!=r['before_hash'] or digest(new)!=r['after_hash']:raise ValueError('transaction arrays changed')
        if 'parent_face_sha256' in r and hashlib.sha256((p/'parent_face.npy').read_bytes()).hexdigest()!=r['parent_face_sha256']:raise ValueError('parent provenance changed')
        with open(opt.output,'xb') as f:np.savez(f,positions=old.positions,faces=old.faces,rgb=old.rgb)
        return
    m=read_mesh(opt.source);selection=np.load(opt.selection,allow_pickle=False)
    if opt.op=='refine':e=refine(m,selection,opt.max_edge,face_budget=opt.face_budget,passes=opt.passes)
    else:e=paint(m,selection,load_guides(opt.guides),strength=opt.strength,conflict=opt.conflict)
    commit(opt.output,e)


if __name__=='__main__':main()
