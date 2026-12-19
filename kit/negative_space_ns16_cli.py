"""Bounded lattice add/remove CLI; plan, preview, verify, rollback-to-copy.
No apply or overwrite. Inputs must be independently pinned; geometry is
conditional even with matching hashes and two declared range lineages.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from negative_space_ns8 import canonical,digest
from negative_space_ns8_cli import read_packet,write_json
from negative_space_ns10 import Mesh,validate,mesh_hash
from negative_space_ns10_cli import read_mesh,read_spec,atomic_dir
from negative_space_ns16 import proposal,plan,preview,verify

def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_candidate(path,m,r):
    with Path(path).open('xb') as f:
        np.savez_compressed(f,positions=m.positions,faces=m.faces,rgb=m.rgb,material=m.material,
            manifest=np.array(canonical(dict(schema='ns16-preview-mesh-v1',receipt=r['sha256'],mesh=mesh_hash(m),authorized=False))))
def read_candidate(path,r):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'positions','faces','rgb','material','manifest'}:raise ValueError('candidate arrays')
        m=validate(Mesh(z['positions'],z['faces'],z['rgb'],z['material']))
        if json.loads(str(z['manifest']))!=dict(schema='ns16-preview-mesh-v1',receipt=r['sha256'],mesh=mesh_hash(m),authorized=False):raise ValueError('candidate metadata')
    return m

def rollback_to_copy(source,destination,expected_source):
    # Call only after complete preview replay and pinned receipt verification.
    raw=Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_source:raise ValueError('source changed')
    with Path(destination).open('xb') as f:f.write(raw)
    if sha(destination)!=expected_source:raise ValueError('rollback copy mismatch')

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='cmd',required=True)
    for cmd in ('plan','preview','verify','rollback'):
        p=sub.add_parser(cmd)
        for k in ('mesh','spec','packet'):p.add_argument('--'+k,type=Path,required=True)
        p.add_argument('--expected-source',required=True)
        if cmd=='plan':p.add_argument('--brush',type=Path,required=True)
        else:
            for k in ('plan-dir','response','registry'):p.add_argument('--'+k,type=Path,required=True)
            for k in ('expected-registry','expected-response','expected-request'):p.add_argument('--'+k,required=True)
            if cmd in ('verify','rollback'):
                p.add_argument('--preview-dir',type=Path,required=True);p.add_argument('--expected-receipt',required=True)
        if cmd!='verify':p.add_argument('--out',type=Path,required=True)
    x=ap.parse_args(argv)
    if x.mesh.suffix.lower()!='.npz' or sha(x.mesh)!=x.expected_source:raise ValueError('source pin changed; only original lossless NPZ supported')
    m,s,p=read_mesh(x.mesh),read_spec(x.spec),read_packet(x.packet)
    if x.cmd=='plan':
        b=proposal(m,s,p,read(x.brush));q=plan(m,s,p,b)
        def writer(d):write_json(d/'brush.json',b);write_json(d/'request.json',q)
        atomic_dir(x.out,writer);return
    b=read(x.plan_dir/'brush.json');q=read(x.plan_dir/'request.json');rs=read(x.response);trust=read(x.registry)
    if q['sha256']!=x.expected_request or rs['sha256']!=x.expected_response:raise ValueError('request/response pin changed')
    args=(m,s,p,b,q,rs,trust,x.expected_registry)
    if x.cmd=='preview':
        r,c=preview(*args)
        def writer(d):
            write_json(d/'receipt.json',r)
            if c is not None:write_candidate(d/'candidate.npz',c,r)
        atomic_dir(x.out,writer);return
    r=read(x.preview_dir/'receipt.json');path=x.preview_dir/'candidate.npz'
    if r['sha256']!=x.expected_receipt:raise ValueError('receipt pin changed')
    c=read_candidate(path,r) if path.exists() else None
    verify(*args,r,c)
    if x.cmd=='verify':print(canonical(dict(verified=True,authorized=False,receipt=r['sha256'])));return
    rollback_to_copy(x.mesh,x.out,x.expected_source)
if __name__=='__main__':main()
