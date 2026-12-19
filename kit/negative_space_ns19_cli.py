"""Dense trim/stitch normal-preserving preview CLI. No apply, overwrite, or mesh
authorization. Every preview and rollback requires independent external pins.
"""
import argparse,json
from pathlib import Path
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest,need
from negative_space_ns10_cli import atomic_dir
from negative_space_ns19 import request,preview,verify

def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):
    with Path(p).open('xb') as f:f.write(canonical(x)+b'\n')
def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);subs=ap.add_subparsers(dest='cmd',required=True)
    for cmd in ('plan','preview','verify','rollback'):
        p=subs.add_parser(cmd);p.add_argument('--mesh',type=Path,required=True);p.add_argument('--proposal',type=Path,required=True)
        p.add_argument('--expected-source',required=True)
        if cmd!='plan':
            for x in ('request','response'):p.add_argument('--'+x,type=Path,required=True)
            for x in ('expected-request','expected-response'):p.add_argument('--'+x,required=True)
        if cmd in ('verify','rollback'):
            p.add_argument('--preview-dir',type=Path,required=True);p.add_argument('--expected-receipt',required=True)
        if cmd!='verify':p.add_argument('--out',type=Path,required=True)
    x=ap.parse_args(argv);s=load(x.mesh);need(s.source_sha256==x.expected_source,'external source pin')
    p=read(x.proposal)
    if x.cmd=='plan':write(x.out,request(s,p))
    else:
        q,res=read(x.request),read(x.response);args=(s,p,q,res,x.expected_request,x.expected_response)
        if x.cmd=='preview':
            r,raw=preview(*args)
            def writer(d):
                write(d/'receipt.json',r)
                if raw is not None:
                    with (d/'candidate.glb').open('xb') as f:f.write(raw)
            atomic_dir(x.out,writer)
        else:
            r=read(x.preview_dir/'receipt.json');path=x.preview_dir/'candidate.glb';raw=path.read_bytes() if path.exists() else None
            original=verify(*args,r,raw,x.expected_receipt)
            if x.cmd=='rollback':
                with x.out.open('xb') as f:f.write(original)
                need(sha(x.out.read_bytes())==x.expected_source,'rollback copy mismatch')
            else:print('verified unapproved receipt; authorization false')
    need(sha(x.mesh.read_bytes())==x.expected_source,'source changed')
if __name__=='__main__':main()
