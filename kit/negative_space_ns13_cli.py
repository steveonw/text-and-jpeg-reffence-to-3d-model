"""File-based NS.13 guard/preview. Never overwrites an input or output."""
import argparse,json
from pathlib import Path
from negative_space_ns11 import load
from negative_space_ns13 import SceneIndex,request,preview,rollback,digest,canonical

def read(path):return json.loads(Path(path).read_bytes())
def write(path,raw):
    with Path(path).open('xb') as f:f.write(raw)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    for action in ('request','preview','rollback'):
        a=sub.add_parser(action);a.add_argument('source');a.add_argument('proposal')
        if action=='request':a.add_argument('output')
        else:
            for name in ('request','response','request_hash','response_hash','receipt','candidate'):a.add_argument(name)
            if action=='rollback':a.add_argument('output')
    a=p.parse_args();i=SceneIndex(load(a.source));p=read(a.proposal)
    if a.action=='request':
        q=request(i,p);write(a.output,canonical(q)+b'\n');print(digest(q))
    else:
        q,r=read(a.request),read(a.response)
        if a.action=='preview':
            rec,b=preview(i,p,q,r,a.request_hash,a.response_hash)
            # Preflight both destinations; partial output on OS errors remains
            # unapproved and cannot be replayed without matching receipt.
            if Path(a.receipt).exists() or Path(a.candidate).exists():raise FileExistsError('reserved output already exists')
            if b is not None:write(a.candidate,b)
            write(a.receipt,canonical(rec)+b'\n');print(rec['status'])
        else:
            rec=read(a.receipt);b=Path(a.candidate).read_bytes() if Path(a.candidate).exists() else None
            write(a.output,rollback(i,p,q,r,a.request_hash,a.response_hash,rec,b));print('exact source restored')
if __name__=='__main__':main()
