"""NS.15 source-bound smoothing; separate external calibration and range reply.
Outputs exclusively created; no apply or automatic acquisition command."""
import argparse,json
from pathlib import Path
from negative_space_ns11 import load
from negative_space_ns12 import canonical,digest
from negative_space_ns13 import SceneIndex
from negative_space_ns15 import analyze,prepare,transfer,restore

def read(p):return json.loads(Path(p).read_bytes())
def write(p,b):
    with Path(p).open('xb') as f:f.write(b)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    for action in ('analyze','request','preview','rollback'):
        a=sub.add_parser(action)
        for name in ('source','region','region_hash'):a.add_argument(name)
        if action=='analyze':a.add_argument('output');continue
        for name in ('analysis','analysis_hash'):a.add_argument(name)
        if action=='request':a.add_argument('calibration');a.add_argument('output');continue
        for name in ('packet','packet_hash','response','response_hash','receipt','candidate'):a.add_argument(name)
        if action=='rollback':a.add_argument('output')
    a=p.parse_args();idx=SceneIndex(load(a.source));r=read(a.region)
    if a.action=='analyze':
        x=analyze(idx,r,a.region_hash);write(a.output,canonical(x)+b'\n');print(x['status'],digest(x));return
    x=read(a.analysis)
    if a.action=='request':
        cal=read(a.calibration);q=prepare(idx,r,x,a.region_hash,a.analysis_hash,cal['directions'],cal['families']);write(a.output,canonical(q)+b'\n');print(digest(q));return
    q=read(a.packet);s=read(a.response);args=(idx,r,x,q,s,a.region_hash,a.analysis_hash,a.packet_hash,a.response_hash)
    if a.action=='preview':
        if Path(a.receipt).exists() or Path(a.candidate).exists():raise FileExistsError('output exists')
        rec,b=transfer(*args)
        if b is not None:write(a.candidate,b)
        write(a.receipt,canonical(rec)+b'\n');print(rec['status'])
    else:
        rec=read(a.receipt);b=Path(a.candidate).read_bytes() if Path(a.candidate).exists() else None
        write(a.output,restore(*args,rec,b));print('Exact original source restored')
if __name__=='__main__':main()
