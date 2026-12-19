"""Read-only local occupancy/correspondence overlay and replay verification."""
import argparse,json
from pathlib import Path
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,need
from negative_space_ns17 import Source,analyze,verify
def read(p):return json.loads(Path(p).read_text())
def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='cmd',required=True)
    for cmd in ('inspect','verify'):
        p=sub.add_parser(cmd);p.add_argument('--mesh',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);p.add_argument('--expected-source',required=True)
        if cmd=='inspect':p.add_argument('--out',type=Path,required=True)
        else:p.add_argument('--receipt',type=Path,required=True);p.add_argument('--expected-receipt',required=True)
    x=ap.parse_args(argv);s=load(x.mesh);need(s.source_sha256==x.expected_source,'source pin')
    idx=Source(s);p=read(x.spec)
    if x.cmd=='inspect':
        r=analyze(idx,p)
        with x.out.open('xb') as f:f.write(canonical(r)+b'\n')
    else:verify(idx,p,read(x.receipt),x.expected_receipt);print('verified read-only receipt')
    need(sha(x.mesh.read_bytes())==s.source_sha256,'source changed')
if __name__=='__main__':main()
