"""Read-only axial reference rim inspector. No preview, rollback or apply."""
import argparse,json
from pathlib import Path
import numpy as np
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest,need
from negative_space_ns21 import discover,verify

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='cmd',required=True)
    for c in ('inspect','verify'):
        q=subs.add_parser(c)
        for k in ('mesh','packet','plates','receipt'):q.add_argument('--'+k,type=Path,required=True)
        for k in ('source','packet'):q.add_argument('--expected-'+k,required=True)
        if c=='verify':q.add_argument('--expected-receipt',required=True)
    x=p.parse_args(argv);s=load(x.mesh);pk=json.loads(x.packet.read_bytes())
    need(s.source_sha256==x.expected_source and digest(pk)==x.expected_packet,'external input pin')
    with np.load(x.plates,allow_pickle=False) as z:
        need(set(z.files)=={'upper','lower_native','gray'},'plate inventory')
        a,b,g=z['upper'],z['lower_native'],z['gray']
    if x.cmd=='inspect':
        r=discover(s,pk,a,b,g)
        with x.receipt.open('xb') as f:f.write(canonical(r)+b'\n')
    else:verify(s,pk,a,b,g,json.loads(x.receipt.read_bytes()),x.expected_receipt);print('verified read-only candidate inventory')
    need(sha(x.mesh.read_bytes())==x.expected_source,'source changed')
if __name__=='__main__':main()
