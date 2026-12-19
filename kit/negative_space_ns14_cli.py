"""Read-only adaptive region receipt; no displacement or preview command."""
import argparse,json
from pathlib import Path
from negative_space_ns11 import load
from negative_space_ns12 import canonical,digest,need
from negative_space_ns13 import SceneIndex
from negative_space_ns14 import construct,verify,MAX_STATES,MAX_RADIUS_MULTIPLIER,MAX_PATCH

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='action',required=True)
    a=s.add_parser('construct');a.add_argument('source');a.add_argument('seed_face',type=int);a.add_argument('output')
    a.add_argument('--protected',type=int,nargs='*',default=[]);a.add_argument('--max-faces',type=int,default=MAX_PATCH)
    a.add_argument('--max-states',type=int,default=MAX_STATES);a.add_argument('--max-radius',type=float,default=MAX_RADIUS_MULTIPLIER)
    a=s.add_parser('verify');a.add_argument('source');a.add_argument('receipt');a.add_argument('expected_digest')
    a=p.parse_args();idx=SceneIndex(load(a.source))
    if a.action=='construct':
        r=construct(idx,a.seed_face,a.protected,max_faces=a.max_faces,max_states=a.max_states,max_radius=a.max_radius)
        with Path(a.output).open('xb') as f:f.write(canonical(r)+b'\n')
        print(r['status'],digest(r))
    else:
        r=json.loads(Path(a.receipt).read_bytes());need(digest(r)==a.expected_digest,'pinned receipt digest mismatch')
        verify(idx,r);print('Verified stationary region receipt; authorization false.')

if __name__=='__main__':main()
