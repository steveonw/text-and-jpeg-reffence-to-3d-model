"""Portable request and review CLI. Registry supplied out-of-band, independently
pinned by digest. Hash pinning is not real identity authentication. No apply.
"""
import argparse,json
from pathlib import Path
from negative_space_ns8 import digest,canonical
from negative_space_ns8_cli import read_packet,write_json
from negative_space_ns9 import plan,review,check,BUDGETS,POLICIES

def load(p):return json.loads(p.read_text())
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);s=parser.add_subparsers(dest="action",required=True)
    for mode in ("plan","review","verify"):
        p=s.add_parser(mode);p.add_argument("--packet",type=Path,required=True);p.add_argument("--journal",type=Path,required=True)
        if mode!="verify":p.add_argument("--out",type=Path,required=True)
        if mode=="plan":
            p.add_argument("--policy",choices=POLICIES,required=True);p.add_argument("--budget",choices=BUDGETS,type=int,required=True)
        else:
            for k in ("request","response","registry"):p.add_argument("--"+k,type=Path,required=True)
            p.add_argument("--expected-registry",required=True)
            if mode=="verify":p.add_argument("--review",type=Path,required=True)
    x=parser.parse_args(argv);p=read_packet(x.packet);j=load(x.journal)
    if x.action=="plan":write_json(x.out,plan(p,j,x.budget,x.policy));return
    reg=load(x.registry)
    if digest(reg)!=x.expected_registry:raise ValueError("out-of-band registry digest changed")
    r=review(p,j,load(x.request),load(x.response),reg)
    if x.action=="review":write_json(x.out,r)
    else:
        old=check(load(x.review),"ns9-review-v1")
        if canonical(old)!=canonical(r):raise ValueError("review does not replay")
        print(canonical(dict(verified=True,authorized=False,sha256=r["sha256"])))
if __name__=="__main__":main()
