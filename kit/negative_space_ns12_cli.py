"""Unapproved local GLB preview, verify, and rollback. No apply operation."""
import argparse,json
from pathlib import Path
from negative_space_ns11 import load
from negative_space_ns12 import canonical,digest,request,preview,verify,rollback

def read(p):return json.loads(Path(p).read_bytes())
def exclusive(p,b):
    with Path(p).open('xb') as f:f.write(b)
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['request','preview','verify','rollback'])
    p.add_argument('--mesh',required=True);p.add_argument('--proposal',required=True);p.add_argument('--request');p.add_argument('--response');p.add_argument('--expected-request');p.add_argument('--expected-response');p.add_argument('--preview-dir');p.add_argument('--out')
    a=p.parse_args(argv);s=load(a.mesh);prop=read(a.proposal)
    if a.command=='request':
        if not a.out:p.error('--out required')
        r=request(s,prop);exclusive(a.out,canonical(r)+b'\n');print(digest(r));return
    if not all((a.request,a.response,a.expected_request,a.expected_response,a.preview_dir)):p.error('request/response, expected digests and preview-dir required')
    req=read(a.request);resp=read(a.response);args=(s,prop,req,resp,a.expected_request,a.expected_response);d=Path(a.preview_dir)
    if a.command=='preview':
        receipt,blob=preview(*args);d.mkdir(parents=False,exist_ok=False)
        if blob is not None:exclusive(d/'candidate-unapproved.glb',blob)
        exclusive(d/'receipt.json',canonical(receipt)+b'\n');print(receipt['status']);return
    receipt=read(d/'receipt.json');path=d/'candidate-unapproved.glb';blob=path.read_bytes() if path.exists() else None
    if a.command=='verify':verify(*args,receipt,blob);print('Verified. Authorization false.');return
    if not a.out:p.error('--out required')
    exclusive(a.out,rollback(*args,receipt,blob));print('Exact source copy. Authorization false.')
if __name__=='__main__':main()
