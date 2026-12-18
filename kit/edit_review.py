"""Reviewer-only artifact: actual withheld synthetic truth and candidate images.
Do not publish generated full HTML; use edit_public_review.py for public counts.
"""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image
from fixture_views import grid,project
from check_edits import reconstruct


def png(a):
    f=BytesIO();Image.fromarray(a).save(f,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()


def mask(a,view):
    im=project(a,view)>0
    bg=np.zeros((64,64,3),np.uint8);bg[:]=[232,239,241];bg[im]=[34,64,79]
    return png(bg)


def delta(base,variant,view):
    a=project(base,view)>0;b=project(variant,view)>0
    img=np.zeros((64,64,3),np.uint8);img[:]=[232,239,241];img[a&b]=[34,64,79];img[a&~b]=[198,84,62];img[~a&b]=[2,151,130]
    return png(img)


def build(root,frozen,score,out):
    root,frozen,score,out=map(Path,(root,frozen,score,out))
    report=json.loads(score.read_bytes());cases=[]
    for k,r in report['cases'].items():
        before=grid(root/'inspect'/k/'candidate.npy');truth=grid(root/'evaluate'/k/'truth.npy')
        after=grid(frozen/k/'result.npy');j=json.loads((frozen/k/'journal.json').read_bytes())
        trials=[]
        for v,t in zip(j['trials'],r['trials']):
            if 'proposal' not in v:continue
            proposal=reconstruct(before,v['proposal'],j['evidence_sha256'])
            views={view:dict(before=mask(before,view),proposal=mask(proposal,view),delta=delta(before,proposal,view),
                              accepted=mask(after,view),truth=mask(truth,view)) for view in ('x+','y+','z+')}
            trials.append(dict(**t,views=views))
        cases.append(dict(case=r['case'],family=r['family'],design=r['design'],committed=r['committed'],
                          before=r['before_truth_error'],after=r['after_truth_error'],range_samples=r['range_samples'],
                          original_hash=j['base_sha256'],result_hash=j['result_sha256'],rollback_hash=j['rollback_sha256'],
                          trials=trials))
    cases.sort(key=lambda r:(not r['committed'],r['case'],r['design']))
    template=Path(__file__).with_name('edit_review.html').read_text()
    out.write_text(template.replace('/*DATA*/null',json.dumps(dict(summary=report['summary'],cases=cases),separators=(',',':'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','frozen','score','out'):p.add_argument(k,type=Path)
    a=p.parse_args();build(a.root,a.frozen,a.score,a.out)
