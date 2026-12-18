"""Build reviewed examples from frozen 09A.3 outputs after scoring (not a blind inspector)."""
import argparse
import json
from pathlib import Path
import base64

import numpy as np
from fixture_views import grid,write
from fixture_clearance import evidence_link

ORDER=('intact','bridge','missing-thumb','solid','blind','through','offset-open','offset-thin-web','offset-throat')


def examples(root,frozen,report):
    rows=json.loads(Path(report).read_bytes())['cases']
    out=[]
    for label in ORDER:
        # Show controls when available; bridge, missing thumb, thin web are errors.
        key,row=max(((k,r) for k,r in rows.items() if r['candidate']==label),key=lambda item:item[1]['clean'])
        m=row['measurement'];dim='xyz'.index(m['axis'])
        a=grid(root/'inspect'/key/'candidate.npy')
        s=np.load(frozen/key/'states.npy',allow_pickle=False)
        e=json.loads((frozen/key/'evidence.json').read_bytes())
        links=evidence_link(a,s,e,m)
        # All slices in the query, indexed [slice,u,v]; state and candidate kept separate.
        start,stop=m['axial_range']
        cuts=np.moveaxis(a,dim,0)[start:stop].astype('u1')
        state=np.moveaxis(s,dim,0)[start:stop]
        raw=(cuts+2*state).ravel()
        changes=np.r_[0,np.flatnonzero(raw[1:]!=raw[:-1])+1,len(raw)]
        rle=bytearray()
        for start_i,end_i in zip(changes[:-1],changes[1:]):
            size=int(end_i-start_i)
            while size:
                n=min(size,255);rle.extend((n,int(raw[start_i])));size-=n
        encoded=base64.b64encode(rle).decode('ascii')
        out.append(dict(label=label,measurement=m,source_status=e['status'],
                        ray_counts=e['rays'],encoded=encoded,links=links,
                        candidate_sha256=e['candidate_sha256']))
    return out


def build(root,frozen,report,output):
    root,frozen,output=map(Path,(root,frozen,output))
    data=examples(root,frozen,report)
    template=Path(__file__).with_name('clearance_review.html').read_text()
    output.write_text(template.replace('/*DATA*/[]',json.dumps(data,separators=(',',':'))))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('frozen',type=Path);p.add_argument('report',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();build(a.root,a.frozen,a.report,a.output)
