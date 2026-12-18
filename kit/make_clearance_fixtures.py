"""Supervisor-only 09A.3 extensions; never distribute this to a blind inspector."""
import argparse
import json
from pathlib import Path
import numpy as np
from fixture_views import N,digest,save_views,write
from make_fixtures import generate


def create(root,seed):
    root=Path(root)
    generate(root,seed)
    path=root/'evaluate/index.json'
    index=json.loads(path.read_bytes())
    for row in index['cases'].values():
        if row['family']=='plate':
            row['probe']=dict(axis='z',start=21,stop=43,center=[32,32],bounds=[[20,44],[20,44]])
        else:
            row['probe']=dict(axis='y',start=38,stop=53,center=[33,32],bounds=[[21,45],[20,44]])
    # Offset bore with a larger decoy: a sliding gauge could escape the designated
    # passage. A one-cell floor closes only the intended bore.
    rng=np.random.default_rng(seed+330009)
    center=[int(rng.integers(39,43)),int(rng.integers(23,28))]
    x,y=center
    baffle=int(rng.integers(28,36))
    a=np.zeros((N,)*3,dtype=bool)
    a[8:56,8:56,20:44]=True
    a[x-4:x+4,y-4:y+4,20:44]=False
    a[12:24,34:46,20:44]=False
    thin=a.copy(); thin[x-4:x+4,y-4:y+4,baffle]=True
    tight=a.copy()
    tight[x-4:x+4,y-4:y+4,baffle:baffle+2]=True
    tight[x-2:x+2,y-2:y+2,baffle:baffle+2]=False
    probe=dict(axis='z',start=19,stop=45,center=center,bounds=[[x-6,x+6],[y-6,y+6]])
    for label,source,candidate in [('offset-open',a,a),('offset-thin-web',a,thin),('offset-throat',tight,tight)]:
        key=rng.bytes(8).hex()
        assert key not in index['cases']
        public=root/'inspect'/key
        private=root/'evaluate'/key
        save_views(public,source,'x')
        np.save(public/'candidate.npy',candidate,allow_pickle=False)
        save_views(private/'independent',source,'z')
        save_views(private/'sealed',source,'y')
        np.save(private/'truth.npy',source,allow_pickle=False)
        np.save(private/'delta.npy',candidate.astype('i1')-source,allow_pickle=False)
        index['cases'][key]=dict(family='offset',design='offset-throat' if label=='offset-throat' else 'offset-open',
            candidate=label,axes=dict(inspect='x',independent='z',sealed='y'),packet_sha256=digest(public),probe=probe)
    index['version']=2
    index['offset_parameters']=dict(center=center,baffle_section=baffle)
    write(path,index)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--seed',type=int,default=9303)
    a=p.parse_args();create(a.root,a.seed)
