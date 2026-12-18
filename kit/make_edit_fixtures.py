"""Evaluator-only 09A.5 fixture extension: independent sparse synthetic range data."""
import argparse
import json
from pathlib import Path
import numpy as np
from fixture_views import N, AXES, digest, project, save_views, write, manifest
from make_clearance_fixtures import create
from make_fixtures import hand


def sample_at(view, point, source):
    right,down,eye=AXES[view]
    def pixel(v):return int(point[abs(v)-1] if v>0 else N-1-point[abs(v)-1])
    x,y=pixel(right),pixel(down)
    return dict(camera=view,pixel_xy=[x,y],code=int(project(source,view)[y,x]))


def range_samples(source,candidate,view):
    """Only visible first-hit range changes, no hidden occupancy data."""
    a=project(source,view); b=project(candidate,view)
    return [dict(camera=view,pixel_xy=[int(x),int(y)],code=int(a[y,x]))
            for y,x in np.argwhere((a!=b)&(a!=0))]


def generate(root,seed):
    root=Path(root)
    create(root,seed)
    path=root/'evaluate/index.json'; idx=json.loads(path.read_bytes())
    rng=np.random.default_rng(seed+550019)
    observations=root/'measurements';observations.mkdir()
    for key in idx['cases']:
        write(observations/(key+'.json'),dict(version=1,kind='exact_calibrated_synthetic_first_hit',samples=[]))
        idx['cases'][key]['range_mode']='none'
    # An independently visible through-bore: the candidate has a thin web.
    x,y,z=np.ogrid[:N,:N,:N]
    cx=int(rng.integers(27,36));cy=int(rng.integers(27,36))
    block=(x>=12)&(x<52)&(y>=12)&(y<52)&(z>=24)&(z<40)
    hole=(x-cx)**2+(y-cy)**2<36
    bore=block&~hole
    web=bore|(block&hole&(z==32))
    # Missing one-cell boss sits on the top of the block. Same outline from Z;
    # front surface range resolves the location, not relief or a guessed volume.
    bx=int(rng.integers(18,23));by=int(rng.integers(19,24))
    boss=(x>=bx)&(x<bx+5)&(y>=by)&(y<by+6)&(z==40)
    boss_truth=bore|boss
    # Organic one-cell surface loss: clear a small visible front skin.
    intact=hand(int(rng.integers(11,17)))['intact']
    depth=project(intact,'z+'); removed=intact.copy()
    points=[]
    for yy,xx in np.argwhere(depth>0):
        xyz=(int(xx),int(N-1-yy),int(depth[yy,xx]-1))
        # index finger front surface, far from palm and other fingers
        if 15<=xyz[0]<=21 and 43<=xyz[1]<=48 and xyz[2]>0 and intact[xyz[0],xyz[1],xyz[2]-1]:
            removed[xyz]=False;points.append(xyz)
    assert len(points)>0
    variants=[
        ('mechanical','visible-bore','web',bore,web,'z',False),
        ('mechanical','boss','missing-boss-unmeasured',boss_truth,bore,'z',False),
        ('mechanical','boss','missing-boss-measured',boss_truth,bore,'z',True),
        ('organic','finger-surface','missing-skin-unmeasured',intact,removed,'z',False),
        ('organic','finger-surface','missing-skin-measured',intact,removed,'z',True),
        ('mechanical','boss-and-bore','mixed-measured',boss_truth,web,'z',True)]
    for family,design,label,source,candidate,axis,measured in variants:
        key=rng.bytes(8).hex();assert key not in idx['cases']
        public=root/'inspect'/key;private=root/'evaluate'/key
        save_views(public,source,axis);np.save(public/'candidate.npy',candidate,allow_pickle=False)
        save_views(private/'independent',source,'x');save_views(private/'sealed',source,'y')
        np.save(private/'truth.npy',source,allow_pickle=False)
        # Depth is an explicitly supplied source observation, not inferred from
        # relief or obtained from the withheld independent/sealed images.
        samples=range_samples(source,candidate,'z+') if measured else []
        if measured:assert samples
        write(observations/(key+'.json'),dict(version=1,kind='exact_calibrated_synthetic_first_hit',samples=samples))
        idx['cases'][key]=dict(family=family,design=design,candidate=label,
             axes=dict(inspect=axis,independent='x',sealed='y'),packet_sha256=digest(public),
             range_mode='measured' if measured else 'none')
    idx['version']=3;write(path,idx)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--seed',type=int,default=9505)
    a=p.parse_args();generate(a.root,a.seed)
