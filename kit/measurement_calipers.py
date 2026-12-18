"""Development-only comparative cross-section calipers. No edits or source truth.
All lengths are in grid cells. Paired components are candidate donors, not verified anatomy.
"""
import numpy as np
from scipy import ndimage as ndi

def profile(grid,axis=1,across=0):
    if grid.ndim!=3 or grid.dtype!=bool or axis not in range(3) or across not in range(3) or axis==across:
        raise ValueError('Expected Boolean volume and distinct axes')
    depth=next(i for i in range(3) if i not in (axis,across))
    a=grid.transpose(axis,across,depth);rows=[]
    for i,section in enumerate(a):
        labels,n=ndi.label(section);row=dict(section=i,provenance='candidate_only',state='unresolved')
        if n==2:
            pts=sorted([np.argwhere(labels==j) for j in (1,2)],key=lambda p:p[:,0].mean())
            lo=[p.min(0) for p in pts];hi=[p.max(0)+1 for p in pts]
            gap=int(lo[1][0]-hi[0][0])
            if gap>0:
                row.update(state='two_separated_parts',gap=gap,centres=[p.mean(0).tolist() for p in pts],
                    widths=[int(h[0]-l[0]) for l,h in zip(lo,hi)],thicknesses=[int(h[1]-l[1]) for l,h in zip(lo,hi)])
        rows.append(row)
    return rows

def estimate(rows,section,max_span=8):
    if not 0<=section<len(rows) or max_span<2:raise ValueError('Invalid section or span')
    current=rows[section]
    if current['state']=='two_separated_parts':return current.copy()
    before=[r for r in rows[:section] if r['state']=='two_separated_parts']
    after=[r for r in rows[section+1:] if r['state']=='two_separated_parts']
    unknown=dict(section=section,state='unresolved',provenance='no_bracketing_donors')
    if not before or not after:return unknown
    l,r=before[-1],after[0];span=r['section']-l['section']
    if span>max_span:return unknown
    # Reject obvious mismatched donors; no claim that compatible donors are healthy.
    if np.max(np.abs(np.asarray(l['centres'])-r['centres']))>span*2:return unknown
    t=(section-l['section'])/span
    out=dict(section=section,state='hypothesis_only',provenance='interpolated_candidate_donors',donors=[l['section'],r['section']])
    for key in ('gap','centres','widths','thicknesses'):
        out[key]=((1-t)*np.asarray(l[key])+t*np.asarray(r[key])).tolist()
    return out

def development_demo():
    # Deliberately known development profile: taper and lateral lean, not a fresh trial.
    shape=np.zeros((32,24,16),bool)
    for y in range(3,21):
        shift=y//6;w=8-y//4
        shape[3+shift:3+shift+w,y,3:9]=True
        shape[19+shift:19+shift+w,y,4:11]=True
    clean=profile(shape);dirty=shape.copy();dirty[8:23,10:14,5:8]=True
    rows=profile(dirty);cases=[]
    for i in range(10,14):
        e=estimate(rows,i);cases.append(dict(section=i,actual_gap=clean[i]['gap'],estimate=e,
                 constant_left_gap=rows[9]['gap']))
    return dict(cases=cases,interpolation_mae=sum(abs(x['estimate']['gap']-x['actual_gap']) for x in cases)/len(cases),
        constant_left_mae=sum(abs(x['constant_left_gap']-x['actual_gap']) for x in cases)/len(cases),
        palm_boundary=estimate(rows,0),edits=0)
