"""09A.3: candidate-only cross-sections and confined square gauges. No answer key."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fixture_views import N, packet_digest, read_packet, write
from fixture_evidence import NAMES, trace

CAP = 24
AXES = 'xyz'


def atlas(candidate):
    """[axis, slice, u-boundary, v-boundary] even square width, capped at 24.

    Transverse axes are the remaining world axes in increasing XYZ order.
    A boundary c and radius r cover cells [c-r,c+r), no translation.
    """
    result = np.zeros((3, N, N+1, N+1), dtype='u1')
    for dim in range(3):
        sections = np.moveaxis(candidate, dim, 0)
        sums = np.pad(sections.astype('i4'), ((0,0),(1,0),(1,0))).cumsum(1).cumsum(2)
        for r in range(1, CAP//2+1):
            w = 2*r
            occupied = sums[:, w:, w:] - sums[:, :-w, w:] - sums[:, w:, :-w] + sums[:, :-w, :-w]
            dest = result[dim, :, r:N-r+1, r:N-r+1]
            dest[occupied == 0] = w
    return result


def sections(candidate, states):
    rows = {}
    for dim, axis in enumerate(AXES):
        solid = np.moveaxis(candidate, dim, 0)
        evidence = np.moveaxis(states, dim, 0)
        rows[axis] = [
            dict(index=i, world_center=(i+.5-N/2)/N, occupied=int(solid[i].sum()),
                 area_world2=int(solid[i].sum())/N**2,
                 evidence_cells={name:int((evidence[i] == code).sum()) for code,name in enumerate(NAMES)})
            for i in range(N)]
    return rows


def query(widths, *, axis, start, stop, center, bounds):
    """Measure a fixed straight corridor, not a path search or fit to source."""
    if axis not in AXES or len(axis) != 1 or type(start) is not int or type(stop) is not int or not 0 <= start < stop <= N:
        raise ValueError('Invalid axis or axial half-open range')
    if len(center) != 2 or len(bounds) != 2:
        raise ValueError('Expected two transverse boundary centers and two bounds')
    margins = []
    for c, b in zip(center, bounds):
        if len(b) != 2 or any(type(v) is not int for v in (c,*b)) or not 0 <= b[0] < c < b[1] <= N:
            raise ValueError('Center must be strictly inside its designated corridor')
        margins += [c-b[0], b[1]-c]
    if widths.shape != (3,N,N+1,N+1) or widths.dtype != np.uint8:
        raise ValueError('Invalid clearance atlas')
    dim = AXES.index(axis)
    corridor_cap = 2*min(CAP//2, *margins)
    profile = np.minimum(widths[dim,start:stop,center[0],center[1]], corridor_cap).astype(int).tolist()
    minimum = min(profile)
    return dict(axis=axis, transverse_axes=[v for v in AXES if v!=axis],
                axial_range=[start,stop], center_boundaries=list(center),
                corridor_bounds=[list(b) for b in bounds], cell_size_world=1/N,
                profile_cells=profile, width_cells=minimum, width_world=minimum/N,
                cap_cells=corridor_cap, capped=minimum==corridor_cap,
                bottleneck_indices=[start+i for i,v in enumerate(profile) if v==minimum],
                bottleneck_world_centers=[(start+i+.5-N/2)/N for i,v in enumerate(profile) if v==minimum])


def evidence_link(candidate, states, report, measurement):
    """Associate first failing gauge cells with the exact 09A.2 ray records.

    Quiet rays are absent from findings. Only named findings are associated;
    the candidate's physical blockage and source-evidence status remain separate.
    """
    dim = AXES.index(measurement['axis'])
    viewdim = AXES.index(report['direction_group'])
    c = measurement['center_boundaries']
    start,stop = measurement['axial_range']
    region = [slice(*b) for b in measurement['corridor_bounds']]
    region.insert(dim, slice(start,stop))
    region = tuple(region)
    states_here = states[region]
    counts = {name:int((states_here==i).sum()) for i,name in enumerate(NAMES)}
    blockers = []
    ray_origins = set()
    if not measurement['capped']:
        r = measurement['width_cells']//2+1
        for index in measurement['bottleneck_indices']:
            sl = [slice(v-r,v+r) for v in c]
            sl.insert(dim,slice(index,index+1))
            offset = np.array([v.start for v in sl])
            for pt in np.argwhere(candidate[tuple(sl)]) + offset:
                xyz = pt.tolist()
                origin = xyz.copy(); origin[viewdim]=0
                blockers.append(dict(xyz=xyz, constraint=NAMES[states[tuple(pt)]], ray_origin_xyz=origin))
                ray_origins.add(tuple(origin))
    # Include non-occupancy evidence for the whole corridor (e.g. missing rays).
    for f in report['findings']:
        coord = f['origin_xyz']
        if all(i==viewdim or sl.start<=coord[i]<sl.stop for i,sl in enumerate(region)):
            ray_origins.add(tuple(coord))
    linked = [f for f in report['findings'] if tuple(f['origin_xyz']) in ray_origins]
    return dict(source_status=report['status'], direction_group=report['direction_group'],
                corridor_evidence_cells=counts, first_failing_gauge_blockers=blockers,
                linked_09a2_findings=linked,
                interpretation='candidate measurement; no repair or source-clearance conclusion')


def sheet(candidate, states, report):
    """Nine fixed slices, explicitly labeled with XYZ grid indices."""
    im = Image.new('RGB',(956,1004),'#f3f5f7')
    d = ImageDraw.Draw(im)
    d.text((24,18),'09A.3  |  Candidate sections (not source depth)',fill='#182f45',font_size=24)
    colors = [(210,218,225),(240,244,247),(205,65,42),(246,196,75),(150,88,167),(115,142,160)]
    for dim,axis in enumerate(AXES):
        uv = [v.upper() for v in AXES if v!=axis]
        for j,k in enumerate((16,32,48)):
            a = np.take(candidate,k,axis=dim)
            s = np.take(states,k,axis=dim)
            rgb = np.array(colors,dtype='u1')[s]
            rgb[a & (s==0)] = (30,65,87)
            tile = Image.fromarray(rgb.transpose(1,0,2)[::-1]).resize((256,256),Image.Resampling.NEAREST)
            x,y=24+j*310,66+dim*304
            d.text((x,y),f'{axis.upper()}={k}  ({(k+.5-N/2)/N:+.5f} world)',fill='#182f45',font_size=16)
            im.paste(tile,(x,y+25))
            d.text((x,y+283),f'{uv[0]} →  |  {uv[1]} ↑  |  {int(a.sum())} occupied',fill='#182f45',font_size=14)
    d.text((24,982),'Dark: occupied  |  Red: observed excess  |  Gold: possible missing  |  Purple: conflict  |  Blue-gray: unseen',fill='#182f45',font_size=13)
    return im


def inspect(packet,out):
    packet,out = Path(packet),Path(out)
    if out.resolve().is_relative_to(packet.resolve()):
        raise ValueError('Output must be separate from packet')
    before=packet_digest(packet)
    _,candidate,_=read_packet(packet,allow_unknown=True)
    evidence,states,_=trace(packet)
    widths=atlas(candidate)
    report=dict(version=1,packet_sha256=before,candidate_sha256=evidence['candidate_sha256'],
                grid_min_world=[-.5]*3, cell_size_world=1/N, gauge_cap_cells=CAP,
                atlas_order=['axis','slice','u_boundary','v_boundary'],
                source_status=evidence['status'], rays=evidence['rays'],
                sections=sections(candidate,states))
    if before != packet_digest(packet) or evidence['packet_sha256']!=before:
        raise ValueError('Input changed during measurement')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'clearance.json',report)
    write(out/'evidence.json',evidence)
    np.save(out/'states.npy',states,allow_pickle=False)
    np.save(out/'atlas.npy',widths,allow_pickle=False)
    sheet(candidate,states,report).save(out/'sections.png')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    r=inspect(a.packet,a.out)
    print(json.dumps({k:r[k] for k in ('candidate_sha256','source_status','rays')},indent=2))
