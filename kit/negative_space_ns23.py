"""NS.23: bounded discrete registration before the unchanged NS.22 gates.

Independently supplied calibration marks, not a fit of object/hole pixels.
Translation-only orthographic model (integer native-camera pixels). No
interpolation, invented pixels, physical calibration proof or apply authority.
"""
import itertools
import numpy as np
from negative_space_ns12 import digest, need
from negative_space_ns21 import contract, packet, discover, UNKNOWN
from negative_space_ns22 import pinned, seal

MAX_SHIFT=4
MAX_MARK_ERROR=1.0
VIEWS=('upper','lower_native')
MODEL='integer_native_translation'

def anchors(shape):
    h,w=shape
    return [[int(round((w-1)*x)),int(round((h-1)*y))]
            for x,y in ((.13,.16),(.81,.19),(.17,.82),(.84,.79))]

def shift_image(im,dx,dy,fill):
    """Shift content right/down by signed native pixel integers, no wrapping."""
    need(type(dx)is int and type(dy)is int,'integer shift required')
    h,w=im.shape;out=np.full_like(im,fill)
    x0=max(0,-dx);x1=min(w,w-dx);y0=max(0,-dy);y1=min(h,h-dy)
    if x1>x0 and y1>y0:
        out[y0+dy:y1+dy,x0+dx:x1+dx]=im[y0:y1,x0:x1]
    return out

def alignment(p,cal,cpin):
    need(digest(cal)==cpin,'external calibration pin')
    need(isinstance(cal,dict) and set(cal)=={'schema','packet_sha256','model','views'} and cal['schema']=='ns23-calibration-v1'
         and cal['packet_sha256']==digest(p),'calibration packet binding')
    need(isinstance(cal['views'],dict) and set(cal['views'])==set(VIEWS),'calibration camera inventory')
    if cal['model']!=MODEL:return {},'unsupported camera model'
    results={}
    for view in VIEWS:
        records=cal['views'][view]
        need(isinstance(records,list) and len(records)==4,'calibration mark inventory')
        expected=anchors(p['shape']);measurements=[]
        for i,r in enumerate(records):
            need(isinstance(r,dict) and set(r)=={'index','reference_xy','observed_xy','uncertainty_px'}
                 and type(r['index'])is int and r['index']==i and r['reference_xy']==expected[i],'calibration mark identity')
            if r['observed_xy'] is None:
                need(r['uncertainty_px'] is None,'unavailable mark must be null')
                measurements.append(None);continue
            v=r['observed_xy'];u=r['uncertainty_px']
            need(isinstance(v,list) and len(v)==2 and all(type(x) in (int,float) and np.isfinite(x) for x in v)
                 and type(u) in (int,float) and np.isfinite(u) and 0<=u<=MAX_MARK_ERROR,'calibration mark bounds')
            need(0<=v[0]<p['shape'][1] and 0<=v[1]<p['shape'][0],'mark outside sensor')
            measurements.append((np.asarray(v)-expected[i],u))
        options=[]
        if all(m is not None for m in measurements):
            for dx,dy in itertools.product(range(-MAX_SHIFT,MAX_SHIFT+1),repeat=2):
                if all(np.max(abs(delta-[dx,dy]))<=u+1e-12 for delta,u in measurements):
                    options.append([dx,dy])
        results[view]=dict(options=options,missing=sum(m is None for m in measurements),
                           shift_xy=options[0] if len(options)==1 else None)
    if any(r['missing'] for r in results.values()):reason='calibration marks unavailable'
    elif any(not r['options'] for r in results.values()):reason='no common bounded integer translation'
    elif any(len(r['options'])!=1 for r in results.values()):reason='ambiguous calibration'
    else:reason=None
    return results,reason

def register(s,p,a,b,g,cal,cpin):
    contract(s,p,a,b,g)
    shifts,reason=alignment(p,cal,cpin)
    corrected=None
    if reason is None:
        ua,va=shifts['upper']['shift_xy'];ub,vb=shifts['lower_native']['shift_xy']
        aa=shift_image(a,-ua,-va,UNKNOWN);bb=shift_image(b,-ub,-vb,UNKNOWN)
        gg=shift_image(g,-ua,-va,0) # all newly exposed grayscale pixels have UNKNOWN mask
        pp=packet(s,p['origin'],p['basis'],p['scale'],p['viewport'],aa,bb,gg,p['lineage'],p['protected_faces'])
        corrected=(pp,aa,bb,gg)
    r=seal(dict(schema='ns23-registration-v1',source_sha256=s.source_sha256,raw_packet_sha256=digest(p),
        calibration_sha256=cpin,model=cal['model'],cameras=shifts,reason=reason,
        status='registered' if corrected else 'withheld',corrected_packet_sha256=digest(corrected[0]) if corrected else None,
        independent_directions=1,physical_evidence=False,authorized=False))
    return r,corrected

def verify_registration(s,p,a,b,g,cal,cpin,receipt,rpin):
    pinned(receipt,rpin)
    r,out=register(s,p,a,b,g,cal,cpin)
    need(r==receipt,'registration replay')
    return out
