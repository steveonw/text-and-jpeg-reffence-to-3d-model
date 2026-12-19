"""Dense conforming trim/stitch preview with local geometric-normal transfer.
Only geometric, packed float32 normals inside a fully scoped incident-face
halo may change. No tangent/normal-map rebake, apply or sensor authorization.
"""
import numpy as np
from negative_space_ns11 import sha
from negative_space_ns12 import need,canonical
from negative_space_ns13 import packed,NORMAL_COS
import negative_space_ns18 as parent

MAX_SOURCE=1_000_000

def contract(s,p):
    need(len(s.faces)<=MAX_SOURCE and len(s.positions)<=MAX_SOURCE,'dense source cap')
    need(len(s.parts)==1,'one rigid indexed primitive required')
    at=s.parts[0].attrs
    need('NORMAL' in at and at['NORMAL'].dtype==np.dtype('<f4') and at['NORMAL'].shape==(len(s.positions),3),'packed float32 NORMAL required')
    packed(s,'NORMAL')
    need(np.isfinite(at['NORMAL']).all(),'nonfinite source normals')
    return parent.contract(s,p,source_limit=MAX_SOURCE,allow_normal=True)

def local_geometric(v,f,vertices):
    """All incident faces, area weighting; sorted IDs, no truncation at ROI."""
    vertices=np.asarray(vertices,dtype=np.int64)
    use=np.zeros(len(v),bool);use[vertices]=True
    face_ids=np.flatnonzero(use[f].any(1))
    fs=f[face_ids];t=v[fs];area=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    sums=np.zeros((len(vertices),3),float)
    for j in range(3):
        keep=use[fs[:,j]]
        np.add.at(sums,np.searchsorted(vertices,fs[keep,j]),area[keep])
    l=np.linalg.norm(sums,axis=1)
    need(np.isfinite(l).all() and (l>0).all(),'zero or nonfinite refreshed normal')
    return sums/l[:,None],face_ids

def transfer(s,idx,patch,protected,touched,loop,v,f,attrs):
    original=s.parts[0].attrs['NORMAL'];nv=len(original)
    touched_vertices=np.unique(s.faces[touched])
    true=idx.normal[touched_vertices];old=original[touched_vertices].astype(float)
    lengths=np.linalg.norm(old,axis=1)
    dot=np.sum(old*true,axis=1)/np.where(lengths>0,lengths,1.)
    need((abs(lengths-1)<1e-4).all() and (dot>=NORMAL_COS).all(),'authored or non-area-weighted normal in touched region')
    referenced=np.bincount(f.ravel(),minlength=len(v))>0
    old_ids=touched_vertices[referenced[touched_vertices]]
    new_ids=np.arange(nv,len(v))
    need(referenced[new_ids].all(),'unreferenced new normal')
    affected=np.r_[old_ids,new_ids]
    geom,incident=local_geometric(v,f,affected)
    new=geom.astype('<f4')
    # Stationary original vertices are only refreshed if the actual stored
    # geometric normal materially differs. Numerical roundoff does not force
    # writes to outer-loop vertices.
    previous=original[old_ids]
    changed=old_ids[(np.abs(new[:len(old_ids)].astype(float)-previous)>2e-7).any(1)]
    mask=np.zeros(nv,bool);mask[changed]=True
    support=np.flatnonzero(mask[s.faces].any(1))
    need(np.isin(support,patch).all() and not np.isin(changed,loop).any(),'normal incident halo outside patch')
    need(not np.isin(support,protected).any(),'protected normal incident halo')
    a=attrs['NORMAL']
    a[changed]=new[np.searchsorted(affected,changed)]
    a[new_ids]=new[len(old_ids):]
    need(np.array_equal(a[:nv][~mask],original[~mask]),'protected original normals changed')
    return dict(method='area_weighted_full_incidence',source_touched_vertices=touched_vertices.tolist(),
                refreshed_original_vertices=changed.tolist(),new_normal_vertices=new_ids.tolist(),
                original_support_faces=support.tolist(),candidate_incident_faces=incident.tolist(),
                unchanged_original_normals=int(nv-len(changed)),unreferenced_original_normals=int((~referenced[:nv]).sum()),
                source_min_normal_cos=float(dot.min()),authorized=False)

def build(s,p):
    return parent.build(s,p,contract_fn=contract,normal_policy=transfer,preview_key='ns19_preview')

def request(s,p,model=None):
    return parent.request(s,p,model,build_fn=build,request_schema='ns19-range-request-v1')

def preview(s,p,q,res,expected_q,expected_res):
    return parent.preview(s,p,q,res,expected_q,expected_res,build_fn=build,request_fn=request,
                          response_schema='ns19-range-response-v1',receipt_schema='ns19-preview-v1')

def verify(s,p,q,res,qpin,rpin,receipt,candidate,expected):
    need(receipt.get('sha256')==expected,'receipt pin')
    r,raw=preview(s,p,q,res,qpin,rpin)
    need(canonical(r)==canonical(receipt) and raw==candidate,'preview replay mismatch')
    return s.raw
