"""Bounded conforming signed height-graph trim/stitch preview, not a general
Boolean. Original source bytes, inactive accessors and vertex prefixes are
preserved; no apply command. Synthetic range gate, no real acquisition.
"""
from collections import Counter,defaultdict
import copy,struct,math
import numpy as np
from negative_space_ns11 import sha,topology
from negative_space_ns12 import need,arr,frame,ids,disk,canonical,digest,cross2,EPS
from negative_space_ns13 import clear_prism,RayIndex
from negative_space_ns17 import Source,link_audit

MAX_PATCH=512
MAX_SOURCE=100000
MAX_NEW=4096
MAX_REQUEST=2048
MARGIN=EPS*4
TOL=5*EPS
SCHEMA={'source_sha256','origin','basis','scale','patch_faces','protected_faces','center','radius','shape','delta','directions','families'}

def sign_field(q,p):
    u=q[:,:2]-np.asarray(p['center'])
    r=np.linalg.norm(u,axis=1) if p['shape']=='round' else abs(u).max(1)
    return p['radius']-r

def contract(s,p,*,source_limit=MAX_SOURCE,allow_normal=False):
    need(isinstance(p,dict) and set(p)==SCHEMA,'proposal schema')
    need(p['source_sha256']==s.source_sha256,'source pin')
    need(len(s.faces)<=source_limit and len(s.positions)<=source_limit,'source cap')
    idx=Source(s);need(idx.valid,'invalid source indexed topology')
    part=s.parts[0];at=part.attrs
    need(all(k=='POSITION' or (allow_normal and k=='NORMAL') or k.startswith(('TEXCOORD_','COLOR_')) for k in at),'normal/tangent/custom transfer unsupported')
    need(not any('normalTexture' in m for m in s.document.get('materials',[])),'normal map transfer unsupported')
    need(all(a.dtype.kind=='f' or (a.dtype.kind=='u' and s.document['accessors'][part.accessor_ids[k]].get('normalized')) for k,a in at.items()),'attribute encoding')
    o,b=frame(p);scale=p['scale'];radius=p['radius'];delta=p['delta']
    need(type(scale) in (int,float) and np.isfinite(scale) and 1e-8<=scale<=1e5,'scale bounds')
    need(type(radius) in (int,float) and np.isfinite(radius) and .05<=radius<=2,'radius bounds')
    need(type(delta) in (float,int) and np.isfinite(delta) and MARGIN<abs(delta)<=.25,'signed delta bounds')
    need(p['shape'] in ('round','square'),'brush shape')
    arr(p['center'],(2,),'brush center')
    q=(s.positions-o)@b/scale;need(np.isfinite(q).all() and abs(q).max()<1e5,'frame bounds')
    patch=ids(p['patch_faces'],len(s.faces),'patch faces');need(1<=len(patch)<=MAX_PATCH,'patch budget')
    patch=np.sort(patch);protected=ids(p['protected_faces'],len(s.faces),'protected faces')
    used,loop,interior,poly,dv,ln=disk(q,s.faces,patch)
    for i,neigh in zip(used,idx.tree.query_ball_point(s.positions[used],scale*EPS)):
        need(all(j==i for j in neigh),'coincident or near-coincident seam')
    val=sign_field(q,p)
    need(np.all((abs(val[used])>=MARGIN)|(val[used]==0)),'near cut threshold')
    need((val[loop]<-MARGIN).all(),'brush touches patch boundary')
    need((val[used]>0).any(),'no positive brush support')
    d=arr(p['directions'],(2,3),'two directions')
    need(np.allclose(np.linalg.norm(d,axis=1),1,atol=1e-9,rtol=0) and abs(d[0]@d[1])<.95 and (d@b[:,2]>.5).all(),'independent nonopposite directions')
    fam=p['families'];need(isinstance(fam,list) and len(fam)==2 and all(isinstance(x,str) and 0<len(x)<=80 for x in fam) and len(set(fam))==2,'distinct declared lineages')
    return idx,q,val,patch,protected,used,loop,poly,dv,ln,o,b,scale

def directed_edges(fs):
    d=defaultdict(list)
    for x,y,z in fs:
        for u,v in ((x,y),(y,z),(z,x)):d[tuple(sorted((int(u),int(v))))].append((int(u),int(v)))
    return d

def cycle(edges):
    start={u:v for u,v in edges}
    need(len(start)==len(edges)>=3 and len(set(start.values()))==len(edges),'cut interface branches')
    loop=[min(start)]
    for _ in range(len(edges)-1):
        n=start.get(loop[-1]);need(n is not None and n not in loop,'multiple cut loops');loop.append(n)
    need(start.get(loop[-1])==loop[0],'cut interface open')
    return loop

def split_poly(tri,val,positive,edge):
    out=[]
    for i,j in zip(tri,np.roll(tri,-1)):
        a,b=val[i],val[j]
        if a>=0 if positive else a<=0:out.append(int(i))
        if a*b<0:out.append(edge(int(i),int(j)))
    return out

def fan(poly):
    need(len(poly)>=3 and len(set(poly))==len(poly),'degenerate clipped polygon')
    # deterministic fan, retaining original directed cycle.
    i=poly.index(min(poly));p=poly[i:]+poly[:i]
    return [[p[0],p[j],p[j+1]] for j in range(1,len(p)-1)]

def _append_glb(s,attrs,f,meta,preview_key="ns18_preview"):
    doc=copy.deepcopy(s.document);data=bytearray(s.binary)
    def append(a,old=None):
        data.extend(b'\0'*((-len(data))%4));off=len(data);data.extend(a.tobytes())
        view=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=a.nbytes))
        if old is None:ac=dict(componentType=5125,type='SCALAR')
        else:
            ac=copy.deepcopy(doc['accessors'][old]);ac.pop('byteOffset',None);ac.pop('name',None)
        ac.update(bufferView=view,count=len(a))
        if old==s.parts[0].accessor_ids['POSITION'] or 'min' in ac:ac['min']=a.min(0).tolist()
        if old==s.parts[0].accessor_ids['POSITION'] or 'max' in ac:ac['max']=a.max(0).tolist()
        aid=len(doc['accessors']);doc['accessors'].append(ac);return aid
    part=s.parts[0];prim=doc['meshes'][0]['primitives'][0]
    prim['attributes']={k:append(a,part.accessor_ids[k]) for k,a in sorted(attrs.items())}
    prim['indices']=append(np.asarray(f,'<u4').ravel())
    doc['extras']=doc.get('extras',{})|{preview_key:meta}
    doc['buffers'][0]['byteLength']=len(data);data.extend(b'\0'*((-len(data))%4))
    j=canonical(doc);j+=b' '*((-len(j))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(data))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(data),b'BIN\0')+data

def build(s,p,*,contract_fn=contract,normal_policy=None,preview_key="ns18_preview"):
    idx,q,val,patch,protected,used,loop,poly,dv,ln,o,b,scale=contract_fn(s,p)
    nv=len(q);attrs=s.parts[0].attrs
    touched=patch[(val[s.faces[patch]]>0).any(1)]
    touched_vertices=np.unique(s.faces[touched])
    need(not np.isin(s.faces[protected],touched_vertices).any(),'protected face in touched vertex halo')
    append={k:[] for k in attrs};newq=[];records=[];edgeids={};clones={}
    qq=q.copy();edge_keys=sorted({tuple(sorted((int(i),int(j)))) for face in s.faces[touched] for i,j in zip(face,np.roll(face,-1)) if val[i]*val[j]<0})
    pos=sorted(int(i) for i in touched_vertices if val[i]>0)
    need(len(edge_keys)+len(pos)<=MAX_NEW,'new vertex budget')
    def vertex(source,weights,dz,kind):
        n=nv+len(newq);weights=np.asarray(weights,dtype=float);source=np.asarray(source,int)
        old=weights@q[source];expected=old+np.array([0,0,dz])
        world=(expected*scale@b.T+o).astype('<f4')
        actual=(world.astype(float)-o)@b/scale
        need(np.max(abs(actual-expected))<EPS/8,'float32 cut/displacement drift')
        newq.append(actual)
        for k,a in attrs.items():
            if k=='POSITION':value=world
            else:
                value=weights@a[source].astype(float)
                if a.dtype.kind=='u':value=np.rint(value)
                value=value.astype(a.dtype)
            append[k].append(value)
        records.append(dict(index=n,kind=kind,source_vertices=source.tolist(),weights=weights.tolist(),delta_local=float(dz)))
        return n,actual
    for i,j in edge_keys:
        t=val[i]/(val[i]-val[j]);need(MARGIN<t<1-MARGIN,'near endpoint cut')
        ix,_=vertex([i,j],[1-t,t],0.,'edge_cut');edgeids[(i,j)]=ix
    for i in pos:
        dz=p['delta']*val[i]/p['radius'];need(abs(dz)>MARGIN,'below displacement resolution')
        ix,actual=vertex([i],[1.],dz,'positive_clone');clones[i]=ix;qq[i]=actual
    def edge(i,j):return edgeids[tuple(sorted((i,j)))]
    kept=np.setdiff1d(np.arange(len(s.faces)),touched);keep_faces=s.faces[kept].tolist()
    outside=[];inside=[];out_origin=[];in_origin=[];zero_faces=[];untouched_local=[]
    for fi in patch.tolist():
        tri=s.faces[fi];sv=val[tri]
        if not (sv>0).any():
            untouched_local.append(tri.tolist())
            if (sv==0).all():zero_faces.append(fi)
            continue
        if (sv<0).any():
            tri_out=fan(split_poly(tri,val,False,edge));outside.extend(tri_out);out_origin.extend([fi]*len(tri_out))
        pp=split_poly(tri,val,True,edge)
        tri_in=fan([clones.get(i,i) for i in pp]);inside.extend(tri_in);in_origin.extend([fi]*len(tri_in))
    need(inside,'no replacement faces')
    newf=np.asarray(keep_faces+outside+inside,dtype=np.int64)
    coords=np.r_[q,np.asarray(newq)]
    # Cap boundary is owned once by a stationary face and once by a cap face.
    cap=directed_edges(inside);stationary=directed_edges(untouched_local+outside)
    need(all(len(x)<=2 for x in cap.values()),'cap edge nonmanifold')
    boundary=[es[0] for es in cap.values() if len(es)==1];cut_loop=cycle(boundary)
    for (u,v) in boundary:
        other=stationary.get(tuple(sorted((u,v))),[])
        need(other==[(v,u)],'cut interface ownership / winding')
        need(not (u in clones.values() or v in clones.values()),'moving interface')
    need(all(es[0]==es[1][::-1] for es in cap.values() if len(es)==2),'cap internal winding')
    capverts=set(np.asarray(inside).ravel());need(len(capverts)-len(cap)+len(inside)==1,'cap is not one disk')
    exact_edges=sum(u<nv and v<nv and val[u]==val[v]==0 for u,v in boundary)
    # New complete patch must still be an injective projected disk.
    localfaces=np.asarray(untouched_local+outside+inside,int)
    _,newloop,*_=disk(coords,localfaces,np.arange(len(localfaces)))
    need(set(newloop.tolist())==set(loop.tolist()),'outer boundary changed')
    nearby=clear_prism(q,s.faces,patch,used,loop,poly,dv,ln,qq)
    # Audit actual stored GLB positions (all original values + new appended).
    final_attrs={k:np.concatenate([a,np.asarray(append[k],dtype=a.dtype).reshape((-1,a.shape[1]))]) for k,a in attrs.items()}
    v=final_attrs['POSITION'].astype(float)
    audit=topology(v,newf);need(not any(audit[k] for k in ('boundary','nonmanifold','winding','degenerate','duplicate')),'stitched source topology')
    need(link_audit(newf,len(v))==0,'stitched vertex links')
    need(all(audit[k]==idx.audit[k] for k in ('components','euler')),'unexpected topology intent')
    need(all(np.array_equal(a[:nv],attrs[k]) for k,a in final_attrs.items()),'original vertex prefix')
    normal_audit=None
    if normal_policy is not None:
        normal_audit=normal_policy(s,idx,patch,protected,touched,loop,v,newf,final_attrs)
        need(all(np.array_equal(a[:nv],attrs[k]) for k,a in final_attrs.items() if k!='NORMAL'),'original nonnormal vertex prefix')
    need(np.array_equal(newf[:len(kept)],s.faces[kept]),'outside face IDs')
    # Projected cap is sign-preserving as a piecewise-linear lift. Check actual
    # face normals vs parent and volume orientation after float storage.
    t=coords[newf[len(kept):]];orig=q[s.faces[np.asarray(out_origin+in_origin)]]
    a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);b0=np.cross(orig[:,1]-orig[:,0],orig[:,2]-orig[:,0])
    cos=(a*b0).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b0,axis=1))
    need(np.isfinite(cos).all() and (cos>=.5).all(),'face normal change exceeds 60 degrees')
    cert=dict(source_sha256=s.source_sha256,proposal_sha256=digest(p),retained_faces=kept.tolist(),touched_faces=touched.tolist(),
        outside_parent_faces=out_origin,cap_parent_faces=in_origin,original_vertex_count=nv,new_vertices=records,
        interface_loop=cut_loop,interface_edges=len(boundary),exact_original_zero_edges=int(exact_edges),zero_faces_stationary=zero_faces,
        fixed_outer_loop=loop.tolist(),audit_before=idx.audit,audit_after=audit,clearance_candidates=nearby,authorized=False)
    if normal_audit is not None:cert['normal_audit']=normal_audit
    raw=_append_glb(s,final_attrs,newf,dict(source_sha256=s.source_sha256,proposal_sha256=digest(p),certificate_sha256=digest(cert),authorized=False),preview_key)
    return dict(raw=raw,cert=cert,v=v,f=newf,q=coords,inside=inside,cap_start=len(kept)+len(outside),oldq=q,b=b,o=o,scale=scale)

def request(s,p,model=None,*,build_fn=build,request_schema="ns18-range-request-v1"):
    m=build_fn(s,p) if model is None else model
    d=np.asarray(p['directions']);local=d@m['b']
    obs=[(RayIndex(m['oldq'],s.faces,a),RayIndex(m['q'],m['f'],a)) for a in local]
    need(2*len(m['inside'])<=MAX_REQUEST,'range budget')
    rows=[]
    for i,t in enumerate(m['inside']):
        point=m['q'][t].mean(0)
        for k,(old,new) in enumerate(obs):
            before=old.hit(point);after=new.hit(point)
            need(before is not None and after is not None and abs(after)<TOL,'occluded or grazing cap sample')
            need(abs(before-after)>4*TOL,'change below range resolution')
            rows.append(dict(index=len(rows),cap_face=m['cap_start']+i,family=p['families'][k],point=(point*m['scale']@m['b'].T+m['o']).tolist(),direction=d[k].tolist(),before=before,prediction=after))
    return dict(schema=request_schema,source_sha256=s.source_sha256,proposal_sha256=digest(p),candidate_sha256=sha(m['raw']),certificate_sha256=digest(m['cert']),rows=rows,authorized=False)

def preview(s,p,q,res,expected_q,expected_res,*,build_fn=build,request_fn=request,response_schema="ns18-range-response-v1",receipt_schema="ns18-preview-v1"):
    need(digest(q)==expected_q and digest(res)==expected_res,'external range pins')
    m=build_fn(s,p);need(request_fn(s,p,m)==q,'request replay')
    need(isinstance(res,dict) and set(res)=={'schema','request_sha256','rows'} and res['schema']==response_schema and res['request_sha256']==expected_q,'range response binding')
    need(isinstance(res['rows'],list) and len(res['rows'])==len(q['rows']),'range inventory')
    bad=[]
    for a,r in zip(q['rows'],res['rows']):
        need(isinstance(r,dict) and set(r)=={'index','family','range','uncertainty'} and r['index']==a['index'] and r['family']==a['family'],'range row identity')
        v=r['range'];u=r['uncertainty']
        need(type(u) in (float,int) and np.isfinite(u) and 0<=u<=TOL,'range uncertainty bound')
        need(v is None or type(v) in (float,int) and np.isfinite(v),'range value')
        if v is None or abs(v-a['prediction'])+u>TOL or abs(v-a['before'])-u<=TOL:bad.append(a['index'])
    raw=None if bad else m['raw']
    rec=dict(schema=receipt_schema,source_sha256=s.source_sha256,proposal_sha256=digest(p),request_sha256=expected_q,response_sha256=expected_res,
        certificate=m['cert'],candidate_sha256=sha(raw) if raw is not None else None,unresolved=bad,status='overlay_only' if bad else 'unapproved_preview',
        authorized=False,physical_evidence=False)
    return rec|dict(sha256=digest(rec)),raw

def verify(s,p,q,res,qpin,rpin,receipt,candidate,expected):
    need(receipt.get('sha256')==expected,'receipt pin')
    r,raw=preview(s,p,q,res,qpin,rpin)
    need(canonical(r)==canonical(receipt) and raw==candidate,'preview replay mismatch')
    return s.raw
