"""NS.13 local height-graph preview on dense static indexed GLBs.
Full-scene conservative broad phase; original face/vertex IDs, no topology
edits. Local area-weighted normal refresh. No real sensor or authorization.
"""
import json,struct
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from negative_space_ns11 import load,sha,topology
from negative_space_ns12 import (EPS,MAX_PATCH,MAX_SAMPLES,need,canonical,digest,arr,ids,frame,disk,cross2,first_hit)

MAX_FACES=1_000_000
MAX_VERTICES=1_000_000
NORMAL_COS=np.cos(np.deg2rad(.5))

def packed(s,name):
    part=s.parts[0];aid=part.accessor_ids[name]
    need(sum(i==aid for i in part.accessor_ids.values())==1 and part.indices!=aid,'aliased '+name+' semantic')
    a=s.document['accessors'][aid]
    k=a['bufferView'];v=s.document['bufferViews'][k];start=v.get('byteOffset',0);end=start+v['byteLength']
    need(a.get('byteOffset',0)==0 and v.get('byteStride',12)==12 and v['byteLength']==12*len(s.positions),'exclusive packed '+name+' required')
    need(sum(x.get('bufferView')==k for x in s.document['accessors'])==1,'aliased '+name+' accessor')
    need(not any(x.get('bufferView')==k for x in s.document.get('images',[])),'aliased '+name+' image')
    for i,x in enumerate(s.document['bufferViews']):
        if i!=k:
            lo=x.get('byteOffset',0);hi=lo+x['byteLength']
            need(hi<=start or lo>=end,'overlapping '+name+' view')
    return start,end

def normals(v,f):
    t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
    a=np.zeros_like(v,dtype=float)
    for j in range(3):np.add.at(a,f[:,j],n)
    l=np.linalg.norm(a,axis=1);return a/np.where(l>0,l,1.)[:,None]

class SceneIndex:
    """Indexes the whole source once. Face IDs are never renumbered externally."""
    def __init__(self,s):
        self.s=s;self.v=s.positions;self.f=s.faces
        need(len(self.f)<=MAX_FACES and len(self.v)<=MAX_VERTICES,'dense resource cap')
        need(len(s.parts)==len(s.document['nodes'])==len(s.document['meshes'])==len(s.document['scenes'])==1,'one rigid primitive / scene only')
        part=s.parts[0];need(np.array_equal(part.matrix,np.eye(4)) and part.indices is not None,'identity indexed primitive')
        extras=s.document.get('extras',{});need(isinstance(extras,dict) and not any(k.endswith('_preview') for k in extras),'candidate or unsupported extras')
        self.pos=packed(s,'POSITION')
        need('NORMAL' in part.attrs and 'TANGENT' not in part.attrs,'packed NORMAL required; tangent unsupported')
        need(not any(k.startswith('_') for k in part.attrs),'unknown custom vertex attributes')
        self.norm=packed(s,'NORMAL')
        # Normal-map shading requires tangents/rebake, not part of this prototype.
        need(not any('normalTexture' in m for m in s.document.get('materials',[])),'normal texture unsupported')
        self.audit=topology(self.v,self.f)
        need(all(self.audit[k]==0 for k in ('boundary','nonmanifold','winding','duplicate','degenerate')),'closed oriented indexed source required')
        flat=self.f.ravel();self.order=np.argsort(flat,kind='stable')//3
        self.ptr=np.r_[0,np.cumsum(np.bincount(flat,minlength=len(self.v)))]
        self.tree=cKDTree(self.v)
    def incident(self,vertices):
        return np.unique(np.concatenate([self.order[self.ptr[i]:self.ptr[i+1]] for i in vertices]))
    def one_ring(self,i):
        return self.incident([i])
    def link(self,i):
        ff=self.f[self.one_ring(i)];adj=defaultdict(set)
        for face in ff:
            a,b=[int(x) for x in face if x!=i];adj[a].add(b);adj[b].add(a)
        need(bool(adj) and all(len(a)==2 for a in adj.values()) and len(adj)==len(ff),'local source vertex link')
        seen=set();todo=[next(iter(adj))]
        while todo:
            j=todo.pop()
            if j not in seen:seen.add(j);todo.extend(adj[j]-seen)
        need(len(seen)==len(adj),'disconnected local source vertex link')
    def region(self,p):
        need(p.get('source_sha256')==self.s.source_sha256,'source digest')
        o,b=frame(p);scale=p['scale']
        need(type(scale) in (int,float) and np.isfinite(scale) and 1e-8<=scale<=1e5,'local scale')
        q=(self.v-o)@b/scale
        need(np.isfinite(q).all() and np.max(abs(q))<1e7,'local frame dynamic range')
        patch=ids(p['patch_faces'],len(self.f),'patch face IDs');need(1<=len(patch)<=MAX_PATCH,'patch size')
        used,loop,interior,poly,dv,ln=disk(q,self.f,patch)
        for i in used:self.link(i)
        return q,patch,used,loop,interior,poly,dv,ln,o,b,scale
    def normal_scope(self,p,patch,interior):
        chosen=ids(p['vertices'],len(self.v),'moved vertex IDs')
        need(0<len(chosen)<=128 and np.isin(chosen,interior).all(),'fixed boundary or vertex budget')
        protected=ids(p['protected_faces'],len(self.f),'protected face IDs')
        affected=self.incident(chosen);need(np.isin(affected,patch).all(),'changed vertex touches nonpatch face')
        normal_ids=np.unique(self.f[affected])
        halo=self.incident(normal_ids)
        need(np.isin(normal_ids,interior).all() and np.isin(halo,patch).all(),'normal support touches fixed boundary / outside patch')
        need(not np.isin(halo,protected).any(),'protected face in normal support')
        # Near-coincident split vertices may represent authored seams. Never weld.
        for i,neighbors in zip(normal_ids,self.tree.query_ball_point(self.v[normal_ids],p['scale']*EPS)):
            need(all(j==i for j in neighbors),'coincident or near-coincident seam')
        old=self.s.parts[0].attrs['NORMAL'][normal_ids].astype(float)
        expected=self.local_normals(self.v,normal_ids,halo)
        length=np.linalg.norm(old,axis=1)
        need((abs(length-1)<1e-4).all() and ((old*expected).sum(1)/length>=NORMAL_COS).all(),'authored/non-area-weighted normal')
        return chosen,affected,normal_ids,halo
    def local_normals(self,v,normal_ids,halo):
        ff=self.f[halo];t=v[ff];a=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n=np.zeros((len(normal_ids),3))
        for j in range(3):
            at=np.searchsorted(normal_ids,ff[:,j]);valid=at<len(normal_ids)
            valid&=normal_ids[np.minimum(at,len(normal_ids)-1)]==ff[:,j]
            np.add.at(n,at[valid],a[valid])
        lengths=np.linalg.norm(n,axis=1);need((lengths>0).all(),'undefined vertex normal')
        return n/lengths[:,None]

def clear_prism(q,f,patch,used,loop,poly,dv,ln,qq):
    lo=min(q[used,2].min(),qq[used,2].min());hi=max(q[used,2].max(),qq[used,2].max())
    boundslo=np.r_[poly.min(0),lo]-EPS;boundshi=np.r_[poly.max(0),hi]+EPS
    # Full-scene scan in chunks. No centroid-only pruning, no ROI crop.
    count=0
    for start in range(0,len(f),32768):
        t=q[f[start:start+32768]]
        cand=np.flatnonzero(((t.max(1)>=boundslo)&(t.min(1)<=boundshi)).all(1))+start
        cand=cand[~np.isin(cand,patch)];count+=len(cand)
        for i in cand:
            ff=f[i];t=q[ff];side=cross2(dv[:,None,:],t[None,:,:2]-poly[:,None,:])/ln[:,None]
            if np.any((side<-EPS).all(1)):continue
            permit=False
            for row in side:
                if np.max(row)>EPS/8:continue
                near=row>=-EPS
                if np.all(~near|np.isin(ff,loop)|(t[:,2]<lo-EPS)|(t[:,2]>hi+EPS)):
                    permit=True;break
            need(permit,'outside surface intersects or approaches swept prism')
    return count

class RayIndex:
    """Conservative transverse-AABB filter; exact NS.12 narrow phase.
    Padding accounts for narrow-phase barycentric tolerance as well as grazing.
    """
    def __init__(self,v,f,d):
        self.v=v;self.f=f;self.d=d
        k=np.argmin(abs(d));self.u=np.cross(d,np.eye(3)[k]);self.u/=np.linalg.norm(self.u);self.w=np.cross(d,self.u)
        xy=np.c_[v@self.u,v@self.w];t=xy[f];lo=t.min(1);hi=t.max(1)
        pad=EPS+4e-8*(hi-lo)+32*np.finfo(float).eps*max(1.,float(abs(xy).max()))
        self.lo=lo-pad;self.hi=hi+pad
    def hit(self,point):
        xy=np.array([point@self.u,point@self.w]);cand=np.flatnonzero(((self.lo<=xy)&(self.hi>=xy)).all(1))
        if not len(cand):return None
        return first_hit(self.v,self.f[cand],point,self.d)

def model(index,p):
    q,patch,used,loop,interior,poly,dv,ln,o,b,scale=index.region(p)
    chosen,affected,normal_ids,halo=index.normal_scope(p,patch,interior)
    ds=arr(p['delta'],(len(chosen),),'displacements');limit=p['max_displacement']
    need(type(limit) in (int,float) and 0<limit<=.5 and (abs(ds)<=limit).all() and (abs(ds)>EPS).all(),'displacement budget')
    center=arr(p['brush_center'],(2,),'brush center');radius=p['brush_radius']
    need(type(radius) in (int,float) and 0<radius<=2,'brush radius')
    rho=np.linalg.norm(q[chosen,:2]-center,axis=1)/radius
    need((rho<1).all() and (abs(ds)<=limit*(1-rho)+EPS/8).all(),'scale brush radius/falloff budget')
    v=index.v.copy();v[chosen]=(v[chosen]+ds[:,None]*b[:,2]*scale).astype('<f4')
    qq=q.copy();qq[chosen]=(v[chosen]-o)@b/scale
    need(np.max(abs(qq[chosen,:2]-q[chosen,:2]))<EPS/8,'float32 projection drift')
    dz=qq[chosen,2]-q[chosen,2]
    need(np.all(np.sign(dz)==np.sign(ds)) and np.max(abs(dz-ds))<=EPS/8,'quantized displacement')
    disk(qq,index.f,patch)
    nearby=clear_prism(q,index.f,patch,used,loop,poly,dv,ln,qq)
    old=q[index.f[affected]];new=qq[index.f[affected]]
    no=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0]);nn=np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0])
    cosine=(no*nn).sum(1)/(np.linalg.norm(no,axis=1)*np.linalg.norm(nn,axis=1))
    need(np.isfinite(cosine).all() and (cosine>=.5).all(),'face normal change exceeds 60 degrees')
    n=index.local_normals(v,normal_ids,halo)
    return v,q,qq,chosen,affected,normal_ids,halo,loop,n,nearby

def request(index,p):
    v,q,qq,chosen,affected,normal_ids,halo,loop,n,nearby=model(index,p);o,b=frame(p)
    d=arr(p['directions'],(2,3),'two directions')
    need(np.allclose(np.linalg.norm(d,axis=1),1,atol=1e-9,rtol=0) and abs(d[0]@d[1])<.95 and (d@b[:,2]>.5).all(),'independent nonopposite direction geometry')
    families=p['families'];need(isinstance(families,list) and len(families)==2 and all(isinstance(x,str) and 0<len(x)<=80 for x in families) and len(set(families))==2,'distinct declared source families')
    points=[('vertex',int(i),qq[i]) for i in chosen]+[('face',int(i),qq[index.f[i]].mean(0)) for i in affected]
    need(2*len(points)<=MAX_SAMPLES,'sample budget')
    inds=[(RayIndex(q,index.f,a),RayIndex(qq,index.f,a)) for a in d@b]
    rows=[]
    for kind,i,point in points:
        for k,(old,new) in enumerate(inds):
            pred=new.hit(point);baseline=old.hit(point)
            need(pred is not None and baseline is not None and abs(pred)<=EPS,'candidate sample not visible / grazing')
            need(abs(baseline-pred)>4*EPS,'baseline change below range resolution')
            rows.append(dict(kind=kind,index=i,family=families[k],point=(point*p['scale']@b.T+o).tolist(),direction=d[k].tolist(),baseline=baseline,prediction=pred))
    return dict(schema='ns13-request-v1',source_sha256=index.s.source_sha256,proposal_sha256=digest(p),range_units='local_scale',scale=p['scale'],rows=rows,authorized=False)

def candidate(index,p,m):
    v,q,qq,chosen,affected,normal_ids,halo,loop,n,nearby=m;s=index.s
    d=json.loads(json.dumps(s.document));binary=bytearray(s.binary);part=s.parts[0]
    for name,start,rows,data in [('POSITION',index.pos[0],chosen,v[chosen]),('NORMAL',index.norm[0],normal_ids,n)]:
        for i,a in zip(rows,data.astype('<f4')):binary[start+12*i:start+12*i+12]=a.tobytes()
        a=d['accessors'][part.accessor_ids[name]]
        all_values=np.frombuffer(binary,dtype='<f4',count=3*len(v),offset=start).reshape(-1,3)
        if name=='POSITION' or 'min' in a:a['min']=all_values.min(0).tolist()
        if name=='POSITION' or 'max' in a:a['max']=all_values.max(0).tolist()
    d.setdefault('extras',{})['ns13_preview']=dict(authorized=False,source_sha256=s.source_sha256,proposal_sha256=digest(p),normal_method='local_area_weighted')
    j=canonical(d);j+=b' '*((-len(j))%4);binary=bytes(binary)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(binary))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(binary),b'BIN\0')+binary

def preview(index,p,req,res,rh,sh):
    need(digest(req)==rh and digest(res)==sh,'frozen digest mismatch')
    need(request(index,p)==req,'request replay mismatch')
    need(res.get('schema')=='ns13-response-v1' and res.get('request_sha256')==rh,'response binding')
    rows=res.get('rows');need(isinstance(rows,list) and len(rows)==len(req['rows']),'response cardinality')
    unresolved=[]
    for i,(a,r) in enumerate(zip(req['rows'],rows)):
        need(isinstance(r,dict) and r.get('index')==i and r.get('family')==a['family'],'response order/family')
        val=r.get('range');tol=r.get('uncertainty')
        if not(type(val) in (int,float) and np.isfinite(val) and type(tol) in (int,float) and np.isfinite(tol) and 0<tol<=EPS and abs(val-a['prediction'])<=tol and abs(val-a['baseline'])>tol):unresolved.append(i)
    receipt=dict(schema='ns13-receipt-v1',source_sha256=index.s.source_sha256,proposal_sha256=digest(p),request_sha256=rh,response_sha256=sh,authorized=False,unresolved=unresolved)
    if unresolved:return receipt|dict(status='overlay_only',candidate_sha256=None),None
    m=model(index,p);raw=candidate(index,p,m)
    _,_,_,chosen,affected,nids,halo,loop,_,nearby=m
    return receipt|dict(status='unapproved_preview',candidate_sha256=sha(raw),changed_vertices=chosen.tolist(),affected_faces=affected.tolist(),normal_vertices=nids.tolist(),normal_support_faces=halo.tolist(),fixed_boundary=loop.tolist(),outside_broad_phase_faces=nearby,full_scene_faces=len(index.f)),raw

def rollback(index,p,req,res,rh,sh,receipt,raw):
    r,b=preview(index,p,req,res,rh,sh)
    need(r==receipt and b==raw and sha(index.s.raw)==index.s.source_sha256,'changed preview or source')
    return index.s.raw
