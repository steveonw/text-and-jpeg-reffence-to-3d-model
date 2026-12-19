"""Synthetic non-lattice surface brush trial. Scripted proposals, separate truth.
Generate -> freeze requests -> simulate replies -> freeze -> preview -> freeze -> score.
Not a physical sensor, actual AI operator or autonomous repair benchmark.
"""
from pathlib import Path
import argparse,io,json,struct,math
import numpy as np
from PIL import Image
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest,request,preview,verify,rollback

FAMILIES=('add','cut','mixed','protected_neighbor','boundary','low_budget','same_family','parallel','wrong_proposal','obstacle','missing_range','slanted','radius','nonconvex_patch')
MODES={'wrong_proposal':('honest','one_false','both_false'),'add':('honest','missing','one_false_veto'),'cut':('honest','missing','one_false_veto')}

def glb(v,f):
    """Dedicated POSITION bytes, indexed triangles, preserved UV, normals, RGB and image."""
    v=np.asarray(v,'<f4');f=np.asarray(f,'<u4');n=len(v)
    uv=np.asarray((v[:,:2]-v[:,:2].min(0))/np.maximum(np.ptp(v[:,:2],axis=0),1e-9),'<f4')
    rgb=np.c_[np.mod(np.arange(n)*13+20,256),np.mod(np.arange(n)*7+110,256),np.mod(np.arange(n)*3+190,256),np.full(n,255)].astype('u1')
    normals=np.zeros_like(v);normals[:,2]=1
    image=io.BytesIO();Image.new('RGB',(2,2),(120,180,210)).save(image,format='PNG')
    arrays=[v,f.ravel(),uv,rgb,normals];data=b'';views=[];access=[]
    for a,ct,k,norm in zip(arrays,[5126,5125,5126,5121,5126],['VEC3','SCALAR','VEC2','VEC4','VEC3'],[False,False,False,True,False]):
        data+=b'\0'*((-len(data))%4);views.append(dict(buffer=0,byteOffset=len(data),byteLength=a.nbytes));data+=a.tobytes()
        access.append(dict(bufferView=len(views)-1,componentType=ct,count=len(a),type=k,**({'normalized':True} if norm else {})))
    access[0].update(min=v.min(0).tolist(),max=v.max(0).tolist());data+=b'\0'*((-len(data))%4);views.append(dict(buffer=0,byteOffset=len(data),byteLength=len(image.getvalue())));data+=image.getvalue()
    d=dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,TEXCOORD_0=2,COLOR_0=3,NORMAL=4),indices=1,mode=4,material=0)])],buffers=[dict(byteLength=len(data))],bufferViews=views,accessors=access,images=[dict(bufferView=5,mimeType='image/png')],textures=[dict(source=0)],materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))],extras=dict(fixture='synthetic curved surface'))
    j=canonical(d);j+=b' '*((-len(j))%4);data+=b'\0'*((-len(data))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(data))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(data),b'BIN\0')+data

def slab(x,y,zfn,depth):
    n=len(x);m=len(y);xx,yy=np.meshgrid(x,y,indexing='xy');z=zfn(xx,yy)
    top=np.c_[xx.ravel(),yy.ravel(),z.ravel()];bot=top.copy();bot[:,2]=depth
    v=np.r_[top,bot];f=[];cells=[]
    for j in range(m-1):
        for i in range(n-1):
            a=j*n+i;b=a+1;c=a+n+1;d=a+n;cells.append((i,j,len(f),len(f)+1))
            # Alternate diagonals to avoid only one mesh triangulation.
            if (i+j)%2:f.extend([[a,b,d],[b,c,d]])
            else:f.extend([[a,b,c],[a,c,d]])
    top_count=len(f);f.extend([[a+n*m,c+n*m,b+n*m] for a,b,c in f[:top_count]])
    boundary=list(range(n))+[j*n+n-1 for j in range(1,m)]+list(range((m-1)*n+n-2,(m-1)*n-1,-1))+[j*n for j in range(m-2,0,-1)]
    for a,b in zip(boundary,boundary[1:]+boundary[:1]):f.extend([[b,a,a+n*m],[b,a+n*m,b+n*m]])
    return v,np.array(f,np.int64),cells

def fixture(family,rng):
    xs=np.r_[0,np.cumsum(rng.uniform(.15,.28,4))];ys=np.r_[0,np.cumsum(rng.uniform(.15,.28,4))]
    xs-=xs.mean();ys-=ys.mean()
    slope=rng.uniform(-.20,.20,2) if family!='slanted' else np.array([.42,-.31])
    v,f,cells=slab(xs,ys,lambda x,y:.12+slope[0]*x+slope[1]*y+.12*x*x-.08*y*y,-.58)
    patch=[a for i,j,a,b in cells if 1<=i<=3 and 1<=j<=3]+[b for i,j,a,b in cells if 1<=i<=3 and 1<=j<=3]
    # Target interior center and one adjacent interior vertex. Preserve all edges.
    target=[12,13] if family=='mixed' else [12]
    if family=='boundary':target=[6]
    if family=='mixed':delta=np.array([rng.uniform(.04,.075),-rng.uniform(.04,.075)])
    elif family=='cut':delta=-np.array([rng.uniform(.05,.10)])
    else:delta=np.array([rng.uniform(.05,.10)])
    truth=v.copy();source=truth.copy()
    if family!='wrong_proposal':source[target,2]-=delta
    if family=='obstacle':
        # Detached small box near the swept patch; source doesn't intersect
        # candidate only if cleared, which this deliberately violates.
        ov,of,_=slab(np.array([-.04,.04]),np.array([-.04,.04]),lambda x,y:np.full_like(x,.18),.10)
        f=np.r_[f,of+len(source)];source=np.r_[source,ov];truth=np.r_[truth,ov]
    # Rotate underlying surfaces (ordinary non-lattice indexed mesh).
    z=rng.uniform(-.5,.5);x=rng.uniform(-.35,.35);cz,sz=np.cos(z),np.sin(z);cx,sx=np.cos(x),np.sin(x)
    basis=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1.]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    origin=rng.uniform(-.2,.2,3);world=lambda a:(a@basis.T+origin).astype('<f4').astype(float)
    sv=world(source);tv=world(truth);p=dict(source_sha256='',origin=origin.tolist(),basis=basis.tolist(),patch_faces=sorted(patch),protected_faces=[],vertices=target,delta=delta.tolist(),max_displacement=.15,directions=[],families=['source-a','source-b'])
    p['brush_center']=source[target,:2].mean(0).tolist();p['brush_radius']=.45
    if family=='radius':p['brush_center']=[p['brush_center'][0]+.8,p['brush_center'][1]]
    if family=='nonconvex_patch':p['patch_faces']=p['patch_faces'][2:]
    if family=='protected_neighbor':p['protected_faces']=[int(np.flatnonzero(np.isin(f,target).any(1))[0])]
    if family=='low_budget':p['max_displacement']=.01
    if family=='same_family':p['families']=['source-a','source-a']
    a=np.array([.31,.19,1.]);b=np.array([-.28,.24,1.]);d=np.array([a/np.linalg.norm(a),b/np.linalg.norm(b)])@basis.T
    # Wider angular baseline is needed than 18 degrees.
    if family=='parallel':d[1]=d[0]
    p['directions']=d.tolist();raw=glb(sv,f);p['source_sha256']=sha(raw)
    return raw,tv,f,p

def oracle(v,f,point,d):
    """Independent Moller-Trumbore line/triangle intersection; oracle is truth
    geometry only, never the adapter's candidate prediction implementation."""
    t=v[f];e1=t[:,1]-t[:,0];e2=t[:,2]-t[:,0];h=np.cross(np.broadcast_to(d,e2.shape),e2);det=(e1*h).sum(1)
    good=abs(det)>1e-12;safe=np.where(good,det,1);s=point-t[:,0];u=(s*h).sum(1)/safe;q=np.cross(s,e1);w=(q*d).sum(1)/safe;r=(e2*q).sum(1)/safe
    good&=(u>=-1e-8)&(w>=-1e-8)&(u+w<=1+1e-8)
    return float(r[good].max()) if good.any() else None

def write(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canonical(obj)+b'\n')
def read(p):return json.loads(p.read_bytes())
def freeze(path,files):
    rows={p.relative_to(path).as_posix():sha(p.read_bytes()) for p in sorted(files)};write(path/'freeze.json',rows);return digest(rows)
def check(path):
    rows=read(path/'freeze.json')
    for p,h in rows.items():assert sha((path/p).read_bytes())==h,p
    return digest(rows)
def run(out,seed,cases):
    out.mkdir(parents=True,exist_ok=False);public=out/'public';truth=out/'truth';rq=out/'requests';rp=out/'responses';pre=out/'previews'
    for d in (public,truth,rq,rp,pre):d.mkdir()
    rng=np.random.default_rng(seed);manifest=[]
    for i in range(cases):
        for family in FAMILIES:
            tag=f'{family}-{i:02}';raw,v,f,p=fixture(family,rng)
            (public/f'{tag}.glb').write_bytes(raw);write(public/f'{tag}.json',p)
            np.savez_compressed(truth/f'{tag}.npz',positions=v,faces=f)
            manifest.append(dict(tag=tag,family=family,modes=list(MODES.get(family,('missing',) if family=='missing_range' else ('honest',)))))
    write(public/'manifest.json',manifest);pubhash=freeze(public,[p for p in public.iterdir()]);truthhash=freeze(truth,list(truth.iterdir()))
    for case in manifest:
        tag=case['tag'];s=load(public/f'{tag}.glb');p=read(public/f'{tag}.json')
        try:r=request(s,p);write(rq/f'{tag}.json',dict(status='request',request=r))
        except ValueError as e:write(rq/f'{tag}.json',dict(status='guard',reason=str(e)))
    reqhash=freeze(rq,list(rq.iterdir()));assert check(public)==pubhash and check(rq)==reqhash
    # Only acquisition simulator opens the truth at this stage, after requests frozen.
    for case in manifest:
        tag=case['tag'];r=read(rq/f'{tag}.json')
        if r['status']=='guard':continue
        q=r['request'];t=np.load(truth/f'{tag}.npz');v,f=t['positions'],t['faces']
        for mode in case['modes']:
            rows=[]
            for i,a in enumerate(q['rows']):
                val=oracle(v,f,np.array(a['point']),np.array(a['direction']))
                if mode=='missing' and i==0:val=None
                if mode in ('one_false','both_false') and (i%2==0 or mode=='both_false'):val=a['prediction']
                if mode=='one_false_veto' and i%2==0:val=a['baseline']
                rows.append(dict(index=i,family=a['family'],range=val,uncertainty=2e-6))
            write(rp/f'{tag}-{mode}.json',dict(schema='ns12-range-response-v1',request_sha256=digest(q),rows=rows))
    reshash=freeze(rp,list(rp.iterdir()));assert check(rp)==reshash
    for case in manifest:
        tag=case['tag'];r=read(rq/f'{tag}.json')
        if r['status']=='guard':continue
        p=read(public/f'{tag}.json');s=load(public/f'{tag}.glb');q=r['request']
        for mode in case['modes']:
            response=read(rp/f'{tag}-{mode}.json');receipt,b=preview(s,p,q,response,digest(q),digest(response))
            key=f'{tag}-{mode}';write(pre/f'{key}.json',receipt)
            if b is not None:(pre/f'{key}.glb').write_bytes(b)
    previewhash=freeze(pre,list(pre.iterdir()))
    return score(out,dict(public=pubhash,truth=truthhash,requests=reqhash,responses=reshash,previews=previewhash))

def score(out,hashes):
    public=out/'public';truth=out/'truth';rq=out/'requests';rp=out/'responses';pre=out/'previews'
    for name,h in hashes.items():assert check(out/name)==h
    # Verify every frozen preview & inverse before consulting truth.
    manifest=read(public/'manifest.json');rows=[]
    for case in manifest:
        tag=case['tag'];s=load(public/f'{tag}.glb');p=read(public/f'{tag}.json');r=read(rq/f'{tag}.json')
        if r['status']=='guard':
            try:request(s,p)
            except ValueError as e:assert str(e)==r['reason']
            else:raise AssertionError('guard changed')
            rows.append(dict(tag=tag,family=case['family'],mode='guard',status='guard',reason=r['reason'],authorized=False));continue
        q=r['request']
        for mode in case['modes']:
            key=f'{tag}-{mode}';res=read(rp/f'{key}.json');receipt=read(pre/f'{key}.json');path=pre/f'{key}.glb';b=path.read_bytes() if path.exists() else None
            assert verify(s,p,q,res,digest(q),digest(res),receipt,b)
            assert rollback(s,p,q,res,digest(q),digest(res),receipt,b)==s.raw
            item=dict(tag=tag,family=case['family'],mode=mode,status=receipt['status'],samples=len(q['rows']),unresolved=len(receipt['unresolved']),authorized=False,rollback_exact=True)
            if b is not None:
                candidate=load(path);affected=np.array(receipt['affected_faces']);moved=np.array(receipt['changed_vertices']);keep=np.setdiff1d(np.arange(len(s.positions)),moved)
                assert np.array_equal(s.faces,candidate.faces) and np.array_equal(s.positions[keep],candidate.positions[keep])
                for k in s.parts[0].attrs:
                    if k!='POSITION':assert np.array_equal(s.parts[0].attrs[k],candidate.parts[0].attrs[k])
                assert s.document['images']==candidate.document['images'] and s.document['materials']==candidate.document['materials']
                # Binary differences only in moved packed float32 POSITION rows.
                altered=np.flatnonzero(np.frombuffer(s.binary,'u1')!=np.frombuffer(candidate.binary,'u1'))
                assert np.isin(altered//12,moved).all()
                item.update(changed_vertices=len(moved),retained_vertices=len(keep),affected_faces=len(affected),retained_faces=len(s.faces)-len(affected),changed_bin_bytes=len(altered),path=path.name)
            rows.append(item)
    for row in rows:
        if row['status']=='unapproved_preview':
            truthv=np.load(truth/f"{row['tag']}.npz")['positions'];candidate=load(pre/row['path']);source=load(public/f"{row['tag']}.glb")
            moved=np.array(read(public/f"{row['tag']}.json")['vertices'])
            err=np.linalg.norm(candidate.positions[moved]-truthv[moved],axis=1);old=np.linalg.norm(source.positions[moved]-truthv[moved],axis=1)
            row.update(correct_vertices=int((err<2e-6).sum()),incorrect_vertices=int((err>=2e-6).sum()),max_error=float(err.max()),baseline_error=float(old.max()))
    return dict(schema='ns12-guarded-surface-v1',hashes=hashes,rows=rows,counts=dict(cases=len(manifest),journals=len(rows),guards=sum(r['status']=='guard' for r in rows),previews=sum(r['status']=='unapproved_preview' for r in rows),overlays=sum(r['status']=='overlay_only' for r in rows),authorized=0,samples=sum(r.get('samples',0) for r in rows),correct_vertices=sum(r.get('correct_vertices',0) for r in rows),incorrect_vertices=sum(r.get('incorrect_vertices',0) for r in rows),retained_faces=sum(r.get('retained_faces',0) for r in rows),retained_vertices=sum(r.get('retained_vertices',0) for r in rows)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=1202026);p.add_argument('--cases',type=int,default=3);p.add_argument('--rescore',action='store_true');a=p.parse_args();out=Path(a.out)
    if a.rescore:
        saved=read(out/'scores.json');result=score(out,saved['hashes']);assert saved==result;print('Frozen scores exact',saved['counts'])
    else:
        result=run(out,a.seed,a.cases);write(out/'scores.json',result);print(result['counts'])
if __name__=='__main__':main()
