"""Public reproducible tube hinge fixture and actual GLB export; no private assets."""
import argparse,json,struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from controlled_skinning import axis_angle,transforms,skin,audit_weights
from controlled_skinning_glb import export_skin,validate_skin
from region_skinning import deformation_metrics,smooth
from mesh_appearance import audit

def fixture():
    # Circular surface with end caps, two independent pivot weights.
    nr,ny=16,21;t=np.arange(nr)*2*np.pi/nr;y=np.linspace(0,1,ny)
    v=np.array([[.08*np.cos(a),b,.08*np.sin(a)] for b in y for a in t]+[[0,0,0],[0,1,0]],dtype='<f4');f=[]
    for k in range(ny-1):
        for i in range(nr):
            a=k*nr+i;b=k*nr+(i+1)%nr;c=(k+1)*nr+(i+1)%nr;d=(k+1)*nr+i
            f.extend([(a,d,c),(a,c,b)])
    for i in range(nr):
        f.extend([(ny*nr,i,(i+1)%nr),(ny*nr+1,(ny-1)*nr+(i+1)%nr,(ny-1)*nr+i)])
    f=np.asarray(f,dtype='<u4')
    # Fixture has positive signed volume and consistent edge use.
    if audit(v,f)['volume']<0:f=f[:,[0,2,1]].copy()
    c=np.tile([0.8,.45,.11,1.],(len(v),1)).astype('<f4');c[v[:,1]>=.5]=[.14,.64,.77,1.]
    return v,f,c

def rigid_glb(path,v,f,c):
    arr=[f.reshape(-1),v,c];blob=bytearray();views=[];acc=[]
    for i,a in enumerate(arr):
        views.append({'buffer':0,'byteOffset':len(blob),'byteLength':a.nbytes,'target':34963 if i==0 else 34962})
        o={'bufferView':i,'componentType':5125 if i==0 else 5126,'count':len(a),'type':['SCALAR','VEC3','VEC4'][i]}
        if i<2:o.update(min=a.min(0).reshape(-1).tolist(),max=a.max(0).reshape(-1).tolist())
        acc.append(o);blob.extend(a.tobytes());blob.extend(b'\0'*(-len(blob)%4))
    d=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0,'name':'tube'}],meshes=[{'primitives':[{'attributes':{'POSITION':1,'COLOR_0':2},'indices':0,'mode':4}]}],buffers=[{'byteLength':len(blob)}],bufferViews=views,accessors=acc)
    doc=json.dumps(d,separators=(',',':'),sort_keys=True).encode();doc+=b' '*(-len(doc)%4)
    with open(path,'xb') as out:out.write(struct.pack('<4sII',b'glTF',2,28+len(doc)+len(blob))+struct.pack('<I4s',len(doc),b'JSON')+doc+struct.pack('<I4s',len(blob),b'BIN\0')+blob)

def run(folder):
    folder.mkdir(parents=True,exist_ok=False);v,f,c=fixture();rigid_glb(folder/'tube-source.glb',v,f,c)
    j=np.array([[0,0,0],[0,.5,0]],float);parent=np.array([-1,0]);a=smooth(.35,.65,v[:,1]);w=np.stack([1-a,a],axis=1)
    # Treat float32 fixture weights as exact normalized float64 for CPU trial.
    w=w.astype(float);w/=w.sum(1)[:,None]
    before=audit(v,f);rows={};clips={}
    for angle in [0,15,30,60,90]:
        r=np.stack([np.eye(3),axis_angle([0,0,1],np.deg2rad(angle))])
        mat,piv=transforms(j,parent,r);p=skin(v,w,mat)
        distal=w[:,1]==1;proximal=w[:,0]==1
        expected=(v[distal]-j[1])@r[1].T+j[1]
        row=deformation_metrics(v,p,f,w,mat)
        row.update(proximal_error=float(np.abs(p[proximal]-v[proximal]).max()),distal_rigid_error=float(np.abs(p[distal]-expected).max()),finite=bool(np.isfinite(p).all()))
        rows[str(angle)]=row
        if angle:
            q=np.array([Rotation.from_matrix(np.stack([np.eye(3),axis_angle([0,0,1],np.deg2rad(angle)*a)])).as_quat() for a in [0,1,0]])
            clips[f'hinge_{angle}']=(np.array([0,.8,1.6]),q)
    x=export_skin(folder/'tube-source.glb',folder/'tube-skinned.glb',['root','hinge'],j,parent,w,clips)
    result=dict(protocol='procedural tube two joint closed mesh; analytical rigid anchors and sampled deformation proxies only',source=before,weights=audit_weights(w),poses=rows,export=x,readback=validate_skin(folder/'tube-skinned.glb'))
    (folder/'measurements.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);a=ap.parse_args();run(a.output)
