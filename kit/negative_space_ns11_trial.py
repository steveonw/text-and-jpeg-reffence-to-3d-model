"""Public synthetic GLB fixture generator + analytic box visibility trial."""
from pathlib import Path
import argparse,io,json,struct,tempfile
import numpy as np
from negative_space_ns11 import load,raster,trace,inventory,exact_copy,sha
from PIL import Image
V=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],np.float32)
F=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]],np.uint16)
def glb(d,b):
    j=json.dumps(d,separators=(',',':'),allow_nan=False).encode();j+=b' '*((-len(j))%4);b+=b'\0'*((-len(b))%4)
    return struct.pack('<4sII',b'glTF',2,28+len(j)+len(b))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(b),b'BIN\0')+b

def fixture(nodes=None,*,two_primitives=False,unindexed=False):
    v=V[F.ravel()] if unindexed else V; f=F
    # 36-byte interleaved vertex attributes, alpha and unused custom field.
    dt=np.dtype([('pos','<f4',(3,)),('normal','<f4',(3,)),('uv','<u2',(2,)),('color','u1',(4,)),('custom','<f4')])
    a=np.zeros(len(v),dt);a['pos']=v;a['normal']=[0,0,1];a['uv']=(v[:,:2]*65535).astype('u2');a['color']=np.c_[np.tile([17,128,244],(len(v),1)),np.full(len(v),255)];a['custom']=np.arange(len(v))
    image=io.BytesIO();Image.new('RGBA',(2,2),(21,68,192,255)).save(image,format='PNG');ib=image.getvalue()
    b=a.tobytes()+f.tobytes()+ib
    views=[dict(buffer=0,byteOffset=0,byteLength=a.nbytes,byteStride=dt.itemsize),dict(buffer=0,byteOffset=a.nbytes,byteLength=f.nbytes),dict(buffer=0,byteOffset=a.nbytes+f.nbytes,byteLength=len(ib))]
    acc=[dict(bufferView=0,byteOffset=o,componentType=c,count=len(v),type=k,**({'normalized':True} if norm else {})) for o,c,k,norm in [(0,5126,'VEC3',False),(12,5126,'VEC3',False),(24,5123,'VEC2',True),(28,5121,'VEC4',True),(32,5126,'SCALAR',False)]]
    acc.append(dict(bufferView=1,componentType=5123,count=f.size,type='SCALAR'))
    p=dict(attributes=dict(POSITION=0,NORMAL=1,TEXCOORD_0=2,COLOR_0=3,_CUSTOM=4),material=0,mode=4)
    if not unindexed:p['indices']=5
    d=dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[0])],nodes=nodes or [dict(mesh=0)],meshes=[dict(primitives=[p,p.copy()] if two_primitives else [p])],buffers=[dict(byteLength=len(b))],bufferViews=views,accessors=acc,images=[dict(bufferView=2,mimeType='image/png')],textures=[dict(source=0)],materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))],extras=dict(preserve='opaque bytes and metadata'))
    return d,b

def camera(axis=2,sign=1,size=64,scale=8):
    other=[i for i in range(3) if i!=axis];e=np.eye(3)
    return dict(size=[size,size],origin=[0,0,0],right=e[other[0]].tolist(),down=e[other[1]].tolist(),toward_camera=(sign*e[axis]).tolist(),centre_px=[0,0],pixels_per_unit=scale)

def score(seed,cases):
    rng=np.random.default_rng(seed);out=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for k in range(cases):
            # Shared mesh used by two independently placed child nodes. Parent
            # translation; child signed scale, translation, 90/180/270 Z rot.
            par=np.array([.23,.31,.17]);boxes=[];nodes=[dict(children=[1,2],translation=par.tolist())]
            for j in range(2):
                t=rng.uniform(.6,3.7,3);scale=rng.uniform(.7,1.8,3);scale[0]*=(-1 if (k+j)%3==0 else 1)
                angle=int(rng.integers(0,4));q=angle*np.pi/2
                nodes.append(dict(mesh=0,translation=t.tolist(),rotation=[0,0,float(np.sin(q/2)),float(np.cos(q/2))],scale=scale.tolist()))
                # Independent analytical signed permutation of box extents.
                x=V.astype(float)*scale;xx=x.copy()
                if angle==1:xx[:,0]=-x[:,1];xx[:,1]=x[:,0]
                elif angle==2:xx[:,0]=-x[:,0];xx[:,1]=-x[:,1]
                elif angle==3:xx[:,0]=x[:,1];xx[:,1]=-x[:,0]
                # Compute position + parent independent of loader.
                xx+=t+par;boxes.append((xx.min(0),xx.max(0)))
            d,buf=fixture(nodes);path=root/'case.glb';path.write_bytes(glb(d,buf));s=load(path);backup=root/'copy.glb';exact_copy(s,backup);assert backup.read_bytes()==path.read_bytes();backup.unlink()
            nr=0;wrong=0;bad_depth=0;bad_ids=0;tie=0;checked_traces=0;maxerr=0.;visible=0
            for a in range(3):
                for sign in (-1,1):
                    cam=camera(a,sign);r=raster(s,cam);expected=np.full((64,64),-np.inf)
                    yy,xx=np.indices(expected.shape);o=[i for i in range(3) if i!=a]
                    for low,high in boxes:
                        sel=((xx+.5)/8>=low[o[0]])&((xx+.5)/8<=high[o[0]])&((yy+.5)/8>=low[o[1]])&((yy+.5)/8<=high[o[1]])
                        expected[sel]=np.maximum(expected[sel], high[a] if sign==1 else -low[a])
                    fg=np.isfinite(expected);actual=r['face']>=0;wrong+=int((fg!=actual).sum());common=fg&actual;visible+=int(fg.sum());err=np.abs(r['depth'][common]-expected[common]);bad_depth+=int((err>1e-8).sum());maxerr=max(maxerr,float(err.max(initial=0)));nr+=expected.size;tie+=int(r['ties'].sum())
                    # Audit projected source identity with explicit traces at
                    # random visible and empty pixel centers.
                    for pix in [np.flatnonzero(fg),np.flatnonzero(~fg)]:
                        if not len(pix):continue
                        for p in rng.choice(pix,min(8,len(pix)),replace=False):
                            y,x=divmod(int(p),64);q=trace(s,cam,x,y);checked_traces+=1
                            if bool(q['hits'])!=bool(fg[y,x]):bad_ids+=1
                            elif q['first_hit'] is not None:
                                hit=q['first_hit'];face=hit['global_face'];bad_ids+=int(face!=r['face'][y,x] or hit['local_face']!=face%12 or hit['node']!=1+face//12)
            out.append(dict(case=k,rays=nr,visible=visible,bad_mask=wrong,bad_depth=bad_depth,max_depth_error=maxerr,tied_pixels=tie,source_trace_checks=checked_traces,bad_source_trace=bad_ids,exact_copy=True,authorized=False))
    assert not any(a[k] for a in out for k in ('bad_mask','bad_depth','bad_source_trace'))
    return dict(schema='ns11-analytic-static-box-v1',seed=seed,cases=out,totals={k:sum(a[k] for a in out) for k in ('rays','visible','bad_mask','bad_depth','tied_pixels','source_trace_checks','bad_source_trace')},max_depth_error=max(a['max_depth_error'] for a in out),exact_copies=len(out),authorized=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--cases',type=int,default=24);p.add_argument('--out',required=True);a=p.parse_args();out=score(a.seed,a.cases)
    with Path(a.out).open('x') as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
    print(out['totals'])
if __name__=='__main__':main()
