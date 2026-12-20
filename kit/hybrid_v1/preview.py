"""Static GLB preview with the unchanged Studio C++ rasterizer (no geometry edits)."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, json, struct, io, hashlib, subprocess, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from native import Raster,basis,unit

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def linear_to_srgb(x): return np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055)
def srgb_to_linear(x): return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)

def read_glb(src):
    raw=Path(src).read_bytes()
    if len(raw)<28 or struct.unpack_from('<4sII',raw)!=(b'glTF',2,len(raw)): raise ValueError("Expected a GLB 2.0 file")
    n,kind=struct.unpack_from('<I4s',raw,12)
    if kind!=b'JSON': raise ValueError("Missing JSON chunk")
    doc=json.loads(raw[20:20+n])
    size,kind=struct.unpack_from('<I4s',raw,20+n)
    if kind!=b'BIN\0' or size!=len(raw)-28-n: raise ValueError("Expected one embedded BIN chunk")
    buf=memoryview(raw)[28+n:]
    if doc.get('extensionsRequired') or any('uri' in b for b in doc['buffers']) or len(doc['buffers'])!=1:
        raise ValueError("Unsupported required extension or external buffer; export ordinary static GLB")
    def view(i):
        v=doc['bufferViews'][i];off=v.get('byteOffset',0)
        return buf[off:off+v['byteLength']]
    def accessor(i):
        a=doc['accessors'][i]
        if 'sparse' in a: raise ValueError("Sparse accessors not supported")
        dt=np.dtype({5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        cols={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]
        v=doc['bufferViews'][a['bufferView']]
        arr=np.ndarray((a['count'],cols),dtype=dt,buffer=view(a['bufferView']),offset=a.get('byteOffset',0),strides=(v.get('byteStride',cols*dt.itemsize),dt.itemsize))
        if a.get('normalized') and dt.kind in 'iu': return np.maximum(arr.astype('f4')/np.iinfo(dt).max,-1)
        return arr
    images={}
    def texsample(texidx,uv):
        t=doc['textures'][texidx];idx=t['source']
        if idx not in images:
            im=doc['images'][idx]
            if 'bufferView' not in im: raise ValueError("External images unsupported")
            images[idx]=np.asarray(Image.open(io.BytesIO(view(im['bufferView']))).convert('RGB'),dtype='f4')/255
        im=images[idx];h,w=im.shape[:2]
        sampler=doc['samplers'][t['sampler']] if 'sampler' in t else {}
        def coords(c,sz,mode):
            if mode==10497:c=np.mod(c,1)
            elif mode==33648:c=1-np.abs(np.mod(c,2)-1)
            elif mode==33071:c=np.clip(c,0,1)
            else:raise ValueError(mode)
            return c*(sz-1)
        x=coords(uv[:,0],w,sampler.get('wrapS',10497));y=coords(uv[:,1],h,sampler.get('wrapT',10497))
        x0=x.astype('i4');y0=y.astype('i4');x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1);u=(x-x0)[:,None];v=(y-y0)[:,None]
        return ((1-u)*(1-v)*im[y0,x0]+u*(1-v)*im[y0,x1]+(1-u)*v*im[y1,x0]+u*v*im[y1,x1]).astype('f4')
    ps=[];ns=[];cs=[];fs=[];offset=0;modules=[]
    def walk(i,parent,ancestors):
        nonlocal offset
        if i in ancestors: raise ValueError("Cyclic node hierarchy")
        node=doc['nodes'][i]
        if 'skin' in node: raise ValueError("Skin not supported; export a static pose")
        if 'matrix' in node:M=np.array(node['matrix']).reshape(4,4).T
        else:
            M=np.eye(4)
            M[:3,:3]=Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix()@np.diag(node.get('scale',[1,1,1]))
            M[:3,3]=node.get('translation',[0,0,0])
        M=parent@M;A=M[:3,:3];T=M[:3,3]
        if 'mesh' in node:
            mesh=doc['meshes'][node['mesh']]
            modules.append(node.get('name',mesh.get('name',str(i))))
            for q in mesh['primitives']:
                if q.get('mode',4)!=4 or 'targets' in q or q.get('extensions'): raise ValueError("Only ordinary static triangle primitives supported")
                attr=q['attributes'];p=(accessor(attr['POSITION'])@A.T+T).astype('f4')
                f=(accessor(q['indices']).ravel() if 'indices' in q else np.arange(len(p))).reshape(-1,3).astype('u4')
                if len(f)==0 or f.max()>=len(p): raise ValueError("Empty primitive or invalid indices")
                if np.linalg.det(A)<0:f=f[:,[0,2,1]]
                if 'NORMAL' in attr:norm=unit(accessor(attr['NORMAL'])@np.linalg.inv(A)).astype('f4')
                else:
                    norm=np.zeros_like(p);fn=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
                    for j in range(3): np.add.at(norm,f[:,j],fn)
                    norm=unit(norm)
                mat=doc['materials'][q['material']].get('pbrMetallicRoughness',{}) if 'material' in q else {}
                c=np.tile(np.array(mat.get('baseColorFactor',[1,1,1,1])[:3],'f4'),(len(p),1))
                if 'baseColorTexture' in mat:
                    t=mat['baseColorTexture']
                    if t.get('extensions'): raise ValueError("Texture transform unsupported")
                    c*=srgb_to_linear(texsample(t['index'],accessor(attr['TEXCOORD_'+str(t.get('texCoord',0))])))
                if 'COLOR_0' in attr:c*=accessor(attr['COLOR_0'])[:,:3]
                c=np.clip(linear_to_srgb(c)*255,0,255).astype('f4')
                ps.append(p);ns.append(norm);cs.append(c);fs.append(f+offset);offset+=len(p)
        for child in node.get('children',[]):walk(child,M,ancestors|{i})
    for i in doc['scenes'][doc.get('scene',0)]['nodes']:walk(i,np.eye(4),set())
    if not ps:raise ValueError("No mesh in active scene")
    p,n,c,f=map(np.concatenate,(ps,ns,cs,fs))
    if not all(np.isfinite(v).all() for v in (p,n,c)):raise ValueError("Nonfinite mesh data")
    return p,n,c,f,modules

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--frames',type=int,default=72,help='orbit frames; 0 skips video')
    ap.add_argument('--width',type=int,default=1000);ap.add_argument('--height',type=int,default=750)
    ap.add_argument('--yaw',type=float,default=25);ap.add_argument('--pitch',type=float,default=18)
    ap.add_argument('--mode',choices=['shaded','unlit','clay'],default='shaded')
    a=ap.parse_args()
    if a.frames<0 or min(a.width,a.height)<64 or a.width%2 or a.height%2 or not -89<=a.pitch<=89:
        ap.error('Use even dimensions >=64, frames >=0 and pitch within +/-89')
    start=time.monotonic();a.out.mkdir(parents=True,exist_ok=True);original=sha(a.source)
    p,n,c,f,modules=read_glb(a.source);center=(p.min(0)+p.max(0))/2
    p=p-center;radius=float(np.linalg.norm(p[:,[0,2]],axis=1).max());height=float(np.abs(p[:,1]).max())
    if radius+height<=0:raise ValueError("Zero-size geometry")
    # Fixed scale fits the entire orbit, including pitch.
    pitch=np.radians(a.pitch);half_h=radius*abs(np.sin(pitch))+height*abs(np.cos(pitch))
    scale=.44*min(a.width/max(radius,1e-9),a.height/max(half_h,1e-9))
    r=Raster()
    def render(yaw,mode):
        R=basis(-yaw,a.pitch);q=p@R.T
        q[:,:2]=q[:,:2]*scale+np.array([a.width/2,a.height/2],dtype='f4')
        light=unit(np.array([-.5,-.7,.8],np.float32))@R
        if mode=='clay':rgb=np.tile((153+73*(n@light))[:,None],(1,3))
        elif mode=='shaded':rgb=c*(.64+.36*np.maximum(n@light,0))[:,None]
        else:rgb=c
        return Image.fromarray(r(q,f,(a.height,a.width),rgb))
    for name,yaw,mode in [('hero',a.yaw,a.mode),('side',a.yaw+90,a.mode),('rear',a.yaw+180,a.mode),('clay',a.yaw,'clay')]:
        render(yaw,mode).save(a.out/(name+'.png'))
    if a.frames:
        output=a.out/'turntable.mp4'
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{a.width}x{a.height}','-framerate',f'{a.frames}/8','-i','-','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
        ff=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for i in range(a.frames):ff.stdin.write(render(a.yaw+360*i/a.frames,a.mode).tobytes())
        finally:ff.stdin.close()
        if ff.wait()!=0 or not output.stat().st_size:raise RuntimeError("Video encoding failed")
    if sha(a.source)!=original:raise RuntimeError("Input changed during preview")
    report=dict(source_sha256=original,raster_sha256=sha(Path(__file__).with_name('raster.cpp')),source_unchanged=True,vertices=len(p),triangles=len(f),modules=len(modules),mode=a.mode,frames=a.frames,seconds=round(time.monotonic()-start,3),limitations='Static base color and vertex normals; vertex-sampled textures; no PBR, transparency, shadows, animation or certified accuracy.')
    (a.out/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
