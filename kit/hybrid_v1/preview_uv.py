"""Preview with sharp textures. Same camera, light and options as preview.py, but pictures are read at every pixel, not only at triangle corners.
preview.py and raster.cpp stay the default and are unchanged; label pictures from this one as "per-pixel preview".
  python preview_uv.py model.glb --out preview --frames 72        python preview_uv.py --selftest
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,ctypes as ct,io,json,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
from preview import read_glb,sha,srgb_to_linear
from native import basis,unit


def load(path):
    """positions, normals, tint (linear), uv, texture number per point, faces, names, textures [(linear image, wrapS, wrapT)]"""
    import struct
    p,n,_,f,names=read_glb(path)                       # the stock reader checks the file and applies node transforms, in the same order
    raw=Path(path).read_bytes();k=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+k]);buf=memoryview(raw)[28+k:]
    def view(i): v=doc['bufferViews'][i];o=v.get('byteOffset',0);return buf[o:o+v['byteLength']]
    def acc(i):
        a=doc['accessors'][i];dt=np.dtype({5121:'u1',5123:'<u2',5126:'<f4'}[a['componentType']]);c={'VEC2':2,'VEC3':3,'VEC4':4}[a['type']];v=doc['bufferViews'][a['bufferView']]
        r=np.ndarray((a['count'],c),dt,view(a['bufferView']),a.get('byteOffset',0),(v.get('byteStride',c*dt.itemsize),dt.itemsize));return r.astype('f4')/(np.iinfo(dt).max if dt.kind=='u' else 1)
    M={33071:0,10497:1,33648:2};images=[];known={};T=[];U=[];K=[]
    def walk(i):
        node=doc['nodes'][i]
        if 'mesh' in node:
            for q in doc['meshes'][node['mesh']]['primitives']:
                at=q['attributes'];m=doc['accessors'][at['POSITION']]['count'];mat=(doc['materials'][q['material']] if 'material' in q else {}).get('pbrMetallicRoughness',{});c=np.tile(np.array(mat.get('baseColorFactor',[1,1,1,1])[:3],'f4'),(m,1));uv=np.zeros((m,2),'f4');t=-1
                if 'COLOR_0' in at:c*=acc(at['COLOR_0'])[:,:3]
                if 'baseColorTexture' in mat:
                    r=mat['baseColorTexture'];uv=acc(at[f"TEXCOORD_{r.get('texCoord',0)}"]);j=r['index']
                    if j not in known:
                        x=doc['textures'][j];s=doc['samplers'][x['sampler']] if 'sampler' in x else {};im=np.asarray(Image.open(io.BytesIO(view(doc['images'][x['source']]['bufferView']))).convert('RGB'),'f4')/255
                        known[j]=len(images);images.append((np.ascontiguousarray(srgb_to_linear(im),'f4'),M[s.get('wrapS',10497)],M[s.get('wrapT',10497)]))
                    t=known[j]
                T.append(c);U.append(uv);K.append(np.full(m,t,'i4'))
        for c in node.get('children',[]):walk(c)
    for i in doc['scenes'][doc.get('scene',0)]['nodes']:walk(i)
    T,U,K=map(np.concatenate,(T,U,K))
    if len(T)!=len(p) or not np.isfinite(U).all(): raise ValueError('Texture data does not match the geometry')
    return p,n,T,U,K,f,names,images


class RasterUV:
    def __init__(s,images=()):
        with tempfile.TemporaryDirectory() as d:
            lib=Path(d)/'raster_uv.so';subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(Path(__file__).resolve().with_name('raster_uv.cpp')),'-o',str(lib)],check=True);s.lib=ct.CDLL(str(lib))
        P,I=ct.c_void_p,ct.c_int;s.lib.texture_add.argtypes=[P,I,I,I,I];s.lib.draw_uv.argtypes=[I,I,P,P,I]+[P]*6;s.lib.texture_add.restype=s.lib.draw_uv.restype=None;s.lib.textures_clear()
        for im,a,b in images:s.lib.texture_add(im.ctypes.data,im.shape[1],im.shape[0],a,b)
    def __call__(s,q,f,shape,tint,uv,tex,light,back=230.):
        a=[np.ascontiguousarray(v,t) for v,t in ((q,'f4'),(f,'u4'),(tint,'f4'),(uv,'f4'),(tex,'i4'),(light,'f4'))];z=np.full(shape,-np.inf,'f4');im=np.full((*shape,3),back,'f4')
        s.lib.draw_uv(shape[1],shape[0],a[0].ctypes.data,a[1].ctypes.data,len(a[1]),z.ctypes.data,*[v.ctypes.data for v in a[2:]],im.ctypes.data);return im


class Scene:
    def __init__(s,path):
        s.p,s.n,s.tint,s.uv,s.tex,s.f,s.names,im=load(path);s.p=s.p-(s.p.min(0)+s.p.max(0))/2;s.textures=len(im);s.r=RasterUV(im);s.radius=float(np.linalg.norm(s.p[:,[0,2]],axis=1).max());s.height=float(abs(s.p[:,1]).max())
        if s.radius+s.height<=0: raise ValueError('Zero-size geometry')
    def draw(s,yaw,pitch,w,h,mode='shaded',ss=2,zoom=1.,focus=(0,0,0)):
        """focus: point to centre on, measured from the middle of the model (glTF axes, metres)"""
        a=np.radians(pitch);k=.44*zoom*min(w/max(s.radius,1e-9),h/max(s.radius*abs(np.sin(a))+s.height*abs(np.cos(a)),1e-9))*ss;R=basis(-yaw,pitch);q=(s.p-np.asarray(focus,'f4'))@R.T;q[:,:2]=q[:,:2]*k+np.array([w*ss/2,h*ss/2],'f4')
        light=unit(np.array([-.5,-.7,.8],'f4'))@R;g=s.n@light;clay=mode=='clay'
        im=s.r(q,s.f,(h*ss,w*ss),np.ones_like(s.tint) if clay else s.tint,s.uv,np.full(len(s.p),-1) if clay else s.tex,(153+73*g)/255 if clay else (.64+.36*np.maximum(g,0) if mode=='shaded' else np.ones(len(s.p))))
        if ss>1:im=im.reshape(h,ss,w,ss,3).mean((1,3))
        return Image.fromarray((im+.5).clip(0,255).astype('u1'))


def selftest():
    # a tilted picture must land where the arithmetic says, in all three wrap modes; far away it must turn into its average, not into noise
    rng=np.random.default_rng(4);im=srgb_to_linear(rng.random((32,32,3)).astype('f4')).astype('f4');worst=0
    for mode in (0,1,2):
        r=RasterUV([(im,mode,mode)]);A=np.array([[171.,-38.],[44.,160.]]);o=np.array([22.,60.]);sq=np.array([[0,0],[1,0],[1,1],[0,1]],float);q=np.c_[sq@A+o,np.zeros(4)];uv=sq*(1.4,1.3)-(.2,.15);got=r(q,[[0,1,2],[0,2,3]],(260,260),np.ones((4,3)),uv,np.zeros(4),np.ones(4),0.)
        y,x=np.mgrid[0:260,0:260]+.5;s=(np.stack([x,y],-1)-o)@np.linalg.inv(A);ok=((s>.01)&(s<.99)).all(-1);t=s*(1.4,1.3)-(.2,.15);t=np.clip(t,0,1) if mode==0 else t;t=t*32-.5;i=np.floor(t).astype(int);d=t-i
        w=(lambda i:np.clip(i,0,31)) if mode==0 else (lambda i:i%32) if mode==1 else (lambda i:np.where(i%64<32,i%64,63-i%64));want=sum(im[w(i[...,1]+b),w(i[...,0]+a)]*(np.where(a,d[...,0],1-d[...,0])*np.where(b,d[...,1],1-d[...,1]))[...,None] for a in (0,1) for b in (0,1))
        want=np.where(want<=.0031308,12.92*want,1.055*want**(1/2.4)-.055)*255;worst=max(worst,float(abs(got-want)[ok].max()))
    assert worst<.6,worst
    c=np.indices((256,256)).sum(0)%2;r=RasterUV([(np.repeat(c[...,None],3,2).astype('f4'),1,1)]);q=np.array([[0,0,0],[16,0,0],[16,16,0],[0,16,0]],float);g=r(q,[[0,1,2],[0,2,3]],(16,16),np.ones((4,3)),[[0,0],[1,0],[1,1],[0,1]],np.zeros(4),np.ones(4));assert abs(g-187.5).max()<1.5,g.min()
    print(f'per-pixel preview: position, bilinear and 3 wrap modes within {worst:.2f}/255, far textures stay calm: passed')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);ap.add_argument('source',type=Path,nargs='?');ap.add_argument('--out',type=Path);ap.add_argument('--selftest',action='store_true');ap.add_argument('--frames',type=int,default=72);ap.add_argument('--width',type=int,default=1000);ap.add_argument('--height',type=int,default=750)
    ap.add_argument('--yaw',type=float,default=25);ap.add_argument('--pitch',type=float,default=18);ap.add_argument('--mode',choices=['shaded','unlit','clay'],default='shaded');ap.add_argument('--smooth',type=int,default=2,help='samples per pixel side, 1 to 4');a=ap.parse_args()
    if a.selftest:return selftest()
    if not a.source or not a.out: ap.error('model and --out are required')
    if a.frames<0 or min(a.width,a.height)<64 or a.width%2 or a.height%2 or not -89<=a.pitch<=89 or not 1<=a.smooth<=4: ap.error('Use even dimensions >=64, frames >=0, pitch within +/-89, smooth 1 to 4')
    t0=time.monotonic();a.out.mkdir(parents=True,exist_ok=True);before=sha(a.source);s=Scene(a.source);D=lambda y,m=a.mode,w=a.width,h=a.height,p=a.pitch:s.draw(y,p,w,h,m,a.smooth)
    for n,y,m in (('hero',a.yaw,a.mode),('side',a.yaw+90,a.mode),('rear',a.yaw+180,a.mode),('clay',a.yaw,'clay')):D(y,m).save(a.out/(n+'.png'))
    h=a.height*2//3;w=int(np.clip(h*1.08*s.radius/max(s.height,1e-9),h*.45,h*1.8));sheet=Image.new('RGB',(w*3,h*4))        # the six views the skill asks for, in color and in clay
    for i,y in enumerate((0,45,-45,90,-90,180)):
        for j,m in enumerate((a.mode,'clay')):sheet.paste(D(y,m,w,h,6),(w*(i%3),h*(i//3+2*j)))
    sheet.save(a.out/'views.png')
    if a.frames:
        ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{a.width}x{a.height}','-framerate',f'{a.frames}/8','-i','-','-c:v','libx264','-threads','2','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/'turntable.mp4')],stdin=subprocess.PIPE)
        try:
            for i in range(a.frames):ff.stdin.write(D(a.yaw+360*i/a.frames).tobytes())
        finally:ff.stdin.close()
        if ff.wait():raise RuntimeError('Video encoding failed')
    if sha(a.source)!=before:raise RuntimeError('Input changed during preview')
    r=dict(source_sha256=before,renderer='per-pixel preview (preview_uv.py)',source_unchanged=True,vertices=len(s.p),triangles=len(s.f),modules=len(s.names),textures=s.textures,mode=a.mode,frames=a.frames,seconds=round(time.monotonic()-t0,3),limitations='Base color textures only; straight camera; no PBR, transparency, shadows or animation.');(a.out/'audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__':main()
