"""Named, vertex-colored parts-first mesh construction in Z-up coordinates; GLB export converts to Y-up."""
import math,collections,struct,json
import numpy as np
from scipy.interpolate import PchipInterpolator
pi=math.pi
sin,cos=math.sin,math.cos
rng=np.random.default_rng(1408)
GROUPS=collections.OrderedDict();counts=collections.Counter();group=None;part_count=0
def reset():
 global group,part_count
 GROUPS.clear();counts.clear();group=None;part_count=0
def grp(name):
 global group
 group=name;GROUPS.setdefault(name,[])
def col(s):
 if isinstance(s,str):return np.array([int(s[i:i+2],16) for i in (0,2,4)],np.float32)
 return np.asarray(s,np.float32)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def triq(a,b,c,d):return [(a,b,c),(a,c,d)]
def add(p,f,c,cat='part',flat=False):
 global part_count
 p=np.asarray(p,np.float32);f=np.asarray(f,np.int32);a,b,d=(p-p.mean(0))[f.T];fn=np.cross(b-a,d-a)
 # Signed volume ensures consistent closed-part winding. Open sheets have deliberate two-sided surfaces.
 if (a*fn).sum()<0:f=f[:,[0,2,1]];fn=-fn
 C=col(c)
 if C.ndim==1:C=np.tile(C,(len(p),1))
 if flat:
  p=p[f].reshape(-1,3);C=C[f].reshape(-1,3);N=np.repeat(unit(fn),3,axis=0);f=np.arange(len(p),dtype='i4').reshape(-1,3)
 else:
  N=np.zeros_like(p)
  for i in range(3):np.add.at(N,f[:,i],fn)
  N=unit(N)
 GROUPS[group].append((p,f,N,np.clip(C,0,255)));counts[cat]+=1;part_count+=1
def lathe_rows(rows,N=16):
 p=[];f=[]
 for v in rows:p.extend(v)
 for i in range(len(rows)-1):
  for j in range(N):f+=triq(i*N+j,i*N+(j+1)%N,(i+1)*N+(j+1)%N,(i+1)*N+j)
 for j in range(1,N-1):f.extend([(0,j+1,j),((len(rows)-1)*N,(len(rows)-1)*N+j,(len(rows)-1)*N+j+1)])
 return np.array(p),np.array(f)
def ellipsoid(cen,r,c,cat='organic',N=28,M=18,rot=None,jitter=0,colorfun=None,flat=False,seed=1):
 # poles are near zero to avoid repeated vertices; smooth normals and real rounded part
 rr=np.asarray(r,float);cen=np.asarray(cen,float);rows=[];rg=np.random.default_rng(seed);a0=rg.uniform(0,2*pi,3)
 for i in range(M+1):
  t=.006+(pi-.012)*i/M
  row=[]
  for j in range(N):
   a=2*pi*j/N;u=np.array([sin(t)*cos(a),sin(t)*sin(a),cos(t)])
   q=1+jitter*(.49*sin(5*a+2*t+a0[0])+.31*sin(7*t-3*a+a0[1])+.2*cos(11*a+8*t+a0[2]))
   row.append(rr*u*q)
  rows.append(row)
 p,f=lathe_rows(rows,N)
 loc=p.copy()
 if rot is not None:p=p@np.asarray(rot).T
 p+=cen
 C=colorfun(loc,rr) if colorfun else c
 add(p,f,C,cat,flat)
def tube(pts,radii,c,N=16,steps=6,cat='swept part',aspect=1.,bark=False,colorfun=None):
 pts=np.asarray(pts,float);radii=np.asarray(radii,float);ts=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
 ts=ts/ts[-1];t=np.linspace(0,1,(len(pts)-1)*steps+1)
 pp=PchipInterpolator(ts,pts,axis=0)(t);rad=PchipInterpolator(ts,radii)(t)
 K=np.gradient(pp,axis=0);rows=[];colors=[];base=col(c);prev=None
 for i,(v,d,r) in enumerate(zip(pp,K,rad)):
  d=unit(d)
  if prev is None:
   w=np.cross(d,[0,0,1])
   if np.linalg.norm(w)<.1:w=np.cross(d,[0,1,0])
  else:
   w=prev-d*np.dot(prev,d)
   if np.linalg.norm(w)<.02:w=np.cross(d,[0,1,0])
  w=unit(w);prev=w.copy();q=unit(np.cross(d,w));row=[]
  for j in range(N):
   a=2*pi*j/N;wr=1+(0.08*sin(5*a+i*.13)+.053*cos(9*a-i*.10)) if bark else 1
   row.append(v+wr*r*(w*cos(a)*aspect+q*sin(a)))
   colors.append(base*(.84+.15*(.5+.5*cos(j*2*pi/3))+.07*sin(i*.9+j*.8)) if bark else base)
  rows.append(row)
 p,f=lathe_rows(rows,N)
 C=colorfun(p,t,rad,N) if colorfun else np.array(colors)
 add(p,f,C,cat)
def polyhedron(p,f,c,cat='polyhedron',flat=True):add(p,f,c,cat,flat)
def rod(a,b,r,c,cat='branch',N=10):
 tube([a,b],[r,r*.90],c,N,2,cat)
def frame_rot(yaw):
 a=math.radians(yaw);return np.array([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1]],np.float32)
def orient(a,b):
 d=unit(np.array(b)-np.array(a));u=np.cross(d,[0,0,1])
 if np.linalg.norm(u)<.001:u=np.cross(d,[0,1,0])
 u=unit(u);w=np.cross(d,u)
 # local z long axis
 return np.column_stack([u,w,d])
def capsule(a,b,r1,r2,c,cat='limb',N=18):
 tube([a,np.array(a)*.73+np.array(b)*.27,np.array(a)*.24+np.array(b)*.76,b],[r1*.74,r1,r2,r2*.58],c,N,4,cat)
def export(path, glossy_modules=()):
 global part_count
 path=str(path);chunks=[];vv=[];aa=[];meshes=[];nodes=[];offset=0
 def addbuf(arr,typ,component,target):
  nonlocal offset
  arr=np.ascontiguousarray(arr);blob=arr.tobytes();assert offset%4==0
  vi=len(vv);vv.append(dict(buffer=0,byteOffset=offset,byteLength=len(blob),target=target));chunks.append(blob);offset+=len(blob)
  idx=len(aa);aa.append(dict(bufferView=vi,componentType=component,count=len(arr),type=typ));return idx
 totals={'vertices':0,'triangles':0};details=[]
 for name,items in GROUPS.items():
  if not items:continue
  p=np.concatenate([a[0] for a in items]);c=np.concatenate([a[3] for a in items]);n=np.concatenate([a[2] for a in items]);k=0;fl=[]
  for pp,ff,_,_ in items:fl.append(ff+k);k+=len(pp)
  f=np.concatenate(fl).astype('u4')
  p=p[:,[0,2,1]];p[:,2]*=-1;n=n[:,[0,2,1]];n[:,2]*=-1
  assert np.isfinite(p).all() and np.isfinite(n).all() and np.isfinite(c).all()
  ai=addbuf(p.astype('<f4'),'VEC3',5126,34962);aa[ai].update(min=p.min(0).tolist(),max=p.max(0).tolist())
  ni=addbuf(n.astype('<f4'),'VEC3',5126,34962);C=c/255.;ci=addbuf(np.where(C<=.04045,C/12.92,((C+.055)/1.055)**2.4).astype('<f4'),'VEC3',5126,34962)
  fi=addbuf(f.ravel().astype('<u4'),'SCALAR',5125,34963)
  mi=len(meshes);mi_mat=1 if name in glossy_modules else 0
  meshes.append({'name':name,'primitives':[{'attributes':{'POSITION':ai,'NORMAL':ni,'COLOR_0':ci},'indices':fi,'material':mi_mat,'mode':4}]});nodes.append({'name':name,'mesh':mi})
  totals['vertices']+=len(p);totals['triangles']+=len(f);details.append({'name':name,'parts':len(items),'triangles':len(f)})
 blob=b''.join(chunks);doc={'asset':{'version':'2.0','generator':'CPU3D Hybrid v1.0'},'scene':0,'scenes':[{'nodes':list(range(len(nodes)))}],'nodes':nodes,'meshes':meshes,'materials':[{'name':'Matte vertex colors','pbrMetallicRoughness':{'metallicFactor':0,'roughnessFactor':.8},'doubleSided':True},{'name':'Glossy vertex colors','pbrMetallicRoughness':{'metallicFactor':.08,'roughnessFactor':.3},'doubleSided':True}],'accessors':aa,'bufferViews':vv,'buffers':[{'byteLength':len(blob)}]}
 j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
 with open(path,'wb') as h:h.write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(blob))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(blob),b'BIN\0')+blob)
 return dict(parts=part_count,modules=len(nodes),**totals,categories=dict(counts),groups=details)
