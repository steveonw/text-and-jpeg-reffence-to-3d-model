"""Independent per-parent coverage and source/preview correspondence audit.
Uses saved GLBs and receipt IDs, not clipping or brush builder."""
import json
from pathlib import Path
import numpy as np
from negative_space_ns11 import load
from negative_space_ns12 import EPS,canonical,need
def main():
 import argparse
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--trial',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();T=args.trial
 rows=[]
 for a in json.loads((T/'scores.json').read_text())['rows']:
  if a['status']!='unapproved_preview':continue
  tag=a['id'];mode=a['mode'];s=load(T/'public'/f'{tag}.glb');p=json.loads((T/'public'/f'{tag}.json').read_text())
  r=json.loads((T/'previews'/f'{tag}-{mode}.json').read_text());c=r['certificate'];v=load(T/'previews'/f'{tag}-{mode}.glb')
  o=np.array(p['origin']);b=np.array(p['basis']);scale=p['scale'];q=(s.positions-o)@b/scale;t=(v.positions-o)@b/scale
  parents=c['outside_parent_faces']+c['cap_parent_faces'];ff=v.faces[len(c['retained_faces']):]
  sums={i:0. for i in c['touched_faces']};outside_error=0.;cap_error=0.;bary_error=0.
  u=q[:,:2]-np.array(p['center']);field=p['radius']-(np.linalg.norm(u,axis=1) if p['shape']=='round' else abs(u).max(1))
  for j,(i,f) in enumerate(zip(parents,ff)):
   src=q[s.faces[i]];xy=t[f,:2];M=np.c_[src[:,:2],np.ones(3)].T
   w=np.linalg.solve(M,np.c_[xy,np.ones(3)].T).T
   bary_error=max(bary_error,float(max(0,-w.min(),w.max()-1)))
   base=w@src[:,2];displacement=p['delta']*np.maximum(0,w@field[s.faces[i]])/p['radius']
   if j<len(c['outside_parent_faces']):outside_error=max(outside_error,float(abs(t[f,2]-base).max()))
   else:cap_error=max(cap_error,float(abs(t[f,2]-base-displacement).max()))
   sums[i]+=float(np.cross(t[f[1]]-t[f[0]],t[f[2]]-t[f[0]])[2]/2)
  area_error=max(abs(ar-np.cross(q[s.faces[i,1]]-q[s.faces[i,0]],q[s.faces[i,2]]-q[s.faces[i,0]])[2]/2) for i,ar in sums.items())
  need(max(area_error,outside_error,cap_error,bary_error)<EPS,'parent coverage or height mismatch: '+tag+' '+mode)
  rows.append(dict(id=tag,mode=mode,parent_count=len(sums),max_projected_area_error=float(area_error),max_stationary_height_error=outside_error,max_signed_cap_height_error=cap_error,max_barycentric_outside=bary_error))
 result=dict(schema='ns19-parent-audit-v1',rows=rows,counts=dict(previews=len(rows),parent_count=sum(r['parent_count'] for r in rows),max_projected_area_error=max(r['max_projected_area_error'] for r in rows),max_stationary_height_error=max(r['max_stationary_height_error'] for r in rows),max_signed_cap_height_error=max(r['max_signed_cap_height_error'] for r in rows),max_barycentric_outside=max(r['max_barycentric_outside'] for r in rows)))
 with args.out.open('xb') as f:f.write(canonical(result)+b'\n')
 print(result['counts'])
if __name__=='__main__':main()
