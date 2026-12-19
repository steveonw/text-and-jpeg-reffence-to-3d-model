"""NS.2 optional independent CPU3D silhouette/projection cross-check.

The classification experiment itself uses the discrete ray renderer. This check
exports exact boundary quads as triangles and compares calibrated CPU3D unlit
mask coverage; it does not pretend CPU3D's photometric model matches the fitter.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import negative_space_ns2 as m


def triangles(occ):
    vertices=[];faces=[]
    for f,n in enumerate(m.NORMALS.astype(int)):
        ax=int(np.flatnonzero(n)[0]);step=int(n[ax])
        edge=occ & ~np.roll(occ,-step,axis=ax)
        # Fixture body has margin from grid boundaries.
        centers=np.argwhere(edge).astype(float)+.5+n*.5
        u=np.eye(3)[(ax+1)%3];v=np.eye(3)[(ax+2)%3]
        if np.dot(np.cross(u,v),n)<0:v=-v
        corners=np.stack([-.5*u-.5*v,.5*u-.5*v,.5*u+.5*v,-.5*u+.5*v])
        q=(centers[:,None,:]+corners[None,:,:])/36.
        start=len(vertices)*4
        # vertices list stores quads; final stacked flatten
        for quad in q:vertices.append(quad)
        i=np.arange(len(q),dtype=int)*4+start
        faces.extend(np.stack([i,i+1,i+2],1).tolist());faces.extend(np.stack([i,i+2,i+3],1).tolist())
    return np.concatenate(vertices,axis=0),np.array(faces,int)


def cam_record(name):
    d=m._unit(m.VIEWS[name]);up=np.array([0.,1.,0.])
    if abs(d@up)>.95:up=np.array([0.,0.,-1.])
    right=m._unit(np.cross(up,d));up=m._unit(np.cross(d,right))
    center=np.array(m.GRID)/72
    return dict(projection="orthographic",ortho_height=m.H/36.,
                position=(center+(70/36)*d).tolist(),target=center.tolist(),up=up.tolist(),
                near=.01,far=10.)


def run():
    if os.environ.get("CPU3D_PYTHON"):sys.path.insert(0,os.environ["CPU3D_PYTHON"])
    import cpu3d
    cases=[(m.Hypothesis("flat"),True),(m.Hypothesis("paint",6.,1.,45,0),False),
           (m.Hypothesis("groove",6.,0.,0,2),False),(m.Hypothesis("pocket",6.5,1.5,90,7),True),
           (m.Hypothesis("through",6.,1.,45,10),False)]
    names=("top","side_z","east","new_diag","bottom")
    rows=[]
    for h,handle in cases:
        occ,_=m.geometry(h,handle);v,f=triangles(occ)
        scene=dict(camera=cam_record(names[0]),environment=dict(background=dict(top="#bbbbbb",bottom="#bbbbbb"),
            ground=False,fog=None),objects=[dict(id="body",shape=dict(type="mesh",positions=v.ravel().tolist(),
            indices=f.ravel().tolist()),material=dict(color="#888888",doubleSided=True,specular=0))])
        view=cpu3d.StaticView(scene,m.W,m.H,shadows=False,backend="native",unlit=True)
        dep=m.render_features(h,handle,"ambient",names).mask
        for i,name in enumerate(names):
            _,ids=view.frame_with_ids(cam_record(name));other=ids.faces>=0
            same=int((other&dep[i]).sum());union=int((other|dep[i]).sum())
            rows.append(dict(kind=h.kind,handle=handle,view=name,dda_pixels=int(dep[i].sum()),
                             cpu3d_pixels=int(other.sum()),xor=int((other^dep[i]).sum()),iou=same/max(1,union)))
    return dict(schema="ns2-projection-crosscheck-v1",views=len(rows),min_iou=min(r["iou"] for r in rows),
                mean_iou=float(np.mean([r["iou"] for r in rows])),exact_masks=sum(not r["xor"] for r in rows),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(m.canonical(run()))
