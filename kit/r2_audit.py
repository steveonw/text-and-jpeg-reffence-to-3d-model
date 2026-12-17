"""Evaluation only. Sample reference rays independently of mesh vertex density."""
import argparse
from pathlib import Path
import json
from hashlib import sha256

import igl
import numpy as np
from PIL import Image

from render import ROOT, read_archive


def mesh(path):
    if path.name.endswith(".obj.gz"):
        v, f, _ = read_archive(path)
    else:
        with np.load(path) as d:
            v, f = d["V"], d["F"][:, [0,2,1]]
    return np.asarray(v, dtype=float), np.ascontiguousarray(f, dtype=np.int64)


def topology(v, f):
    """Count edge defects, including edges with two copies in the same direction."""
    a,b,c = v[f].transpose(1,0,2)
    cross = np.cross(b-a, c-a)
    area2 = np.linalg.norm(cross,axis=1)
    edges = np.concatenate([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]]).astype("i8")
    i,j = edges.T
    code = np.minimum(i,j)*len(v)+np.maximum(i,j)
    order = np.argsort(code)
    codes, starts, counts = np.unique(code[order],return_index=True,return_counts=True)
    winding = np.add.reduceat((i[order]<j[order]).astype("i4"),starts)
    boundary = codes[counts==1]
    connected, labels = igl.facet_components(f.astype("i8"))
    return dict(vertices=len(v), triangles=len(f), components=int(connected),
                largest_faces=int(np.bincount(labels).max()), open_edges=len(boundary),
                collar_open_edges=int(np.count_nonzero((v[boundary//len(v),1]>.83)&(v[boundary//len(v),1]<.86))),
                nonmanifold_edges=int((counts>2).sum()), winding_conflicts=int(((counts==2)&(winding!=1)).sum()),
                split_fans=int(np.count_nonzero(~igl.is_vertex_manifold(f.astype("i8")))),
                degenerate_faces=int((area2==0).sum()), duplicate_positions=len(v)-len(np.unique(v,axis=0)),
                area=float(area2.sum()/2), oriented_volume=float((a*cross).sum()/6))


def references():
    root = ROOT/"data/round2"
    cameras = json.loads((root/"cameras.json").read_bytes())["views"]
    pts, names, rows, cols = [], [], [], []
    hashes = {}
    for k, r in enumerate(cameras[:18],1):
        path = root/"depth"/(r["id"]+".png")
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as im:
            q = np.asarray(im)
        if q.shape != (1280,1280) or not np.issubdtype(q.dtype,np.integer):
            raise ValueError(path)
        y,x = np.nonzero(q[::8,::8])
        y,x = 8*y,8*x
        o,right,down,eye = [np.asarray(r[key]) for key in ("origin","right","down","toward_camera")]
        u,w = (np.column_stack([x+.5,y+.5])-r["centre_px"]).T / r["pixels_per_unit"]
        d = (q[y,x].astype(float)-32768)/54500
        pts.append(o+u[:,None]*right+w[:,None]*down+d[:,None]*eye)
        names.append(np.full(len(x),k))
        rows.append(y)
        cols.append(x)
    p,k,row,col = [np.concatenate(a) for a in (pts,names,rows,cols)]
    x,y,z = p.T
    masks = dict(all_views=np.ones(len(x),bool), level=k<=8, high_top=k>=14,
                 head=(k>=9)&(k<=13)&(y>.855),
                 nose=(k==9)&(abs(col-640)<=48)&(row>=610)&(row<710),
                 hands=(abs(x)>.24)&(y>.44)&(y<.62), collar=(y>=.838)&(y<.86),
                 backpack=(k==5)&(abs(x)<.12)&(y>.59)&(y<.79)&(z<-.06))
    return p,masks,hashes


def stats(d):
    if not len(d):
        raise ValueError("Empty measurement region")
    v = 100*d
    return dict(n=len(v), median_pct=float(np.median(v)), mean_pct=float(v.mean()),
                p90_pct=float(np.percentile(v,90)), p99_pct=float(np.percentile(v,99)),
                within_one_pct=float((v<=1).mean()))


def closest(points, target):
    v,f = target
    d2,_,_ = igl.point_mesh_squared_distance(points,v,f)
    return np.sqrt(d2)


def surface_samples(source, n=50000):
    v,f = source
    a,b,c = v[f].transpose(1,0,2)
    w = np.linalg.norm(np.cross(b-a,c-a), axis=1)
    rng = np.random.default_rng(807)
    tri = rng.choice(len(f), size=n, p=w/w.sum())
    x,y = rng.random((2,n,1))
    t = np.sqrt(x)
    return (1-t)*a[tri]+t*((1-y)*b[tri]+y*c[tri])


def delta(a,b):
    return dict(a_to_b=stats(closest(surface_samples(a),b)),
                b_to_a=stats(closest(surface_samples(b),a)))


def audit(folder, models, output, pairs):
    p,masks,hashes = references()
    report = dict(depth_sha256=hashes, sample_stride=8, units="percent of Kai height",
                  models={}, surface_deltas={})
    for name in models:
        path = folder/(name+".npz") if name!="archive" else ROOT/"results/round2/kai_r2_final.obj.gz"
        geom = mesh(path)
        d = closest(p, geom)
        checks = topology(*geom)
        report["models"][name] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                      topology=checks, reference_to_mesh={k:stats(d[m]) for k,m in masks.items()})
        print(name,checks["triangles"],checks["components"],checks["open_edges"],flush=True)
    for a,b in pairs:
        report["surface_deltas"][a+" / "+b] = delta(mesh(folder/(a+".npz")),mesh(folder/(b+".npz")))
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--exports",action="store_true")
    a = ap.parse_args()
    if a.exports:
        audit(a.folder, ["sealed","compact"], a.folder/"export-audit.json",
              [("signed-zero","sealed"), ("sealed","compact")])
    else:
        meta = json.loads((a.folder/"build.json").read_bytes())
        models = meta["models"] + (["archive"] if meta["group"]=="paired" else [])
        audit(a.folder, models, a.folder/"audit.json",
              [("voxel-zero","signed-zero"), ("voxel-slack-bias","signed-zero")])
