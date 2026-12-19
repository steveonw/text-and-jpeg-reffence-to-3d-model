"""Array/strict OBJ mesh inspection; bind, trace, unapproved preview, verify,
rollback-to-copy. No source overwrite or production application command.
"""
import argparse,json,shutil,tempfile
from pathlib import Path
import numpy as np
from negative_space_ns8 import canonical
from negative_space_ns8_cli import read_packet,write_packet,write_json
from negative_space_ns10 import (Mesh,Grid,validate,mesh_hash,audit,scan,trace,
    _report,bind_packet,propose_mesh,verify_preview,rollback,grid_dict)

def load(p):return json.loads(Path(p).read_text())
def read_spec(path):
    x=load(path)
    if set(x)!={"origin","pitch","shape"}:raise ValueError("grid spec")
    s=Grid(tuple(x["origin"]),x["pitch"],tuple(x["shape"]));grid_dict(s);return s
def read_mesh(path,receipt=None):
    path=Path(path)
    if path.suffix.lower()==".obj":
        if receipt is not None:raise ValueError("OBJ is display-only, not lossless preview")
        vs=[];fs=[];colors=[]
        for line in path.read_text().splitlines():
            t=line.partition("#")[0].split()
            if not t:continue
            if t[0]=="v" and len(t) in (4,7):
                vs.append([float(x) for x in t[1:4]])
                if len(t)==7:
                    c=np.array([float(x) for x in t[4:7]])
                    if not np.isfinite(c).all() or (c<0).any() or (c>1).any():raise ValueError("OBJ color")
                    colors.append(np.rint(c*255).astype(np.uint8).tolist())
                else:colors.append([156,156,156])
            elif t[0]=="f" and len(t)==4 and all(x.isdecimal() and int(x)>0 for x in t[1:]):
                fs.append([int(x)-1 for x in t[1:]])
            else:raise ValueError("strict triangle OBJ: no UV, normals, groups, materials, negative indices or polygons")
        return validate(Mesh(np.array(vs,np.float64),np.array(fs,np.int64),np.array(colors,np.uint8),np.zeros(len(fs),np.int32)))
    with np.load(path,allow_pickle=False) as z:
        expected={"positions","faces","rgb","material"}|({"manifest"} if receipt is not None else set())
        if set(z.files)!=expected:raise ValueError("mesh arrays or unapproved preview metadata")
        m=validate(Mesh(z["positions"],z["faces"],z["rgb"],z["material"]))
        if receipt is not None:
            expected=dict(schema="ns10-preview-mesh-v1",status="unapproved",receipt=receipt["sha256"],mesh=mesh_hash(m),authorized=False)
            if json.loads(str(z["manifest"]))!=expected:raise ValueError("preview metadata changed")
        return m
def write_mesh(path,m,receipt=None):
    validate(m);data=dict(positions=m.positions,faces=m.faces,rgb=m.rgb,material=m.material)
    if receipt is not None:data["manifest"]=np.array(canonical(dict(schema="ns10-preview-mesh-v1",status="unapproved",receipt=receipt["sha256"],mesh=mesh_hash(m),authorized=False)))
    with Path(path).open("xb") as f:np.savez_compressed(f,**data)
def obj_text(m):
    # Visualization only, not full attribute-preserving interchange.
    lines=["# UNAPPROVED NS.10 diagnostic preview; NPZ is lossless; no texture/material/rig transfer\n"]
    for v,c in zip(m.positions,m.rgb):lines.append("v "+" ".join(format(float(x),".17g") for x in v)+" "+" ".join(format(int(x)/255,".8f") for x in c)+"\n")
    for a,b,c in m.faces:lines.append(f"f {a+1} {b+1} {c+1}\n")
    return "".join(lines)
def write_obj(path,m):
    with Path(path).open("x") as f:f.write(obj_text(m))
def verify_obj(path,c):
    path=Path(path)
    if c is None:
        if path.exists():raise ValueError("unexpected candidate display OBJ")
    elif not path.is_file() or path.read_text()!=obj_text(c):raise ValueError("candidate display OBJ changed")
def atomic_dir(out,writer):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True);temp=Path(tempfile.mkdtemp(prefix=".ns10-",dir=out.parent))
    try:
        writer(temp)
        if out.exists():raise FileExistsError(out)
        temp.rename(out)
    finally:
        if temp.exists():shutil.rmtree(temp)
def range_args(x):
    values=[x.request,x.response,x.registry,x.expected_registry]
    if any(v is not None for v in values):
        if not all(v is not None for v in values):raise ValueError("range inputs all-or-none")
        return load(x.request),load(x.response),load(x.registry),x.expected_registry
    return None
def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest="command",required=True)
    for name in ("audit","scan","trace","bind","preview","verify","rollback"):
        p=sub.add_parser(name);p.add_argument("--mesh",type=Path,required=True)
        if name!="audit":p.add_argument("--spec",type=Path,required=True)
        if name!="verify":p.add_argument("--out",type=Path,required=True)
        if name=="trace":
            for k in ("axis","near","u","v"):p.add_argument("--"+k,type=int,required=True)
        if name=="bind":p.add_argument("--template",type=Path,required=True)
        if name in ("preview","verify","rollback"):
            p.add_argument("--packet",type=Path,required=True);p.add_argument("--journal",type=Path,required=True)
            for k in ("request","response","registry","external-mask"):p.add_argument("--"+k,type=Path)
            p.add_argument("--expected-registry")
            if name!="preview":p.add_argument("--preview-dir",type=Path,required=True)
    x=ap.parse_args(argv);m=read_mesh(x.mesh)
    if x.command=="audit":write_json(x.out,dict(source=mesh_hash(m),audit=audit(m),authorized=False));return
    s=read_spec(x.spec)
    if x.command in ("scan","trace"):
        sc=scan(m,s)
        if x.command=="trace":write_json(x.out,trace(sc,x.axis,x.near,x.u,x.v));return
        def writer(d):
            write_json(d/"scan.json",_report(sc));np.savez_compressed(d/"grid.npz",grid=sc.grid,known=sc.known)
        atomic_dir(x.out,writer);return
    if x.command=="bind":
        p,r=bind_packet(m,s,read_packet(x.template))
        def writer(d):write_packet(d/"packet.npz",p);write_json(d/"binding.json",r)
        atomic_dir(x.out,writer);return
    p=read_packet(x.packet);j=load(x.journal);ri=range_args(x);ext=read_packet(x.external_mask) if x.external_mask else None
    if x.command=="preview":
        r,c,sc=propose_mesh(m,s,p,j,ri,ext)
        def writer(d):
            write_json(d/"receipt.json",r);write_json(d/"scan.json",_report(sc))
            if c is not None:
                write_mesh(d/"candidate.npz",c,r);write_obj(d/"candidate-preview.obj",c)
                if mesh_hash(read_mesh(d/"candidate.npz",r))!=r["candidate"]:raise ValueError("candidate roundtrip")
        atomic_dir(x.out,writer);return
    r=load(x.preview_dir/"receipt.json");candidate_path=x.preview_dir/"candidate.npz"
    c=read_mesh(candidate_path,r) if candidate_path.exists() else None
    verify_obj(x.preview_dir/"candidate-preview.obj",c)
    if x.command=="verify":
        verify_preview(m,s,p,j,r,c,ri,ext);print(canonical(dict(verified=True,authorized=False,receipt=r["sha256"])));return
    old=rollback(m,s,p,j,r,c,ri,ext);write_mesh(x.out,old)
if __name__=="__main__":main()
