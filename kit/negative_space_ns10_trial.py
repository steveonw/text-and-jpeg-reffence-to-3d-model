"""Synthetic actual triangle meshes, separated public planning, acquisition,
preview freeze and private scoring. Pure read-only proposals.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from negative_space_ns8 import (Packet,View,FG,BG,packet_digest,propose,verify,model_digest,digest,canonical)
from negative_space_ns8_operator import choose
from negative_space_ns8_cli import write_packet,read_packet,write_json
from negative_space_ns8_trial import fixture as old_fixture
from negative_space_ns9 import plan,sealed,check
from negative_space_ns9_trial import acquisition
from negative_space_ns10 import (Mesh,Grid,lattice_mesh,mesh_hash,scan,trace,propose_mesh,verify_preview,rollback,
    bind_packet,audit,validate,boundary_keys,grid_dict)
from negative_space_ns10_cli import write_mesh,read_mesh,write_obj,read_spec,verify_obj
GROUPS=("nub","bridge","mixed","protected_neighbor","tight_roi","non_lattice","pocket","handle","misleading","false_nub","clean")
def read(p):return json.loads(Path(p).read_text())
def box_mesh(lo,hi):
    g=np.zeros((2,2,2),bool);g[0,0,0]=True
    m=lattice_mesh(g,Grid((0.,0.,0.),1.,(2,2,2)))
    return Mesh(np.asarray(lo)+m.positions*(np.asarray(hi)-np.asarray(lo)),m.faces,m.rgb,m.material)
def join(meshes):
    v=[];f=[];c=[];mat=[];off=0
    for m in meshes:v.append(m.positions);f.append(m.faces+off);c.append(m.rgb);mat.append(m.material);off+=len(m.positions)
    return validate(Mesh(np.concatenate(v),np.concatenate(f),np.concatenate(c),np.concatenate(mat)))
def scramble(m,rng):
    # Source indices and attributes deliberately nontrivial; preserve exact
    # original per-vertex RGB and per-face material, not just uniform color.
    order=rng.permutation(len(m.positions));back=np.empty(len(order),int);back[order]=np.arange(len(order));fo=rng.permutation(len(m.faces))
    rgb=rng.integers(20,236,size=m.positions.shape,dtype=np.uint8)
    material=rng.integers(0,17,size=len(m.faces),dtype=np.int32)
    return Mesh(m.positions[order].copy(),back[m.faces[fo]].astype(np.int64),rgb,material)
def views(t,family):
    return tuple(View(f"{family}-{a}-{n}",family,a,n,"mask",np.where(t.any(a),FG,BG).astype(np.uint8)) for a in range(3) for n in (-1,1))
def fixture(group,rng):
    if group in ("handle","misleading"):
        p,e,t,c=old_fixture("handle" if group=="handle" else "misleading_material",rng);g=p.grid
        # allow a one-cell halo around editable voxels; this doesn't establish
        # evidence for extra cells, which still require original strict masks.
        # Keep original ROI for faithful decomposition of NS.8 proposals.
        s=Grid(tuple(float(x) for x in rng.integers(-5,6,3)),float(rng.choice([.25,.5,1.])),g.shape)
        return scramble(lattice_mesh(g,s),rng),s,p,e,t,c
    s=Grid(tuple(float(x) for x in rng.integers(-5,6,3)),float(rng.choice([.25,.5,1.])),(16,16,16))
    t=np.zeros(s.shape,bool);roi=np.zeros_like(t);prot=np.zeros_like(t)
    dx,dy,dz=map(int,rng.integers(-1,2,3))
    def sl(x,y,z):return tuple(slice(a+d,b+d) for (a,b),d in zip((x,y,z),(dx,dy,dz)))
    if group in ("bridge","mixed"):
        t[sl((4,12),(4,8),(5,11))]=True;t[sl((4,7),(8,12),(5,11))]=True;t[sl((8,11),(8,12),(5,11))]=True
        g=t.copy();g[sl((7,8),(10,11),(7,9))]=True;roi[sl((5,10),(8,13),(5,11))]=True
        if group=="mixed":
            t[12+dx,6+dy,7+dz]=True;roi[sl((10,14),(4,9),(5,10))]=True
    else:
        t[sl((4,12),(4,12),(4,12))]=True;g=t.copy()
        if group in ("nub","protected_neighbor","tight_roi","non_lattice","false_nub"):
            t[12+dx,7+dy,7+dz]=True;roi[sl((10,14),(5,10),(5,10))]=True
            if group=="protected_neighbor":prot[11+dx,7+dy,7+dz]=True
            if group=="tight_roi":roi[:]=False;roi[12+dx,7+dy,7+dz]=True
        elif group=="pocket":
            g[11+dx,7+dy,7+dz]=False;roi[sl((9,14),(5,10),(5,10))]=True
        elif group=="clean":roi[sl((3,13),(3,13),(3,13))]=True
        else:raise ValueError(group)
    c=np.full(s.shape+(3,),110,np.uint8);reference=t.copy()
    if group=="false_nub":t=g.copy() # shared erroneous input proposes a nonexistent but connected nub
    p=Packet(g,c,roi,prot,views(reference,"A"));e=Packet(g,c,roi,prot,views(t,"B"))
    if group=="non_lattice":
        lo=np.array(s.origin)+s.pitch*np.array([4+dx,4+dy,4+dz]);hi=np.array(s.origin)+s.pitch*np.array([12+dx,12+dy,12+dz]);m=box_mesh(lo,hi)
    else:m=lattice_mesh(g,s)
    return scramble(m,rng),s,p,e,t,c

def prepare(out,seed,repeats):
    out.mkdir(parents=True,exist_ok=False);pub=out/"public";priv=out/"private";pub.mkdir();priv.mkdir()
    rng=np.random.default_rng(seed);groups=[g for g in GROUPS for _ in range(repeats)];rng.shuffle(groups);items=[];keys=[]
    for i,group in enumerate(groups):
        ident=digest([seed,i,"ns10"])[:16];m,s,p,e,t,c=fixture(group,rng)
        d=pub/ident;d.mkdir();write_mesh(d/"mesh.npz",m);write_json(d/"spec.json",grid_dict(s));write_packet(d/"template.npz",p)
        # Source truth and later independent simulated reference mask separate.
        k=priv/ident;k.mkdir();write_packet(k/"external.npz",e)
        with (k/"truth.npz").open("xb") as f:np.savez_compressed(f,truth=t,color=c)
        items.append(dict(id=ident,mesh=mesh_hash(m),spec=digest(grid_dict(s)),template=packet_digest(p)))
        keys.append(dict(id=ident,group=group,truth=model_digest(t,c),external=packet_digest(e)))
    write_json(pub/"manifest.json",dict(schema="ns10-public-v1",items=items));write_json(priv/"key.json",dict(schema="ns10-private-v1",seed=seed,repeats=repeats,items=keys));print("prepared",len(items))

def inputs(public):
    f=read(public/"manifest.json")
    if f["schema"]!="ns10-public-v1" or len({r["id"] for r in f["items"]})!=len(f["items"]):raise ValueError("manifest")
    for r in f["items"]:
        d=public/r["id"];m=read_mesh(d/"mesh.npz");s=read_spec(d/"spec.json");t=read_packet(d/"template.npz")
        if mesh_hash(m)!=r["mesh"] or digest(grid_dict(s))!=r["spec"] or packet_digest(t)!=r["template"]:raise ValueError("input changed")
        yield r["id"],m,s,t

def predictions(public,out):
    out.mkdir(parents=True,exist_ok=False);items=[]
    for ident,m,s,t in inputs(public):
        p,bind=bind_packet(m,s,t);_,_,j=propose(p,choose(p));q=plan(p,j,96,"occlusion_two")
        d=out/ident;d.mkdir();write_packet(d/"packet.npz",p)
        row=dict(id=ident,binding=bind,journal=j,request=q,packet=packet_digest(p));write_json(d/"prediction.json",row)
        items.append(dict(id=ident,sha256=digest(row)))
    f=sealed(dict(schema="ns10-pred-freeze-v1",public=digest(read(public/"manifest.json")),items=items));write_json(out/"freeze.json",f);print("prediction freeze",f["sha256"])

def get_freeze(root,schema,expected):
    f=check(read(root/"freeze.json"),schema)
    if f["sha256"]!=expected or len({x["id"] for x in f["items"]})!=len(f["items"]):raise ValueError("freeze mismatch")
    return f
def get_pred(pred,ident,idx):
    d=pred/ident;r=read(d/"prediction.json");p=read_packet(d/"packet.npz")
    if digest(r)!=idx[ident] or packet_digest(p)!=r["packet"]:raise ValueError("changed prediction")
    verify(p,r["journal"]);return p,r
def acquire(batch,pred,predhash,out,faults):
    f=get_freeze(pred,"ns10-pred-freeze-v1",predhash);idx={r["id"]:r["sha256"] for r in f["items"]}
    if f["public"]!=digest(read(batch/"public/manifest.json")):raise ValueError("changed public manifest")
    keys={r["id"]:r for r in read(batch/"private/key.json")["items"]};out.mkdir(parents=True,exist_ok=False);items=[]
    for ident,m,s,t in inputs(batch/"public"):
        p,z=get_pred(pred,ident,idx);k=batch/"private"/ident
        with np.load(k/"truth.npz",allow_pickle=False) as f:truth=f["truth"];color=f["color"]
        e=read_packet(k/"external.npz")
        if model_digest(truth,color)!=keys[ident]["truth"] or packet_digest(e)!=keys[ident]["external"]:raise ValueError("truth changed")
        scenarios=["honest"]
        if faults and keys[ident]["group"]=="misleading":scenarios+=["B_wrong","both_wrong","dishonest_anchors"]
        if faults and keys[ident]["group"] in ("nub","bridge"):scenarios+=["unavailable"]
        if faults and keys[ident]["group"]=="false_nub":scenarios+=["both_wrong","shared_bad_all"]
        d=out/ident;d.mkdir();write_packet(d/"external.npz",e)
        rows={}
        for scenario in scenarios:
            rs,reg=acquisition(p,z["journal"],z["request"],truth,"both_wrong" if scenario=="shared_bad_all" else scenario)
            maskfile="external.npz";chosen=e
            if scenario=="shared_bad_all":
                candidate,_=verify(p,z["journal"]);chosen=Packet(p.grid,p.color,p.roi,p.protected,views(candidate,"B"))
                maskfile="external-shared.npz";write_packet(d/maskfile,chosen)
            rows[scenario]=dict(response=rs,registry=reg,registry_pin=digest(reg),mask_available=scenario!="unavailable",mask_file=maskfile,mask_digest=packet_digest(chosen))
        r=dict(id=ident,external=packet_digest(e),scenarios=rows);write_json(d/"replies.json",r);items.append(dict(id=ident,sha256=digest(r)))
    fr=sealed(dict(schema="ns10-reply-freeze-v1",prediction=predhash,items=items));write_json(out/"freeze.json",fr);print("reply freeze",fr["sha256"])
def get_reply(replies,ident,idx):
    d=replies/ident;r=read(d/"replies.json");e=read_packet(d/"external.npz")
    if digest(r)!=idx[ident] or packet_digest(e)!=r["external"]:raise ValueError("reply changed")
    extra={}
    for scenario,a in r["scenarios"].items():
        if a["mask_file"] not in ("external.npz","external-shared.npz"):raise ValueError("invalid mask file")
        extra[scenario]=e if a["mask_file"]=="external.npz" else read_packet(d/a["mask_file"])
        if packet_digest(extra[scenario])!=a["mask_digest"]:raise ValueError("changed scenario mask")
    return extra,r
def preview(public,pred,predhash,replies,replyhash,out):
    f=get_freeze(pred,"ns10-pred-freeze-v1",predhash);h=get_freeze(replies,"ns10-reply-freeze-v1",replyhash)
    if f["public"]!=digest(read(public/"manifest.json")) or h["prediction"]!=predhash:raise ValueError("freeze chain")
    pi={r["id"]:r["sha256"] for r in f["items"]};ri={r["id"]:r["sha256"] for r in h["items"]}
    out.mkdir(parents=True,exist_ok=False);items=[]
    for ident,m,s,template in inputs(public):
        p,z=get_pred(pred,ident,pi);e,re=get_reply(replies,ident,ri);d=out/ident;d.mkdir();scenarios={}
        for scenario,a in re["scenarios"].items():
            ext=e[scenario] if a["mask_available"] else None
            r,c,sc=propose_mesh(m,s,p,z["journal"],(z["request"],a["response"],a["registry"],a["registry_pin"]),ext)
            folder=d/scenario;folder.mkdir();write_json(folder/"receipt.json",r)
            if c is not None:
                write_mesh(folder/"candidate.npz",c,r);write_obj(folder/"candidate-preview.obj",c)
            scenarios[scenario]=dict(receipt=r["sha256"],candidate=r["candidate"])
        row=dict(id=ident,scenarios=scenarios);write_json(d/"manifest.json",row);items.append(dict(id=ident,sha256=digest(row)))
    fr=sealed(dict(schema="ns10-preview-freeze-v1",prediction=predhash,replies=replyhash,items=items));write_json(out/"freeze.json",fr);print("preview freeze",fr["sha256"])

def check_lattice_rays(sc,grid):
    checked=0
    for a in range(3):
        g=np.moveaxis(grid,a,0)
        for u in range(g.shape[1]):
            for v in range(g.shape[2]):
                line=g[:,u,v];depth=np.flatnonzero(np.diff(np.r_[False,line,False]));r=trace(sc,a,-1,u,v)
                if r["reasons"] or [e["depth"] for e in r["events"]]!=depth.tolist():raise AssertionError("analytic lattice ray mismatch")
                checked+=1
    return checked

def score(batch,pred,predhash,replies,replyhash,previews,previewhash,out):
    f=get_freeze(pred,"ns10-pred-freeze-v1",predhash);h=get_freeze(replies,"ns10-reply-freeze-v1",replyhash);v=get_freeze(previews,"ns10-preview-freeze-v1",previewhash)
    if f["public"]!=digest(read(batch/"public/manifest.json")) or h["prediction"]!=predhash or v["prediction"]!=predhash or v["replies"]!=replyhash:raise ValueError("chain")
    pi={r["id"]:r["sha256"] for r in f["items"]};ri={r["id"]:r["sha256"] for r in h["items"]};vi={r["id"]:r["sha256"] for r in v["items"]};frozen=[]
    for ident,m,s,t in inputs(batch/"public"):
        p,z=get_pred(pred,ident,pi);e,re=get_reply(replies,ident,ri);d=previews/ident;manifest=read(d/"manifest.json")
        if digest(manifest)!=vi[ident] or set(manifest["scenarios"])!=set(re["scenarios"]):raise ValueError("preview manifest changed")
        sc=scan(m,s);checked=check_lattice_rays(sc,p.grid)
        for scenario,a in re["scenarios"].items():
            ext=e[scenario] if a["mask_available"] else None;folder=d/scenario;r=read(folder/"receipt.json");c=read_mesh(folder/"candidate.npz",r) if (folder/"candidate.npz").exists() else None
            verify_obj(folder/"candidate-preview.obj",c)
            if r["sha256"]!=manifest["scenarios"][scenario]["receipt"] or r["candidate"]!=manifest["scenarios"][scenario]["candidate"]:raise ValueError("preview receipt changed")
            riargs=(z["request"],a["response"],a["registry"],a["registry_pin"])
            verify_preview(m,s,p,z["journal"],r,c,riargs,ext)
            # Source arrays have not been modified; inverse restores exact
            # source copy after validating the full frozen preview.
            old=rollback(m,s,p,z["journal"],r,c,riargs,ext)
            if mesh_hash(old)!=mesh_hash(m):raise AssertionError("rollback")
            new=scan(c,s).grid if c is not None else p.grid
            frozen.append((ident,scenario,p,z,r,new,checked if scenario=="honest" else 0))
    keys={r["id"]:r for r in read(batch/"private/key.json")["items"]};rows=[]
    for ident,scenario,p,z,r,new,checked in frozen:
        k=batch/"private"/ident
        with np.load(k/"truth.npz",allow_pickle=False) as f:t=f["truth"];color=f["color"]
        if model_digest(t,color)!=keys[ident]["truth"]:raise ValueError("truth changed")
        add=new&~p.grid;rem=p.grid&~new;raw=np.array(z["journal"]["add"],int);rawrem=np.array(z["journal"]["remove"],int)
        row=dict(id=ident,group=keys[ident]["group"],scenario=scenario,status=r["status"],guards=r["guards"],lattice=int(r["lattice"]),source_faces=r["source_audit"]["faces"],
            retained_faces=len(r["retained_source_faces"]),removed_faces=len(r["removed_source_faces"]),new_faces=r["face_parent"].count(-1),rays_checked=checked,authorized=int(r["authorized"]),
            proposed_right_add=int(t.ravel()[raw].sum()),proposed_wrong_add=int((~t.ravel()[raw]).sum()),proposed_right_remove=int((~t.ravel()[rawrem]).sum()),proposed_wrong_remove=int(t.ravel()[rawrem].sum()),
            preview_right_add=int((add&t).sum()),preview_wrong_add=int((add&~t).sum()),preview_right_remove=int((rem&~t).sum()),preview_wrong_remove=int((rem&t).sum()),
            protected_delta=int(((new!=p.grid)&p.protected).sum()),outside_delta=int(((new!=p.grid)&~p.roi).sum()),remaining_wrong=int((new!=t).sum()))
        for key in ("supported","veto","conflict","unresolved"):
            ids=np.asarray(r["overlay"][key],int);row[key+"_right"]=int(t.ravel()[ids].sum());row[key+"_wrong"]=int((~t.ravel()[ids]).sum())
        rows.append(row)
    def agg(z):
        return dict(cases=len(z),previews=sum(r["status"]=="unapproved_lattice_preview" for r in z),**{k:sum(r[k] for r in z) for k in z[0] if k not in ("id","group","scenario","status","guards")}) if z else {}
    summary={}
    for scenario in sorted({r["scenario"] for r in rows}):
        z=[r for r in rows if r["scenario"]==scenario]
        summary[scenario]=dict(all=agg(z),groups={g:agg([r for r in z if r["group"]==g]) for g in sorted({r["group"] for r in z})},guards=dict(__import__("collections").Counter(a for r in z for a in r["guards"])))
    write_json(out,dict(schema="ns10-score-v1",freeze=previewhash,rows=rows,summary=summary));print("scored",len(rows))
    for k,v in summary.items():
        print(k,v["all"],v["guards"])
        for group,a in v["groups"].items():print(group,{n:a[n] for n in ("previews","proposed_right_add","proposed_right_remove","preview_right_add","preview_right_remove","preview_wrong_add","preview_wrong_remove","supported_right","supported_wrong")})

def resolution(out):
    """Two actual physical boxes with a narrow gap; coarse/fine center sampling
    compared to analytic geometry. Rotated boxes also scored independently.
    """
    result=[]
    for gap in (.25,.40,.60):
        lo=np.array([3.,4.,4.]);hi=np.array([7.1,10.,10.]);lo2=np.array([7.1+gap,4.,4.]);hi2=np.array([12.,10.,10.]);m=join([box_mesh(lo,hi),box_mesh(lo2,hi2)])
        for pitch in (1.,.25):
            s=Grid((0.,0.,0.),pitch,(int(16/pitch),)*3);sc=scan(m,s)
            pts=np.moveaxis(np.indices(s.shape),0,-1)*pitch+pitch/2
            truth=((pts>lo)&(pts<hi)).all(-1)|((pts>lo2)&(pts<hi2)).all(-1)
            result.append(dict(kind="gap",gap=gap,pitch=pitch,mesh_components=audit(m)["components"],grid_components=int(ndi.label(sc.grid)[1]),occupied=int(sc.grid.sum()),
                unknown=int((~sc.known).sum()),known_errors=int(((sc.grid!=truth)&sc.known).sum())))
    for degrees in (17,31,45):
        m=box_mesh([4.,5.,4.],[12.,11.,12.]);theta=np.deg2rad(degrees);r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
        m=Mesh((m.positions-8)@r.T+8,m.faces,m.rgb,m.material);s=Grid((0.,0.,0.),1.,(16,16,16));sc=scan(m,s)
        pts=(np.moveaxis(np.indices(s.shape),0,-1)+.5-8)@r+8;truth=((pts>[4,5,4])&(pts<[12,11,12])).all(-1)
        result.append(dict(kind="rotated",angle=degrees,unknown=int((~sc.known).sum()),known_errors=int(((sc.grid!=truth)&sc.known).sum()),occupied=int(sc.grid.sum()),grid_components=int(ndi.label(sc.grid)[1])))
    write_json(out,dict(schema="ns10-resolution-v1",results=result));print(result)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("command",choices=("prepare","predict","acquire","preview","score","resolution"));a.add_argument("--batch",type=Path);a.add_argument("--seed",type=int,default=9302026);a.add_argument("--repeats",type=int,default=3);a.add_argument("--pred",type=Path);a.add_argument("--predhash");a.add_argument("--replies",type=Path);a.add_argument("--replyhash");a.add_argument("--previews",type=Path);a.add_argument("--previewhash");a.add_argument("--out",type=Path);a.add_argument("--faults",action="store_true");x=a.parse_args()
    if x.command=="prepare":prepare(x.batch,x.seed,x.repeats)
    elif x.command=="predict":predictions(x.batch/"public",x.pred)
    elif x.command=="acquire":acquire(x.batch,x.pred,x.predhash,x.replies,x.faults)
    elif x.command=="preview":preview(x.batch/"public",x.pred,x.predhash,x.replies,x.replyhash,x.previews)
    elif x.command=="score":score(x.batch,x.pred,x.predhash,x.replies,x.replyhash,x.previews,x.previewhash,x.out)
    else:resolution(x.out)
