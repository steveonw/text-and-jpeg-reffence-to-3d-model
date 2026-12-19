"""Synthetic NS8 fixtures: prepare only, freeze private key and separate visible packets."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from dataclasses import replace
from negative_space_ns8 import Packet,View,FG,BG,UNKNOWN,visible_ids,canonical,array_digest,packet_digest,model_digest
from negative_space_ns8_cli import write_packet,write_json
GROUPS=("solid_restore","comb","handle","misleading_material","appearance","hidden","conflict","protected","unknown","painted_arc","clean")
N=28
ORANGE=np.array([225,125,46],np.uint8);NAVY=np.array([47,58,84],np.uint8);GREY=np.array([92,97,104],np.uint8)

def fixture(group,rng):
    truth=np.zeros((N,)*3,bool);base=truth.copy();roi=np.zeros_like(truth);protected=np.zeros_like(truth);color=np.zeros(truth.shape+(3,),np.uint8)
    dx,dy,dz=map(int,rng.integers(-1,2,3))
    def box(a,x0,x1,y0,y1,z0,z1,val=True):a[x0+dx:x1+dx,y0+dy:y1+dy,z0+dz:z1+dz]=val
    semantic=False
    if group in ("solid_restore","protected","unknown","clean"):
        box(truth,5,23,6,22,9,19);base=truth.copy();box(roi,4,24,5,23,8,20)
        if group!="clean":
            w=int(rng.integers(2,5));x=int(rng.integers(9,14));y=int(rng.integers(10,15));box(base,x,x+w,y,y+3,9,19,False)
            if group=="protected":box(protected,x,x+1,y,y+3,9,19)
    elif group in ("comb","conflict"):
        box(truth,5,23,5,13,10,16)
        for k in range(4):
            x=5+5*k;end=22+int(rng.integers(-1,2));box(truth,x,x+3,13,end,10,16)
        base=truth.copy();box(base,5,8,20,25,10,16,False);box(base,15,18,20,25,10,16,False)
        box(base,8,10,17,19,10,16);box(roi,4,24,13,25,9,17)
    elif group in ("handle","painted_arc","misleading_material"):
        # Orange backing panel overlaps the arch opening in the rear view.
        box(truth,4,24,4,24,18,23);box(truth,6,22,4,14,9,18);base=truth.copy()
        color[truth]=ORANGE;box(color,6,22,4,14,9,18,NAVY)
        if group in ("handle","misleading_material"):
            for x0,x1,y0,y1 in [(9,12,14,21),(17,20,14,21),(10,19,20,23)]:
                box(truth,x0,x1,y0,y1,10,14);box(color,x0,x1,y0,y1,10,14,NAVY)
        else:
            # Painted arch on the existing back panel, no relief and no reason
            # to turn the navy/ orange color boundary into an actual opening.
            for x0,x1,y0,y1 in [(9,12,14,21),(17,20,14,21),(10,19,20,23)]:
                box(color,x0,x1,y0,y1,18,19,NAVY)
        if group=="misleading_material":
            # The similarly colored backing is visible THROUGH the actual U.
            # A semantic mask cannot distinguish the two depths.
            box(color,9,20,14,23,18,19,NAVY)
        box(roi,7,22,14,24,9,19);semantic=True
    elif group=="appearance":
        box(truth,5,23,5,23,8,20);base=truth.copy();roi=truth.copy();color[truth]=ORANGE
        box(color,12,14,5,23,8,9,NAVY);box(color,5,23,17,19,8,9,GREY)
    elif group=="hidden":
        box(truth,5,23,5,23,5,23);base=truth.copy();box(truth,10,18,10,18,10,18,False);box(roi,5,23,5,23,5,23)
    else:raise ValueError(group)
    if not color.any():color[truth]=GREY
    # RGB of reference is generated from visible hits, never hidden voxels.
    basecolor=np.zeros_like(color);known=base&truth;basecolor[known]=color[known];basecolor[base&~truth]=GREY
    if group in ("appearance","painted_arc"):
        basecolor[base&roi]=[169,27,15]
    def views(family,review=False):
        out=[]
        for a in range(3):
            for near in (-1,1):
                hit=visible_ids(truth,a,near);fg=hit>=0;rgb=np.full(hit.shape+(3,),230,np.uint8);rgb[fg]=color.reshape(-1,3)[hit[fg]]
                labels=np.where(fg,FG,BG).astype(np.uint8)
                material=None
                if semantic and not review and (a,near) in ((0,-1),(2,-1)):
                    material=fg&(rgb[:,:,2]>rgb[:,:,0]+10)&(rgb[:,:,0]<100)
                if not review and group=="unknown" and a!=2:labels[:]=UNKNOWN
                if not review and group=="conflict" and (a,near)==(2,1):
                    missing=~base.any(2)&truth.any(2);labels[missing]=BG
                if material is not None:material&=labels==FG
                # All fixtures are synthetic aligned masks; declared art modality
                # in material-cue cases ensures no accidental measured authority.
                out.append(View(f"{family}-{a}-{near}",family,a,near,"mask" if review or not semantic else "art",labels,rgb,material))
        return tuple(out)
    p=Packet(base,basecolor,roi,protected,views("A"))
    # Opposite views alone are NOT independent. B is separate declared synthetic
    # source; since same generator, genuine real-world independence untested.
    ext=Packet(base,basecolor,roi,protected,views("B",True))
    return p,ext,truth,color

def prepare(out,seed,repeats):
    out.mkdir(parents=True,exist_ok=False);pub=out/"public";priv=out/"private";ext=out/"review";pub.mkdir();priv.mkdir();ext.mkdir()
    rng=np.random.default_rng(seed);keys=[];items=[]
    order=[g for g in GROUPS for _ in range(repeats)];rng.shuffle(order)
    for i,group in enumerate(order):
        id=hashlib.sha256(f"{seed}:{i}:ns8".encode()).hexdigest()[:16];p,e,t,c=fixture(group,rng)
        write_packet(pub/f"{id}.npz",p);write_packet(ext/f"{id}.npz",e)
        with (priv/f"{id}.npz").open("xb") as f:np.savez_compressed(f,truth=t,color=c)
        items.append(dict(id=id,packet=packet_digest(p)))
        keys.append(dict(id=id,group=group,truth=model_digest(t,c),packet=packet_digest(p),review=packet_digest(e)))
    write_json(pub/"manifest.json",dict(schema="ns8-public-batch-v1",items=items))
    write_json(priv/"key.json",dict(schema="ns8-private-key-v1",seed=seed,repeats=repeats,items=keys))
    return len(items)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--repeats",type=int,default=6);a=p.parse_args();print("prepared",prepare(a.out,a.seed,a.repeats))
