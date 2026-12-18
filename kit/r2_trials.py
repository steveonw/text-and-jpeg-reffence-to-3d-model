"""Frozen Step 08G recipes. Reconstruction and held-out evaluation are separate commands."""
import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

KIT = Path(__file__).resolve().parent
ROOT = KIT.parent
BOX = "--box=-0.34,0.34,-0.01,1.01,-0.15,0.15"
CLAY = ",".join(f"{k}:{k+18}" for k in range(1,9))
RECIPES = {
    "eight": ["--carve","1-8",BOX],
    "body": ["--carve","1-8,14-18",BOX,"--depth",CLAY],
    "head": ["--carve","1-18","--colour","1-13","--cboost","9-13",
             "--box=-0.125,0.125,0.80,1.008,-0.125,0.125","--vs","0.000833","--keep","all"]
}
MODEL = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def run(out, key, args):
    cmd = [sys.executable,"-u",str(KIT/"r2_carve.py"),"--outdir",str(out),"--out",key,*args]
    log = out/(key+".log")
    t = time.perf_counter()
    with log.open("w") as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        if hasattr(os, "wait4"):
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            peak = usage.ru_maxrss / (1024**2 if sys.platform=="darwin" else 1024)
        else:
            proc.wait()
            peak = None
        if proc.returncode:
            raise RuntimeError(f"{key} failed. See {log}")
    elapsed = time.perf_counter()-t
    result = json.loads(log.read_text().splitlines()[-1])
    result.update(args=args, wall_seconds=round(elapsed,3),
                  peak_rss_mib=round(peak,1) if peak is not None else None,
                  occ_sha256=sha(out/(key+"_occ.npy")))
    print(key, result["triangles"], result["wall_seconds"], result["peak_rss_mib"], flush=True)
    return result


def trim(data, body):
    v, f, c = [data[k] for k in ("V","F","C")]
    keep = (v[:,1] < .852) if body else (v[:,1] >= .842)
    f = f[keep[f].all(axis=1)]
    used, idx = np.unique(f.ravel(), return_inverse=True)
    return v[used], idx.reshape(-1,3), c[used]


def shrink(v, f, is_head):
    """The original r2_final inward displacement at the published 1.5 px slack."""
    v = v.astype(float)
    fn = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:,i], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12
    if (n[:,[0,2]]*v[:,[0,2]]).sum(1).mean() < 0:
        n = -n
    offset = np.where(is_head, 1.5/5362.8+.5/1200, 1.5/1090+.5/400)
    return (v-n*offset[:,None]).astype("f4")


def build(out, group, depth_support="legacy"):
    paired = group == "paired"
    images = ROOT/"data/round2/images"
    files = [images.parent/"cameras.json"] + [images/f"R2-{i:02d}.png" for i in range(1, 27 if paired else 9)]
    if paired:
        model = ROOT/"models/depth_anything_v2_small.onnx"
        if not model.is_file() or sha(model) != MODEL:
            raise ValueError("Run bash tools/setup.sh and verify the pinned depth model")
        files.append(model)
    inputs = {str(p.relative_to(ROOT)):sha(p) for p in files}
    versions = ["scipy","numpy","scikit-image","Pillow"] + (["onnxruntime"] if paired else [])
    manifest = dict(inputs=inputs, group=group, python=platform.python_version(),
                    versions={k:importlib.metadata.version(k) for k in versions}, runs={}, models=[])
    out.mkdir(parents=True, exist_ok=False)
    for suffix,tol in (("slack","1.5"), ("zero","0")):
        for method in ("voxel","signed"):
            name = f"{method}-{suffix}"
            for part in (["body","head"] if paired else ["eight"]):
                key = part+"-"+name
                args = ["--method",method,"--tol",tol,"--miss","0",*RECIPES[part]]
                if part == "body":
                    args += ["--depth-support", depth_support]
                    if depth_support == "paired":
                        args.append("--audit-support")
                manifest["runs"][key] = run(out,key,args)
            if paired:
                with np.load(out/f"body-{name}.npz") as data:
                    bv,bf,bc = trim(data,True)
                with np.load(out/f"head-{name}.npz") as data:
                    hv,hf,hc = trim(data,False)
                v,f,c = np.vstack([bv,hv]),np.vstack([bf,hf+len(bv)]),np.vstack([bc,hc])
                head = np.arange(len(v))>=len(bv)
            else:
                with np.load(out/f"eight-{name}.npz") as data:
                    v,f,c = [data[k] for k in ("V","F","C")]
                head = np.zeros(len(v),bool)
            for corrected in ([False,True] if suffix=="slack" else [False]):
                label = name + ("-bias" if corrected else "")
                vertices = shrink(v,f,head) if corrected else v
                np.savez(out/(label+".npz"),V=vertices,F=f.astype("i4"),C=c)
                manifest["models"].append(label)
            (out/"build.json").write_text(json.dumps(manifest,indent=2)+"\n")


def evaluate(folder, models, category):
    for name in models:
        cmd = [sys.executable,str(KIT/"r2_score.py"),str(folder/("score-"+name)),
               "--model",str(folder/(name+".npz")),"--method","triangles","--inputs",category]
        with (folder/(name+".score.log")).open("x") as log:
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
        print("Scored",name,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["eight","paired","score"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--depth-support", choices=["legacy", "paired"],
                        help="paired group only. Default reproduces the frozen 08G index rule")
    a = parser.parse_args()
    if a.depth_support and a.phase != "paired":
        parser.error("--depth-support requires the paired group")
    if a.phase == "score":
        info = json.loads((a.folder/"build.json").read_bytes())
        evaluate(a.folder,info["models"],"paired-clay" if info["group"]=="paired" else "color-only")
    else:
        build(a.folder,a.phase,a.depth_support or "legacy")
