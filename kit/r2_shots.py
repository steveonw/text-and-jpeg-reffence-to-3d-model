"""Render a kit NPZ or published OBJ archive from Round 2 cameras and an optional turntable."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from render import ROOT, export_archive, renderer_options, run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("views", nargs="?", default="1,2,3,4,5,6,7,8")
parser.add_argument("--turn", type=int, default=0)
renderer_options(parser)
args = parser.parse_args()
model, out, turn = args.model, args.out, args.turn
views = [int(v) for v in args.views.split(",")]
CAM = {int(v["id"][3:]): v for v in json.loads((ROOT/"data/round2/cameras.json").read_text())["views"]}
if turn < 0 or any(k not in CAM for k in views):
    parser.error("Use a nonnegative turn count and valid camera numbers")
out.mkdir(exist_ok=True, parents=True)
if model.name.endswith(".obj.gz"):
    mj = out/"model.json"
    export_archive(model, mj)
elif model.suffix == ".npz":
    mj = model.with_name(model.stem + "_model.json")
    with np.load(model) as d, mj.open("w") as stream:
        V, F, C = d["V"], d["F"], d["C"]
        json.dump({"positions": V.ravel().round(5).tolist(),
                   "indices": F[:, [0, 2, 1]].ravel().tolist(),
                   "colors": C.ravel().round(4).tolist()}, stream)
else:
    parser.error("Expected a kit .npz or .obj.gz model")
W = H = 640; D = 30.0; shots = []
for k in views:
    c = CAM[k]; o = np.array(c['origin']); r = np.array(c['right']); dn = np.array(c['down']); t = np.array(c['toward_camera'])
    s = c['pixels_per_unit']; cx, cy = c['centre_px']
    tgt = o + r * (640 - cx) / s + dn * (640 - cy) / s                 # world point at the image centre
    fov = 2 * math.degrees(math.atan(640 / s / D))
    shots.append({'name': f'R2-{k:02d}', 'target': tgt.tolist(), 'pos': (tgt + t * D).tolist(), 'fov': fov})
if turn:
    c = CAM[1]; s = c['pixels_per_unit']; fov = 2 * math.degrees(math.atan(640 / s / D)); el = math.radians(8)
    for i in range(turn):
        a = 2 * math.pi * i / turn; t = np.array([-math.sin(a) * math.cos(el), math.sin(el), math.cos(a) * math.cos(el)])
        tgt = np.array([0, 0.5, 0]); shots.append({'name': f'turn_{i:03d}', 'target': tgt.tolist(), 'pos': (tgt + t * D).tolist(), 'fov': fov})
job = out/"job.json"
job.write_text(json.dumps({"model": str(mj), "out": str(out), "W": W, "H": H, "shots": shots}))
run("round2", args, str(job))
