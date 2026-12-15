#!/usr/bin/env python3
"""Step 1 of the kit: per picture, a silhouette (rembg) and a relative depth guess (Depth Anything V2 Small, ONNX, CPU).
Only the pictures are used here; the true depth is read only to score the silhouettes."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import json, sys, time
import numpy as np, onnxruntime as ort
from PIL import Image
from rembg import new_session, remove

GT = f"{ROOT}/out/mug/gt"; OUT = f"{ROOT}/out/mug/prep"
import os; os.makedirs(OUT, exist_ok=True)
cams = json.load(open(f"{GT}/cameras.json"))
seg = new_session(sys.argv[1] if len(sys.argv) > 1 else "u2netp")
so = ort.SessionOptions(); so.intra_op_num_threads = 2
dep = ort.InferenceSession(f"{ROOT}/models/depth_anything_v2_small.onnx", so, providers=["CPUExecutionProvider"])
inp = dep.get_inputs()[0].name
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

t_seg = t_dep = 0; ious = []
for i, c in enumerate(cams):
    img = Image.open(f"{GT}/{c['file']}").convert("RGB"); W, H = img.size
    a = time.time()
    m = np.asarray(remove(img, session=seg, only_mask=True), np.uint8)
    t_seg += time.time() - a
    a = time.time()
    x = (np.asarray(img.resize((518, 518), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
    d = dep.run(None, {inp: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]       # relative inverse depth
    d = np.asarray(Image.fromarray(d.astype(np.float32), mode="F").resize((W, H), Image.BILINEAR))
    t_dep += time.time() - a
    np.save(f"{OUT}/{i:02d}_mask.npy", m); np.save(f"{OUT}/{i:02d}_invdepth.npy", d)
    truth = np.fromfile(f"{GT}/views/{i:02d}.depth", np.float32).reshape(H, W) > 0
    mm = m > 127; ious.append((mm & truth).sum() / (mm | truth).sum())
n = len(cams)
print(json.dumps({"views": n, "rembg_s_per_view": round(t_seg / n, 2), "depth_s_per_view": round(t_dep / n, 2),
                  "silhouette_iou_vs_truth": [round(float(v), 3) for v in ious]}))
