"""Score a Kai model against the true surface rebuilt from the supplied 16-bit depth maps.
  python3 r2_eval.py MODEL.npz [--align] [--name label]
Distances are in % of Kai's height (1% is about 1.7 cm on a 1.7 m person).
  accuracy     = how far the model's surface points are from the true surface (does it have extra stuff?)
  completeness = how far true surface points are from the model (does it miss or bulge?)
  depth error  = per camera, |model depth - true depth| where both see Kai"""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import argparse, json, numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--name", default="")
ap.add_argument("--align", action="store_true", help="search a small x/y/z shift first (for models not in world coordinates)")
ap.add_argument("--views", default="1,2,3,4,5,6,7,8,14,15,16,17,18")
ap.add_argument("--cams", default=f"{ROOT}/data/round2/cameras.json")
ap.add_argument("--depth", default=f"{ROOT}/data/round2/depth")
ap.add_argument("--json", default="")
A = ap.parse_args()
CAM = {int(v["id"][3:]): v for v in json.load(open(A.cams))["views"]}


def vecs(c): return [np.array(c[n], np.float64) for n in ("origin", "right", "down", "toward_camera")]


def true_depth(k):
    q = np.asarray(Image.open(f"{A.depth}/R2-{k:02d}.png")).astype(np.float64)
    return np.where(q > 0, (q - 32768) / 54500, np.nan)


def unproject(k, step=2):
    c = CAM[k]; o, r, d, t = vecs(c); D = true_depth(k)[::step, ::step]
    j, i = np.mgrid[0:D.shape[0], 0:D.shape[1]] * step; ok = np.isfinite(D)
    u = (i[ok] + .5 - c["centre_px"][0]) / c["pixels_per_unit"]; v = (j[ok] + .5 - c["centre_px"][1]) / c["pixels_per_unit"]
    return o + u[:, None] * r + v[:, None] * d + D[ok][:, None] * t


views = [int(v) for v in A.views.split(",")]
T = np.concatenate([unproject(k) for k in views]); T = T[np.unique(np.round(T / 0.0015).astype(np.int64), axis=0, return_index=True)[1]]
M = np.load(A.model); V = M["V"].astype(np.float64)
treeT = cKDTree(T)
if A.align:
    best = (1e9, 0, 0, 0); sub = V[::7]
    for dx in np.arange(-0.02, 0.0201, 0.002):
        for dz in np.arange(-0.02, 0.0201, 0.002):
            e = np.median(treeT.query(sub + [dx, 0, dz])[0])
            if e < best[0]: best = (e, dx, 0, dz)
    for dy in np.arange(-0.01, 0.0101, 0.001):
        e = np.median(treeT.query(sub + [best[1], dy, best[3]])[0])
        if e < best[0]: best = (e, best[1], dy, best[3])
    V = V + best[1:]; print(f"aligned by shift x {best[1]:+.3f} y {best[2]:+.3f} z {best[3]:+.3f}")
acc = treeT.query(V)[0] * 100; comp = cKDTree(V).query(T)[0] * 100


def stats(a): return {"median": round(float(np.median(a)), 3), "mean": round(float(a.mean()), 3), "p90": round(float(np.percentile(a, 90)), 3),
                      "within_0.5pct": round(float((a <= 0.5).mean()), 3), "within_1pct": round(float((a <= 1).mean()), 3)}


regions = {"head": T[:, 1] > 0.855, "hands": (np.abs(T[:, 0]) > 0.21) & (T[:, 1] < 0.62),
           "legs+feet": T[:, 1] < 0.45, "torso+arms": (T[:, 1] >= 0.45) & (T[:, 1] <= 0.855) & ~((np.abs(T[:, 0]) > 0.21) & (T[:, 1] < 0.62))}
out = {"model": A.name or A.model, "accuracy": stats(acc), "completeness": stats(comp),
       "completeness_by_region_median": {r: round(float(np.median(comp[m])), 3) for r, m in regions.items()},
       "completeness_by_region_p90": {r: round(float(np.percentile(comp[m], 90)), 3) for r, m in regions.items()}}
# per-camera depth error and outline match against the true mask (level views)
per = {}
import sys; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from r2_zbuf import mesh_points, zbuffer
Fm = M["F"]; edge = np.median(np.linalg.norm(V[Fm[:, 1]] - V[Fm[:, 0]], axis=1)) * 1090
PS = mesh_points(V, Fm, n=max(3, int(np.ceil(edge / 0.6))))
for k in [1, 2, 3, 4, 5, 6, 7, 8]:
    D = true_depth(k); zb = zbuffer(PS, CAM[k], D.shape); sil = np.isfinite(zb); tm = np.isfinite(D)
    both = sil & tm; e = (zb[both] - D[both]) * 100
    per[k] = {"outline_iou": round(float((sil & tm).sum() / (sil | tm).sum()), 4), "depth_err_median": round(float(np.median(np.abs(e))), 3),
              "depth_err_p90": round(float(np.percentile(np.abs(e), 90)), 3), "depth_bias_median": round(float(np.median(e)), 3)}
out["per_camera"] = per
out["mean_outline_iou_vs_true"] = round(float(np.mean([p["outline_iou"] for p in per.values()])), 4)
out["mean_depth_err_median"] = round(float(np.mean([p["depth_err_median"] for p in per.values()])), 3)
print(json.dumps(out, indent=1))
if A.json: json.dump(out, open(A.json, "w"), indent=1)
