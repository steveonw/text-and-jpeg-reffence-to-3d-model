"""Turn a Kai score folder into full-resolution maps and a portable interactive report."""
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

BG = (18, 32, 48)
MISSING = (255, 102, 139)
EXCESS = (254, 213, 85)
SHARED = (87, 120, 144)
FAR, EVEN, NEAR = (66, 149, 255), (234, 241, 246), (219, 71, 23)


def maps(ref, pred):
    """Keep coverage failures distinct from signed residuals. Saturate only the display."""
    r, p = np.isfinite(ref), np.isfinite(pred)
    common = r & p
    mask = np.empty(r.shape+(3,), dtype="u1")
    mask[:] = BG
    mask[common] = SHARED
    mask[r & ~p] = MISSING
    mask[~r & p] = EXCESS
    depth = mask.copy()
    e = np.clip((pred[common]-ref[common]) * 100, -1., 1.)[:, None]
    color = np.where(e < 0, FAR, NEAR)
    depth[common] = np.rint(EVEN + (color-EVEN)*np.abs(e)).astype("u1")
    return mask, depth


def encode(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def publish(out, report, timing, pack):
    directory = out/"maps"
    directory.mkdir(exist_ok=True)
    images = []
    for row in report["views"]:
        name = row["id"]
        frame = {"reference": encode(pack/"rgb"/(name+".png"))}
        with np.load(out/(name+".npz"), allow_pickle=False) as raw:
            for method in report["mean_over_views"]:
                for mode, image in zip(("outline", "depth"), maps(raw["reference"], raw[method])):
                    path = directory/f"{name}.{method}.{mode}.png"
                    Image.fromarray(image).save(path)
                    frame[method+"_"+mode] = encode(path)
        images.append(frame)
    data = json.dumps(dict(scores=report, times=timing, images=images), allow_nan=False)
    template = Path(__file__).with_name("r2_report.html").read_text(encoding="utf-8")
    (out/"report.html").write_text(template.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8")
