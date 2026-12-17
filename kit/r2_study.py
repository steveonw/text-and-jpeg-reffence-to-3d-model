"""Bundle Step 08G measurements and render the same crops from each mesh."""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path


import numpy as np
from PIL import Image

from render import ROOT, engine_module
from r2_report import maps

CROPS = {
    "body": (1, (0,0,1280,1280)),
    "head": (9, (100,0,1180,1080)),
    "nose": (11, (560,340,1200,980)),
    "hand": (1, (222,502,488,768)),
    "collar": (9, (330,660,950,1280)),
    "pack": (5, (349,251,931,833)),
}
METHODS = ("voxel-slack","signed-slack","voxel-slack-bias","signed-slack-bias","voxel-zero","signed-zero")
EXTRA = ("sealed","compact")


def read(path):
    return json.loads(path.read_bytes())


def encode(image):
    stream = BytesIO()
    image.save(stream,format="WEBP",quality=92,method=3)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def crops(root,name):
    kit = engine_module()
    cameras = read(ROOT/"data/round2/cameras.json")["views"]
    with np.load(root/(name+".npz")) as d:
        v,f,c = d["V"],d["F"][:,[0,2,1]],d["C"]
    # Weighted colors may round one float32 step above white. Clip the preview only.
    records = kit.kai_scene(None, arrays=(v,f,np.clip(c,0,1)))
    view = kit.cpu3d.StaticView(records,1280,1280,unlit=True)
    images = {}
    for k in sorted(set(a for a,_ in CROPS.values())):
        camera = kit.cpu3d.calibrated_camera(cameras[k-1],1280,1280)
        images[k] = view.frame(camera)
    return {key:images[i].crop(rect) for key,(i,rect) in CROPS.items()}


def evidence(group, folder, target):
    build = read(folder/"build.json")
    assert group==build["group"]
    audit = read(folder/"audit.json")
    if group=="paired":
        other = read(folder/"export-audit.json")
        assert other["depth_sha256"] == audit["depth_sha256"]
        audit["models"].update(other["models"])
        audit["surface_deltas"].update(other["surface_deltas"])
        audit["exports"] = read(folder/"exports.json")
    write = lambda key,d: (target/(group+"-"+key+".json")).write_text(
        json.dumps(d,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    write("build",build)
    write("surfaces",audit)
    scores = {}
    panels = {}
    for name in METHODS + (EXTRA if group=="paired" else ()):
        scored = folder/("score-"+name)
        score = read(scored/"scores.json")
        assert score["sha256"] == audit["models"][name]["sha256"] == sha256((folder/(name+".npz")).read_bytes()).hexdigest()
        assert score["inputs"] == ("paired-clay" if group=="paired" else "color-only")
        assert [v["azimuth_deg"] for v in score["views"]]==[22.5+i*45 for i in range(8)]
        scores[name] = score
        print(group, name, flush=True)
        rendered = crops(folder,name)
        panel = {k:encode(im.resize((560,560),Image.Resampling.LANCZOS)) for k,im in rendered.items()}
        for key,im in rendered.items():
            im.save(target/"crops"/f"{group}-{name}-{key}.png")
        # Keep uncompressed pixel labels in the full-resolution maps. Report
        # thumbnails are for visual inspection only.
        panel["depth"],panel["outline"] = [],[]
        for row in score["views"]:
            n = row["id"]
            with np.load(scored/(n+".npz")) as d:
                images = maps(d["reference"],d["triangles"])
            for mode,image in zip(("outline","depth"),images):
                src = scored/"maps"/f"{n}.triangles.{mode}.png"
                with Image.open(src) as im:
                    np.testing.assert_array_equal(im,image)
                    panel[mode].append(encode(im.resize((600,600),Image.Resampling.LANCZOS)))
        panel["stats"] = {**score["mean_over_views"]["triangles"], **audit["models"][name]["topology"]}
        panels[name]=panel
    write("scores",scores)
    return panels


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eight",type=Path)
    parser.add_argument("paired",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"crops").mkdir()
    data = {k:evidence(k,getattr(a,k),a.out) for k in ("paired","eight")}
    refs = ROOT/"data/round2/images"
    data["ref"]={k:encode(Image.open(refs/f"R2-{i:02d}.png").crop(rect).resize((560,560),Image.Resampling.LANCZOS))
                 for k,(i,rect) in CROPS.items()}
    data["ref"]["angles"]=[encode(Image.open(ROOT/f"data/round2/holdout/rgb/holdout-{i}.png").resize((600,600)))
                           for i in range(1,9)]
    template=Path(__file__).with_name("r2_study.html").read_text(encoding="utf-8")
    (a.out/"study.html").write_text(template.replace("__STUDY__", json.dumps(data,allow_nan=False)),encoding="utf-8")


if __name__ == "__main__":
    main()
