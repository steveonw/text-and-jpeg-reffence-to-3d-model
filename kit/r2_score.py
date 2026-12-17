"""Compare fixed Kai holdout views. Never fit a camera or modify a reconstruction."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from PIL import Image

from render import ROOT, engine_module, read_archive

ROUND = ROOT / "results/round2"
PACK = ROOT / "data/round2/holdout"
JUDGE = ROUND / "scores/holdout_same_18_pictures.json"
DEFAULT = ROUND / "kai_r2_final.obj.gz"
FINAL_HASH = "7b8f4d4a338fa5243b42a83cd93a63eef62310b8ef5f791d4bc060da3532498a"
SHAPE = (1280, 1280)
METRICS = ("iou", "mae_pct", "median_abs_pct", "p90_abs_pct", "mean_bias_pct", "median_bias_pct")
COUNTS = ("reference", "predicted", "shared", "missing", "excess")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cameras():
    # The short manifest omits orientation and principal point. Only read the
    # calibration section of the historical judge, never its predictions.
    short = json.loads((PACK / "cameras.json").read_bytes())
    full = json.loads(JUDGE.read_bytes())["cameras"]
    if short["projection"] != "orthographic" or len(full) != 8 or len(short["views"]) != 8:
        raise ValueError("Expected eight orthographic holdouts")
    for i, (brief, c) in enumerate(zip(short["views"], full)):
        a = 22.5 + i * 45
        if (brief["id"] != f"holdout-{i+1}" or brief["azimuth_deg"] != a
                or brief["pixels_per_unit"] != 1090 or any(c[k] != v for k, v in brief.items())
                or c["elevation_deg"] != 0 or c["cropped"]):
            raise ValueError("Unexpected held-out camera or order")
        co, si = math.cos(math.radians(a)), math.sin(math.radians(a))
        expected = [[0, .5, 0], [co, 0, si], [0, -1, 0], [-si, 0, co]]
        if c["centre_px"] != [640, 640] or not np.allclose(
                [c[k] for k in ("origin", "right", "down", "toward_camera")], expected, rtol=0, atol=1e-6):
            raise ValueError("Unexpected holdout calibration")
    return full


def truth(path, record):
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode not in ("I;16", "I;16B", "I") or im.size != SHAPE[::-1]:
            raise ValueError("Expected a 1280 square 16-bit reference depth PNG")
        q = np.asarray(im)
    y, x = np.nonzero(q)
    if not len(x) or [x.min(), y.min(), x.max(), y.max()] != record["bounds_xyxy"]:
        raise ValueError(f"Reference bounds differ for {record['id']}")
    # Independent of the engine's encoder. Positive is toward the eye.
    return np.where(q > 0, (q.astype(float) - 32768) / 54500, np.nan)


def load_geometry(path):
    if path.name.endswith(".obj.gz"):
        v, f, c = read_archive(path)  # already in render order
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as model:
            v, f = model["V"], model["F"]
            if f.ndim != 2 or f.shape[1] != 3:
                raise ValueError("Expected triangles")
            f = f[:, [0, 2, 1]]  # kit carving order
            c = np.zeros_like(v)  # no material or texture evaluation
    else:
        raise ValueError("Use a colored kit .obj.gz or kit .npz in Kai coordinates")
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or not len(f) or v.dtype.kind not in "iuf"
            or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v)
            or not np.isfinite(v).all() or np.abs(v).max() > np.finfo("f4").max):
        raise ValueError("Invalid geometry")
    # Both paths see the same float32 coordinates, promoted for arithmetic.
    return v.astype("f4").astype(float), np.ascontiguousarray(f, dtype="i8"), c


def points(arrays):
    from r2_zbuf import mesh_points, zbuffer
    v, faces, _ = arrays
    f = faces[:, [0, 2, 1]]  # use the original NPZ order for r2_eval's first-edge rule
    edge = np.median(np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=1)) * 1090
    n = max(3, int(np.ceil(edge / .6)))
    samples = mesh_points(v, f, n=n)

    def draw(record):
        z = zbuffer(samples, record, SHAPE)
        z[~np.isfinite(z)] = np.nan
        return z

    return draw, dict(steps=n, samples=len(samples))


def triangles(arrays, backend):
    kit = engine_module()
    cpu = kit.cpu3d
    mesh = cpu.build(kit.kai_scene(None, arrays=arrays))
    if any(not np.array_equal(mesh[i], arrays[i]) for i in (0, 1)):
        raise ValueError("Geometry changed in scene preparation")

    def draw(record):
        cam = cpu.calibrated_camera(record, *SHAPE[::-1])
        _, _, _, inverse, faces = cpu.camera_pass(mesh, cam, *SHAPE[::-1], backend=backend)
        inverse, faces = inverse.reshape(SHAPE), faces.reshape(SHAPE)
        hit = inverse > 0
        if not np.array_equal(hit, faces >= 0):
            raise ValueError("Inconsistent coverage")
        z = np.full(SHAPE, np.nan)
        z[hit] = math.dist(cam["position"], cam["target"]) - 1. / inverse[hit].astype(float)
        return z

    resolved = cpu.native.resolve(backend)
    return draw, dict(backend=resolved, workers=cpu.native.threads() if resolved == "native" else 1)


def errors(delta):
    if not delta.size:
        return {k: None for k in METRICS[1:]}
    e = 100 * delta.astype(float)
    a = np.abs(e)
    return dict(mae_pct=float(a.mean()), median_abs_pct=float(np.median(a)),
                p90_abs_pct=float(np.percentile(a, 90)), mean_bias_pct=float(e.mean()),
                median_bias_pct=float(np.median(e)))


def measure(ref, est):
    if ref.ndim != 2 or ref.shape != est.shape or np.isinf(ref).any() or np.isinf(est).any():
        raise ValueError("Use matched 2D signed depths with NaN for background")
    rm, em = np.isfinite(ref), np.isfinite(est)
    common = rm & em
    r, p, n = map(int, (rm.sum(), em.sum(), common.sum()))
    union = r + p - n
    status = ("both_empty" if not union else "empty_reference" if not r else "empty_prediction"
              if not p else "disjoint" if not n else "ok")
    return dict(status=status, reference=r, predicted=p, shared=n, missing=r-n, excess=p-n,
                iou=n/union if union else None, **errors(est[common]-ref[common]))


def summarize(rows):
    # Equal view weighting. A missing depth score must never count as zero error.
    summary = {k: sum(row[k] for row in rows) for k in COUNTS}
    for key in METRICS:
        valid = [r[key] for r in rows if r[key] is not None]
        summary[key] = sum(valid) / len(valid) if valid else None
    return dict(views=len(rows), iou_views=sum(r["iou"] is not None for r in rows),
                depth_views=sum(r["shared"] > 0 for r in rows), **summary)


def compare(ref, pts, tri):
    # Separate the change of pixel population from depth changes on the same rays.
    same = np.isfinite(ref) & np.isfinite(pts) & np.isfinite(tri)
    return dict(common_pixels=int(same.sum()), points=errors(pts[same]-ref[same]),
                triangles=errors(tri[same]-ref[same]), triangles_vs_points=measure(pts, tri))


def paired_summary(views):
    paired = [r["paired"] for r in views]
    valid = [r for r in paired if r["common_pixels"]]
    out = dict(views=len(valid), common_pixels=sum(r["common_pixels"] for r in paired))
    for method in ("points", "triangles"):
        out[method] = {k: sum(r[method][k] for r in valid)/len(valid) if valid else None
                       for k in METRICS[1:]}
    out["triangles_vs_points"] = summarize([r["triangles_vs_points"] for r in paired])
    return out


def elapsed(start):
    return (perf_counter()-start)*1000


def score(args):
    start = perf_counter()
    records = cameras()
    inputs = {p.name: digest(p) for p in (PACK/"cameras.json", JUDGE)}
    fingerprint = digest(args.model)
    source = args.inputs
    if fingerprint == FINAL_HASH:
        if source and source != "paired-clay":
            raise ValueError("The published final model used paired clay views")
        source = "paired-clay"
    elif not source:
        raise ValueError("Label custom reconstruction inputs with --inputs")
    if args.repeat < 1:
        raise ValueError("Use at least one timed pass")
    arrays = load_geometry(args.model)
    timing = dict(load_ms=elapsed(start), python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(), cpu_count=os.cpu_count(), repeats=args.repeat,
                  env={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OMP_WAIT_POLICY")})
    chosen = ("points", "triangles") if args.method == "both" else (args.method,)
    methods, draws = {}, {}
    for key in chosen:
        t = perf_counter()
        draws[key], params = points(arrays) if key == "points" else triangles(arrays, args.backend)
        timing[key] = dict(prepare_ms=elapsed(t), samples_ms={})
        if key == "points":
            import scipy
            timing["scipy"] = scipy.__version__
            timing[key].update(params)
        else:
            timing[key].update(params)
        methods[key] = []
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"cameras.json", dict(projection="orthographic", image_size_px=list(SHAPE[::-1]), views=records))
    for draw in draws.values():
        draw(records[0])
    views = []
    for i, record in enumerate(records):
        name = record["id"]
        path = PACK/"depth"/(name+".png")
        ref = truth(path, record)
        inputs["depth/"+path.name] = digest(path)
        inputs["rgb/"+path.name] = digest(PACK/"rgb"/path.name)
        for key in chosen:
            timing[key]["samples_ms"][name] = []
        predictions = {}
        for j in range(args.repeat):
            for key in (chosen if (i+j)%2 == 0 else chosen[::-1]):
                t = perf_counter()
                pred = draws[key](record)
                ms = elapsed(t)
                timing[key]["samples_ms"][name].append(ms)
                if j and not np.array_equal(pred, predictions[key], equal_nan=True):
                    raise ValueError(f"Unstable predictions at {key} {name}")
                predictions[key] = pred
        row = dict(id=name, azimuth_deg=record["azimuth_deg"])
        for key in chosen:
            row[key] = measure(ref, predictions[key])
            methods[key].append(row[key])
        if len(chosen) == 2:
            row["paired"] = compare(ref, predictions["points"], predictions["triangles"])
        views.append(row)
        np.savez_compressed(out/(name+".npz"), reference=ref, **{k: predictions[k] for k in chosen})
        print(name, {k: row[k]["iou"] for k in chosen}, flush=True)
    for key in chosen:
        samples = list(timing[key]["samples_ms"].values())
        timing[key]["median_ms"] = float(np.median(samples))
        timing[key]["p95_ms"] = float(np.percentile(samples, 95))
    report = dict(format="kai-holdout-v1", model=args.model.name, sha256=fingerprint, inputs=source,
                  vertices=len(arrays[0]), triangles=len(arrays[1]), input_sha256=inputs,
                  units="IoU fraction, depth % height, bias prediction minus reference toward eye",
                  mean_over_views={k: summarize(rows) for k, rows in methods.items()}, views=views)
    if len(chosen) == 2:
        report["paired_mean"] = paired_summary(views)
    write_json(out/"scores.json", report)
    timing["total_before_report_ms"] = elapsed(start)
    write_json(out/"timings.json", timing)
    from r2_report import publish
    publish(out, report, timing, PACK)
    print(json.dumps(report["mean_over_views"], indent=2))
    print(out/"report.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="A new output folder")
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--method", choices=("both", "points", "triangles"), default="both")
    parser.add_argument("--inputs", choices=("color-only", "paired-clay", "true-depth"))
    parser.add_argument("--repeat", type=int, default=1, help="Measured passes per camera after warm-up")
    parser.add_argument("--backend", choices=("auto", "native", "numpy"), default="auto")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output folder")
    try:
        score(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
