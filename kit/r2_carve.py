"""Calibrated carving for Kai round 2: every view uses its own orthographic camera from cameras.json
(origin, right, down, toward_camera, centre_px, pixels_per_unit), so level, high, overhead and head close-up views
all fit one world: y up, one unit = Kai's height, origin on the floor between his feet.

  python3 r2_carve.py --carve 1-8,14-18 --colour 1-8 --depth 1:19,2:20,...  --vs 0.0025 --out body
Views that don't cover a voxel (out of frame) give no vote. A voxel is kept unless more than --miss views say it's
outside their (slightly widened) cut-out."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import argparse, json, math, time
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import measure
from pathlib import Path
import hashlib
from negative_space import POLICIES, legacy_cutout, cutout as cutout_proposal

ap = argparse.ArgumentParser()
ap.add_argument("--method", choices=("voxel", "signed"), default="voxel",
                help="Original binary votes or interpolated outline distances")
ap.add_argument("--cutout-policy", choices=POLICIES, default="legacy",
                help="legacy replay (default), controlled flat-render RGB hypothesis, or explicit-mask")
ap.add_argument("--cutout-mask-dir", help="independently justified R2-NN.mask.png files (explicit-mask only)")
ap.add_argument("--cutout-audit", action="store_true", help="save candidate masks, deltas and pixel evidence")
ap.add_argument("--imgs", default=f"{ROOT}/data/round2/images")
ap.add_argument("--cams", default=f"{ROOT}/data/round2/cameras.json")
ap.add_argument("--outdir", default=f"{ROOT}/out/round2")
ap.add_argument("--out", default="body")
ap.add_argument("--carve", default="1-8,14-18", help="views that carve")
ap.add_argument("--colour", default="1-8", help="views that paint the colours")
ap.add_argument("--cboost", default="", help="views whose colour counts extra, e.g. 9-13")
ap.add_argument("--depth", default="", help="depth step: view:image pairs, e.g. 1:19 = depth guessed from R2-19 for camera R2-01")
ap.add_argument("--box", default="-0.36,0.36,-0.01,1.01,-0.2,0.2", help="x0,x1,y0,y1,z0,z1 in world units")
ap.add_argument("--vs", type=float, default=1 / 400, help="voxel size (world units; Kai = 1)")
ap.add_argument("--tol", type=float, default=1.5, help="cut-out slack in pixels")
ap.add_argument("--miss", type=int, default=1)
ap.add_argument("--depth-support", choices=("paired", "legacy"), default="paired",
                help="keep outline support with front depth, or replay the Step 08G index rule")
ap.add_argument("--audit-support", action="store_true", help="compare both policies before each depth fit")
ap.add_argument("--votes", type=int, default=2)
ap.add_argument("--margin", type=float, default=1.5)
ap.add_argument("--cap", type=float, default=10)
ap.add_argument("--cpow", type=float, default=10)
ap.add_argument("--nsmooth", type=float, default=3.0)
ap.add_argument("--keep", default="largest", help="largest | all")
A = ap.parse_args()
if (A.cutout_policy == "explicit-mask") != bool(A.cutout_mask_dir):
    ap.error("--cutout-mask-dir is required with explicit-mask and not allowed otherwise")
import os; os.makedirs(A.outdir, exist_ok=True)
T0 = time.time()


def ids(spec):
    out = []
    for part in filter(None, spec.split(",")):
        a, _, b = part.partition("-"); out += list(range(int(a), int(b or a) + 1))
    return out


CAM = {int(v["id"][3:]): v for v in json.load(open(A.cams))["views"]}
BG = np.array(json.load(open(A.cams)).get("background_rgb", [230, 230, 230]))


def load(k):
    return np.asarray(Image.open(f"{A.imgs}/R2-{k:02d}.png").convert("RGB"))


CUTOUT_AUDIT = A.cutout_audit or A.cutout_policy != "legacy"
CUTOUT_DIR = Path(A.outdir) / f"{A.out}_cutout"
CUTOUT_RECORDS = {}
if CUTOUT_AUDIT:
    CUTOUT_DIR.mkdir(parents=True, exist_ok=True)
    if any(CUTOUT_DIR.iterdir()):
        raise ValueError(f"cutout audit directory is not empty: {CUTOUT_DIR}")


def cutout(k, rgb):
    """Use explicit policy; preserve the old default mask bytes."""
    if A.cutout_policy == "legacy" and not CUTOUT_AUDIT:
        return legacy_cutout(rgb, BG)
    trusted = None
    mask_hash = None
    if A.cutout_policy == "explicit-mask":
        path = Path(A.cutout_mask_dir) / f"R2-{k:02d}.mask.png"
        with Image.open(path) as im:
            if im.mode not in ("1", "L"):
                raise ValueError(f"{path}: expected monochrome binary mask")
            raw = np.asarray(im.convert("L"))
        if not np.isin(raw, (0, 255)).all():
            raise ValueError(f"{path}: expected only 0 and 255")
        trusted = raw == 255
        mask_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    proposal = cutout_proposal(rgb, BG, A.cutout_policy, trusted_mask=trusted)
    if CUTOUT_AUDIT:
        stem = f"R2-{k:02d}"
        np.savez_compressed(CUTOUT_DIR / f"{stem}.npz", candidate=proposal.candidate,
                            legacy=proposal.legacy, added=proposal.added,
                            removed=proposal.removed, enclosed=proposal.enclosed,
                            pixel_labels=proposal.labels)
        CUTOUT_RECORDS[stem] = dict(
            rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            explicit_mask_sha256=mask_hash, legacy_available=proposal.legacy_available, added=int(proposal.added.sum()),
            removed=int(proposal.removed.sum()),
            labeled_pixels=int(np.count_nonzero(proposal.labels)),
            regions=proposal.regions)
        (CUTOUT_DIR / "manifest.json").write_text(json.dumps(dict(
            policy=A.cutout_policy, background_rgb=BG.tolist(),
            label_names={"0": "unknown", "1": "explicit background", "2": "explicit foreground"},
            records=CUTOUT_RECORDS), sort_keys=True, indent=2) + "\n")
    return proposal.candidate


x0, x1, y0, y1, z0, z1 = map(float, A.box.split(","))
xs = np.arange(x0, x1, A.vs, dtype=np.float32); ys = np.arange(y0, y1, A.vs, dtype=np.float32); zs = np.arange(z0, z1, A.vs, dtype=np.float32)
shape = (len(xs), len(ys), len(zs)); print("grid", shape, f"{np.prod(shape)/1e6:.1f} M voxels")


def proj(k, pts=None, *, slab=slice(None)):
    """Pixel column, row and depth (bigger = nearer) of the grid (or of points Nx3) in camera k."""
    c = CAM[k]; o = np.array(c["origin"], np.float32); r, d, t = (np.array(c[n], np.float32) for n in ("right", "down", "toward_camera"))
    cx, cy = c["centre_px"]; s = c["pixels_per_unit"]
    if pts is None:
        X, Y, Z = (xs[slab] - o[0])[:, None, None], (ys - o[1])[None, :, None], (zs - o[2])[None, None, :]
        f = lambda v: X * v[0] + Y * v[1] + Z * v[2]
    else:
        f = lambda v: (pts - o) @ v
    return cx + s * f(r) - 0.5, cy + s * f(d) - 0.5, f(t)


MASK = {}; RGB = {}
for k in sorted(set(ids(A.carve) + ids(A.colour))):
    RGB[k] = load(k); MASK[k] = cutout(k, RGB[k])
t_cut = time.time() - T0

# ---- carve
field = None
if A.method == "signed":
    from r2_field import fuse, surface_volume
    views = [(k, MASK[k], CAM[k]["pixels_per_unit"]) for k in ids(A.carve)]
    field = fuse(shape, views, proj, A.vs, A.tol, A.miss)
    occ = field >= 0
    if not np.any(occ):
        raise ValueError("No occupied samples in the observed region")
else:
    miss = np.zeros(shape, np.int8); seen = np.zeros(shape, np.int8)
    for k in ids(A.carve):
        m = MASK[k]; mm = ndimage.distance_transform_edt(~m) <= A.tol
        u, v, _ = proj(k); u = np.round(u).astype(np.int32); v = np.round(v).astype(np.int32)
        inframe = (u >= 0) & (v >= 0) & (u < m.shape[1]) & (v < m.shape[0])
        inside = np.zeros(shape, bool); inside[inframe] = mm[v[inframe], u[inframe]]
        miss += inframe & ~inside; seen += inframe
    occ = miss <= A.miss
if A.keep == "largest":
    lab, n = ndimage.label(occ); occ = lab == 1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1))))
t_carve = time.time() - T0 - t_cut


def agreement(occ, views):
    res = {}
    P = np.argwhere(occ); P = np.stack([xs[P[:, 0]], ys[P[:, 1]], zs[P[:, 2]]], 1)
    for k in views:
        m = MASK[k]; u, v, _ = proj(k, P); u = np.round(u).astype(int); v = np.round(v).astype(int)
        ok = (u >= 0) & (v >= 0) & (u < m.shape[1]) & (v < m.shape[0])
        sil = np.zeros_like(m); sil[v[ok], u[ok]] = True
        r = max(1, int(math.ceil(A.vs * CAM[k]["pixels_per_unit"] / 2)))
        sil = ndimage.binary_closing(ndimage.binary_dilation(sil, iterations=r), iterations=2)
        res[k] = round(float((sil & m).sum() / max(1, (sil | m).sum())), 4)
    return res


ag = agreement(occ, ids(A.carve)); print("outline match after carving", ag, "mean", round(np.mean(list(ag.values())), 4))

# ---- optional depth step (Depth Anything, fitted per view to trusted hull points)
if A.depth:
    import onnxruntime as ort
    from r2_depth import fit_samples
    ort.disable_telemetry_events()
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    DA = ort.InferenceSession(f"{ROOT}/models/depth_anything_v2_small.onnx", so, providers=["CPUExecutionProvider"])
    MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def guess_depth(rgb, m):
        yy, xx = np.nonzero(m); cy, cx = (yy.min() + yy.max()) / 2, (xx.min() + xx.max()) / 2
        L = int(1.08 * max(np.ptp(yy), np.ptp(xx))) + 2; ox, oy = int(cx - L / 2), int(cy - L / 2)
        img = Image.fromarray(rgb); sq = Image.new("RGB", (L, L), tuple(int(b) for b in BG))
        sq.paste(img.crop((max(0, ox), max(0, oy), ox + L, oy + L)), (max(0, -ox), max(0, -oy)))
        x = (np.asarray(sq.resize((518, 518), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
        d = DA.run(None, {DA.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        d = np.asarray(Image.fromarray(d.astype(np.float32), mode="F").resize((L, L), Image.BILINEAR))
        full = np.zeros(m.shape, np.float32); ya, xa = max(0, oy), max(0, ox); yb, xb = min(m.shape[0], oy + L), min(m.shape[1], ox + L)
        full[ya:yb, xa:xb] = d[ya - oy:yb - oy, xa - ox:xb - ox]; return full

    pairs = [tuple(map(int, p.split(":"))) for p in A.depth.split(",")]
    S = np.argwhere(occ & ~ndimage.binary_erosion(occ)); P = np.stack([xs[S[:, 0]], ys[S[:, 1]], zs[S[:, 2]]], 1)
    rimviews = ids(A.carve); rim = np.zeros(len(P), np.int8); onrim = {}
    for k in rimviews:
        m = MASK[k]; u, v, _ = proj(k, P); u = np.clip(np.round(u).astype(int), 0, m.shape[1] - 1); v = np.clip(np.round(v).astype(int), 0, m.shape[0] - 1)
        ed = ndimage.distance_transform_edt(~(m & ~ndimage.binary_erosion(m)))
        onrim[k] = ed[v, u] <= max(1.5, A.vs * CAM[k]["pixels_per_unit"] * 0.6); rim += onrim[k]
    votes = np.zeros(shape, np.int8)
    for k, src in pairs:
        m = MASK[k]; H, W = m.shape
        src_rgb = load(src)
        dep = guess_depth(src_rgb, cutout(src, src_rgb))
        u, v, d = proj(k, P); u = np.round(u).astype(int); v = np.round(v).astype(int)
        r = max(1, int(round(A.vs * CAM[k]["pixels_per_unit"] / 2)))
        supported = rim > onrim[k] if k in onrim else rim > 0
        audit = {"camera": k} if A.audit_support else None
        zb, core, trusted = fit_samples(m, u, v, d, supported, r, A.depth_support, audit=audit)
        if audit is not None:
            print("support", json.dumps(audit))
        sig = 30 * max(1, r)
        w = trusted.astype(np.float32); zt = np.where(trusted, zb, 0).astype(np.float32); g = lambda a: ndimage.gaussian_filter(a, sig)
        Sw, Sx, Sy, Sxx, Sxy = g(w), g(w * dep), g(w * zt), g(w * dep * dep), g(w * dep * zt)
        a = np.clip((Sxy - Sx * Sy / (Sw + 1e-6)) / (Sxx - Sx * Sx / (Sw + 1e-6) + 1e-6), 0, None); b = (Sy - a * Sx) / (Sw + 1e-6)
        pred = a * dep + b; okfit = core & (Sw > 0.02)
        floor = np.where(okfit, np.maximum(pred, zb - A.cap * A.vs) + A.margin * A.vs, np.inf)
        gu, gv, gd = proj(k); gu = np.round(gu).astype(np.int32); gv = np.round(gv).astype(np.int32)
        okp = occ & (gu >= 0) & (gv >= 0) & (gu < W) & (gv < H)
        hit = np.zeros(shape, bool); hit[okp] = gd[okp] > floor[gv[okp], gu[okp]]; votes += hit
        print(f"  depth from R2-{src:02d} for camera R2-{k:02d}: trusted px {int(trusted.sum())}, carve votes {int(hit.sum())}")
    cut = occ & (votes >= A.votes); occ = occ & ~cut
    lab, n = ndimage.label(occ); occ = lab == 1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1))))
    print(f"depth step carved {int(cut.sum())} voxels")
    ag = agreement(occ, ids(A.carve)); print("outline match after depth step", ag, "mean", round(np.mean(list(ag.values())), 4))
t_depth = time.time() - T0 - t_cut - t_carve

# ---- mesh + colour
if field is None:
    vol = ndimage.gaussian_filter(np.pad(occ, 2).astype(np.float32), 0.9)
    Vt, F, Nrm, _ = measure.marching_cubes(vol, 0.5)
else:
    vol = ndimage.gaussian_filter(surface_volume(field, occ, A.vs), 0.9)
    Vt, F, Nrm, _ = measure.marching_cubes(vol, 0.)
    del field
del vol
sv = ndimage.gaussian_filter(np.pad(occ, 2).astype(np.float32), A.nsmooth)
G = np.stack([ndimage.map_coordinates(np.gradient(sv, axis=a), Vt.T, order=1) for a in range(3)], 1)
Ns = -G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
if (Ns * Nrm).sum(1).mean() < 0: Ns = -Ns
Vt = (Vt - 2) * A.vs; P = np.stack([Vt[:, 0] + x0, Vt[:, 1] + y0, Vt[:, 2] + z0], 1).astype(np.float32)
S = np.argwhere(occ & ~ndimage.binary_erosion(occ)); SP = np.stack([xs[S[:, 0]], ys[S[:, 1]], zs[S[:, 2]]], 1)
col = np.zeros((len(P), 3)); wsum = np.zeros(len(P)); boost = set(ids(A.cboost))
for k in ids(A.colour):
    m = MASK[k]; H, W = m.shape; rgb = RGB[k]; c = CAM[k]; t = np.array(c["toward_camera"], np.float32)
    su, sv_, sd = proj(k, SP); su = np.round(su).astype(int); sv_ = np.round(sv_).astype(int)
    ok = (su >= 0) & (sv_ >= 0) & (su < W) & (sv_ < H)
    zb = np.full((H, W), -np.inf, np.float32); np.maximum.at(zb, (sv_[ok], su[ok]), sd[ok])
    r = max(1, int(round(A.vs * c["pixels_per_unit"] / 2))); zb = ndimage.maximum_filter(zb, 2 * r + 1)
    pu, pv, pd = proj(k, P); pu = np.round(pu).astype(int); pv = np.round(pv).astype(int)
    okp = (pu >= 0) & (pv >= 0) & (pu < W) & (pv < H)
    vis = np.zeros(len(P), bool); vis[okp] = pd[okp] >= zb[pv[okp], pu[okp]] - 2.5 * A.vs
    face = Ns @ t; core = ndimage.binary_erosion(m, iterations=2)
    use = vis & (face > 0.15); use[use] = core[pv[use], pu[use]]
    w = np.where(use, face, 0) ** A.cpow * (8.0 if k in boost else 1.0)
    col[use] += w[use, None] * rgb[pv[use], pu[use]] / 255.0; wsum += w
col = np.where(wsum[:, None] > 0, col / np.maximum(wsum, 1e-12)[:, None], 0)
unc = col.sum(1) == 0
if unc.any() and (~unc).any():
    from scipy.spatial import cKDTree
    _, ix = cKDTree(P[~unc]).query(P[unc], k=6); col[unc] = col[~unc][ix].mean(1)
np.savez(f"{A.outdir}/{A.out}.npz", V=P, F=F.astype(np.int32), C=col.astype(np.float32))
np.save(f"{A.outdir}/{A.out}_occ.npy", np.packbits(occ)); json.dump({"box": A.box, "vs": A.vs, "shape": shape}, open(f"{A.outdir}/{A.out}_grid.json", "w"))
with open(f"{A.outdir}/{A.out}.obj", "w") as f:
    for v, c in zip(P, col): f.write("v %.5f %.5f %.5f %.4f %.4f %.4f\n" % (*v, *c))
    for t in F: f.write("f %d %d %d\n" % (t[0] + 1, t[2] + 1, t[1] + 1))
print(json.dumps({"out": A.out, "depth_support": A.depth_support if A.depth else None, "voxels": int(occ.sum()), "triangles": len(F), "uncoloured_filled": int(unc.sum()),
                  "outline_match": ag, "s_cutout": round(t_cut, 1), "s_carve": round(t_carve, 1), "s_depth": round(t_depth, 1),
                  "s_total": round(time.time() - T0, 1)}))
