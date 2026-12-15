#!/usr/bin/env python3
"""Step 2 of the kit: carve, refine with depth, mesh, colour, score.

  silhouettes -> visual hull (coarse grid to find the object, then a fine grid near it)
  depth guesses -> each picture's relative depth is fitted to the hull (robust fit: most of the outside is right),
                   then voxels clearly in front of where a picture sees the surface are free space;
                   a voxel goes only when at least --votes pictures agree (guessed depth is not a measurement)
  marching cubes -> mesh; each vertex takes its colour from the picture that sees it most head-on
Scored against the known mug: volume IoU, surface distance, and whether the hollow inside is empty.

  python3 carve.py [--depth] [--votes 2] [--jitter DEG] [--res 128] [--out NAME]
"""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import argparse, json, math, time
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import measure

ap = argparse.ArgumentParser()
ap.add_argument("--depth", action="store_true", help="use the depth guesses to carve hollows")
ap.add_argument("--votes", type=int, default=2)
ap.add_argument("--iters", type=int, default=8, help="carve-and-refit rounds")
ap.add_argument("--surface", type=float, default=0.03, help="within this of a picture's seen surface counts as surface")
ap.add_argument("--veto", type=float, default=2.0, help="remove only if free votes > veto x surface votes (0: no veto)")
ap.add_argument("--margin", type=float, default=0.025, help="carve only voxels at least this far in front of the seen surface")
ap.add_argument("--jitter", type=float, default=0, help="add random camera-angle error (degrees), like AI pictures")
ap.add_argument("--tol", type=int, default=2, help="silhouette slack in pixels")
ap.add_argument("--res", type=int, default=128)
ap.add_argument("--fit", choices=["trim", "anchors"], default="anchors", help="which pixels fit each picture's depth")
ap.add_argument("--graze", type=float, default=0.35, help="anchor: |normal . view| below this (facing sideways)")
ap.add_argument("--flat-base", dest="flat_base", action="store_true", help="the object rests on something: cut below its lowest contour")
ap.add_argument("--oracle", action="store_true", help="carve with the true depth (to test the method, not the guesses)")
ap.add_argument("--out", default="recon")
A = ap.parse_args()
GT, PREP, OUT = f"{ROOT}/out/mug/gt", f"{ROOT}/out/mug/prep", f"{ROOT}/out/mug/out"
import os; os.makedirs(OUT, exist_ok=True)
cams = json.load(open(f"{GT}/cameras.json")); rng = np.random.default_rng(7)
T0 = time.time()


# ---------------------------------------------------------------- cameras (cpu3d conventions: lookAt, y up, 1/w depth)
def camera(c, jitter=0.0):
    az, el = math.radians(c["az"] + rng.normal(0, jitter)), math.radians(c["el"] + rng.normal(0, jitter))
    t = np.array(c["target"], float); d = np.linalg.norm(np.array(c["position"]) - t)
    eye = t + d * np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    f = t - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    foc = c["H"] / 2 / math.tan(math.radians(c["fov"]) / 2)
    return dict(eye=eye, f=f, r=r, u=u, foc=foc, W=c["W"], H=c["H"])


def project(C, P):
    d = P - C["eye"]; z = d @ C["f"]
    x = C["W"] / 2 + C["foc"] * (d @ C["r"]) / z; y = C["H"] / 2 - C["foc"] * (d @ C["u"]) / z
    return x, y, z


views = []
for i, c in enumerate(cams):
    m = np.load(f"{PREP}/{i:02d}_mask.npy") > 127
    m = ndimage.binary_dilation(m, iterations=A.tol) if A.tol else m
    views.append(dict(C=camera(c, A.jitter), mask=m, inv=np.load(f"{PREP}/{i:02d}_invdepth.npy"),
                      img=np.asarray(Image.open(f"{GT}/{c['file']}").convert("RGB"))))


def hull(lo, hi, n):
    """Voxel centres in a box that fall inside every silhouette."""
    ax = [np.linspace(lo[k], hi[k], n) for k in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij"); P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    keep = np.ones(len(P), bool)
    for v in views:
        x, y, z = project(v["C"], P); xi, yi = np.round(x).astype(int), np.round(y).astype(int)
        ok = (z > 0) & (xi >= 0) & (yi >= 0) & (xi < v["C"]["W"]) & (yi < v["C"]["H"])
        inside = np.zeros(len(P), bool); inside[ok] = v["mask"][yi[ok], xi[ok]]
        keep &= inside
    return keep.reshape(n, n, n), ax


# coarse pass in a generous box finds the object, the fine pass carves near it (scout, then fill)
tgt = np.array(cams[0]["target"]); occ, ax = hull(tgt - 1.5, tgt + 1.5, 48)
idx = np.argwhere(occ); step = 3.0 / 47
lo = np.array([ax[k][idx[:, k].min()] for k in range(3)]) - 2 * step
hi = np.array([ax[k][idx[:, k].max()] for k in range(3)]) + 2 * step
side = (hi - lo).max(); N = A.res
lo = (lo + hi) / 2 - side / 2; hi = lo + side
occ, ax = hull(lo, hi, N); vs = side / (N - 1)
t_hull = time.time() - T0


def zbuffer(occ, C):
    """Per pixel, the nearest occupied voxel's view depth (voxels splatted 2x2)."""
    surf = occ & ~ndimage.binary_erosion(occ)
    P = np.argwhere(surf) * vs + lo
    x, y, z = project(C, P)
    zb = np.full((C["H"], C["W"]), np.inf)
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = np.floor(x).astype(int) + dx, np.floor(y).astype(int) + dy
            ok = (xi >= 0) & (yi >= 0) & (xi < C["W"]) & (yi < C["H"])
            np.minimum.at(zb, (yi[ok], xi[ok]), z[ok])
    return zb


def anchors_of(occ):
    """Surface voxels where the hull really touches the object: on some view's outline edge, facing sideways to it."""
    sm = ndimage.gaussian_filter(occ.astype(np.float32), 1.0)
    surf = occ & ~ndimage.binary_erosion(occ); S = np.argwhere(surf)
    g = np.stack(np.gradient(sm), -1)[surf]; n = -g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)   # outward
    Pw = S * vs + lo; anc = np.zeros(len(S), bool)
    for v in views:
        C = v["C"]; edge = v["mask"] ^ ndimage.binary_erosion(v["mask"], iterations=2)
        x, y, z = project(C, Pw); xi, yi = np.round(x).astype(int), np.round(y).astype(int)
        ok = (xi >= 0) & (yi >= 0) & (xi < C["W"]) & (yi < C["H"])
        e = np.zeros(len(S), bool); e[ok] = edge[yi[ok], xi[ok]]
        d = (Pw - C["eye"]); d /= np.linalg.norm(d, axis=1, keepdims=True)
        anc |= e & (np.abs(np.einsum("ij,ij->i", n, d)) < A.graze)
    A_ = np.zeros(occ.shape, bool); A_[tuple(S[anc].T)] = True
    return A_


def zbuffer_flag(occ, C, flag):
    """Like zbuffer, plus: is the nearest voxel at each pixel flagged."""
    surf = occ & ~ndimage.binary_erosion(occ); S = np.argwhere(surf)
    x, y, z = project(C, S * vs + lo); f = flag[tuple(S.T)]
    zb = np.full((C["H"], C["W"]), np.inf); fb = np.zeros((C["H"], C["W"]), bool)
    o = np.argsort(-z)                                    # far to near: the nearest write wins
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = np.floor(x[o]).astype(int) + dx, np.floor(y[o]).astype(int) + dy
            ok = (xi >= 0) & (yi >= 0) & (xi < C["W"]) & (yi < C["H"])
            zb[yi[ok], xi[ok]] = z[o][ok]; fb[yi[ok], xi[ok]] = f[o][ok]
    return zb, fb


# flat base: objects rest on something, and no picture sees under them; cut below the lowest true contour point
if A.flat_base:
    anc0 = anchors_of(occ); ys = np.argwhere(anc0)[:, 1]
    if len(ys):
        ybase = np.quantile(ys, 0.002); occ[:, :int(np.floor(ybase)), :] = False

carved_by_depth = 0; history = []
for it in range(A.iters if A.depth else 0):
    # each round: refit every picture's depth to the current shape, carve where >= votes pictures agree;
    # as the hollow opens, the fit is dragged less by it, so the next round sees deeper
    X, Y, Z = np.meshgrid(*ax, indexing="ij"); P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    votes = np.zeros(len(P), np.int16); svotes = np.zeros(len(P), np.int16); flat = occ.ravel()
    anc = anchors_of(occ) if A.fit == "anchors" else None
    for vk, v in enumerate(views):
        C = v["C"]
        if A.fit == "anchors":
            zb, fb = zbuffer_flag(occ, C, anc)
            sel = v["mask"] & np.isfinite(zb) & fb
            if sel.sum() < 300: sel = v["mask"] & np.isfinite(zb)          # too few: fall back to all pixels
        else:
            zb = zbuffer(occ, C); sel = v["mask"] & np.isfinite(zb)
        # fit the picture's relative inverse depth to the hull's inverse depth; trimmed least squares, so the
        # hollow (where the hull is wrong) does not drag the fit
        a, b = v["inv"][sel], 1 / zb[sel]
        keepi = np.ones(len(a), bool)
        for _ in range(4):
            s, t = np.polyfit(a[keepi], b[keepi], 1); res = np.abs(s * a + t - b)
            keepi = res <= np.quantile(res, 0.7)
        zp = 1 / np.maximum(s * v["inv"] + t, 1e-6)                       # predicted view depth per pixel
        if A.oracle:                                                      # calibration: the true depth instead
            g = np.fromfile(f"{GT}/views/{vk:02d}.depth", np.float32).reshape(C["H"], C["W"])
            zp = np.where(g > 0, 1 / np.maximum(g, 1e-9), np.inf)
        # how far this picture's fitted depth strays from the shape where they agree: its own noise level
        margin = A.margin
        x, y, z = project(C, P); xi, yi = np.round(x).astype(int), np.round(y).astype(int)
        ok = flat & (z > 0) & (xi >= 0) & (yi >= 0) & (xi < C["W"]) & (yi < C["H"])
        okm = ok.copy(); okm[ok] = v["mask"][yi[ok], xi[ok]]
        free = np.zeros(len(P), bool)
        dz = z[okm] - zp[yi[okm], xi[okm]]
        free[okm] = dz < -margin                                           # clearly in front of the seen surface
        seen = np.zeros(len(P), bool); seen[okm] = np.abs(dz) < A.surface   # this picture sees it as surface
        votes += free; svotes += seen
    remove = flat & (votes >= A.votes) & (votes > A.veto * svotes)       # a picture that sees surface there can veto
    carved_by_depth += int(remove.sum()); history.append(int(remove.sum()))
    occ = (flat & ~remove).reshape(N, N, N)
    if remove.sum() < 0.002 * flat.sum(): break                           # converged
occ = ndimage.binary_opening(occ, iterations=1) if A.depth else occ        # drop specks
t_depth = time.time() - T0 - t_hull

# ---------------------------------------------------------------- mesh and colour
vol = ndimage.gaussian_filter(np.pad(occ, 2).astype(np.float32), 0.8)
V, F, Nrm, _ = measure.marching_cubes(vol, 0.5)
V = (V - 2) * vs + lo
zbs = [zbuffer(occ, v["C"]) for v in views]
best = np.full(len(V), -1.0); col = np.zeros((len(V), 3))
for v, zb in zip(views, zbs):
    C = v["C"]; x, y, z = project(C, V); xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    ok = (xi >= 0) & (yi >= 0) & (xi < C["W"]) & (yi < C["H"])
    vis = np.zeros(len(V), bool); vis[ok] = z[ok] <= zb[yi[ok], xi[ok]] + 2.5 * vs   # not hidden behind something
    face = -(Nrm @ C["f"]) * 0 + np.einsum("ij,ij->i", Nrm, (C["eye"] - V) / np.linalg.norm(C["eye"] - V, axis=1)[:, None])
    # marching cubes normals point toward lower values (outside) after the flip below
    better = vis & (face > best)
    col[better] = v["img"][yi[better], xi[better]] / 255.0; best[better] = face[better]
t_mesh = time.time() - T0 - t_hull - t_depth

# ---------------------------------------------------------------- score against the known mug
X, Y, Z = np.meshgrid(*ax, indexing="ij"); r = np.hypot(X, Z)
body = (r <= 0.42) & (Y >= 0) & (Y <= 1.0) & ~((r < 0.38) & (Y > 0.10))
a = np.arctan2(Y - 0.52, X - 0.40); a = np.clip(a, -np.pi / 2, np.pi / 2)
hx, hy = 0.40 + 0.24 * np.cos(a), 0.52 + 0.27 * np.sin(a)          # nearest point on the handle path (approx.)
handle = (np.hypot(np.hypot(X - hx, Y - hy), Z) <= 0.045) & (X > 0.40)
truth = body | handle
iou = (truth & occ).sum() / (truth | occ).sum()
inside = (r < 0.36) & (Y > 0.14) & (Y < 0.98)                       # the hollow: should be empty
hollow_empty = 1 - (occ & inside).sum() / inside.sum()
# surface distance: reconstructed vertices to the true surface (distance transform of the true shape's shell)
shell = truth & ~ndimage.binary_erosion(truth)
dist = ndimage.distance_transform_edt(~shell) * vs
vi = np.clip(np.round((V - lo) / vs).astype(int), 0, N - 1)
d = dist[vi[:, 0], vi[:, 1], vi[:, 2]]
np.savez(f"{OUT}/{A.out}.npz", V=V.astype(np.float32), F=F.astype(np.int32), C=col.astype(np.float32), occ=occ, truth=truth, lo=lo, vs=vs)
print(json.dumps({"name": A.out, "depth": A.depth, "votes": A.votes, "margin": A.margin, "fit": A.fit, "flat_base": A.flat_base, "jitter_deg": A.jitter, "grid": N,
                  "iou": round(float(iou), 3), "hollow_empty": round(float(hollow_empty), 3),
                  "surface_err_mean_pct": round(float(d.mean()) * 100, 2), "surface_err_p90_pct": round(float(np.quantile(d, .9)) * 100, 2),
                  "voxels_carved_by_depth": carved_by_depth, "carved_per_round": history, "triangles": len(F),
                  "s_hull": round(t_hull, 1), "s_depth": round(t_depth, 1), "s_mesh_colour": round(t_mesh, 1)}))
