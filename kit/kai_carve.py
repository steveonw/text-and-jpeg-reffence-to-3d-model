#!/usr/bin/env python3
"""Carve a 3D figure from AI-drawn turnaround views (no camera data).

Views are treated as orthographic (the prompts asked for a long lens) around a vertical axis, at 45-degree steps.
Each view: cut out (rembg), scaled so the figure is the same height, feet on one line, turning axis = centre of the
legs. Carving keeps a voxel unless more than --miss views say it is outside (AI views drift), with --tol px of slack.
Then marching cubes, and each vertex takes its colour from the view that faces it most directly.
"""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import argparse, json, math, time
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import measure
from rembg import new_session, remove

ap = argparse.ArgumentParser()
ap.add_argument("--views", default="P1-01,P1-02,P1-03,P1-04,P1-05,P1-06,P1-07,P1-08")
ap.add_argument("--step", type=float, default=45.0)
ap.add_argument("--sign", type=float, default=0, help="+1 or -1 turning direction; 0 = try both, keep the better")
ap.add_argument("--tol", type=int, default=3)
ap.add_argument("--miss", type=int, default=1, help="a voxel survives if at most this many views say outside")
ap.add_argument("--res", type=int, default=220, help="voxels from feet to head")
ap.add_argument("--out", default="kai")
ap.add_argument("--indir", default=f"{ROOT}/data/round1")
ap.add_argument("--outdir", default=f"{ROOT}/out/round1")
ap.add_argument("--depth", type=int, default=0, help="1 = depth step: carve dents the outlines can't see, using Depth Anything")
ap.add_argument("--votes", type=int, default=2, help="depth step: views that must agree before a voxel is carved")
ap.add_argument("--margin", type=float, default=1.5, help="depth step: keep this many voxels in front of the predicted surface")
ap.add_argument("--cap", type=float, default=8, help="depth step: carve at most this many voxels below the outline hull")
ap.add_argument("--nsmooth", type=float, default=3.0, help="colour: normal smoothing in voxels")
ap.add_argument("--cpow", type=float, default=10, help="colour: how strongly the most head-on view wins (higher = less blending)")
A = ap.parse_args()
IN, OUT = A.indir, A.outdir
import os; os.makedirs(OUT, exist_ok=True)
T0 = time.time()
seg = new_session("u2netp")
if A.depth:
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    DA = ort.InferenceSession(f"{ROOT}/models/depth_anything_v2_small.onnx", so, providers=["CPUExecutionProvider"])
    MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def depth_anything(img, m):
    """Relative nearness (bigger = nearer) for a square crop around the figure, back in full-image pixels."""
    ys, xs = np.nonzero(m); cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    L = int(1.08 * max(ys.max() - ys.min(), xs.max() - xs.min())); x0, y0 = int(cx - L / 2), int(cy - L / 2)
    sq = Image.new("RGB", (L, L), (230, 230, 230)); sq.paste(img.crop((max(0, x0), max(0, y0), x0 + L, y0 + L)), (max(0, -x0), max(0, -y0)))
    x = (np.asarray(sq.resize((518, 518), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
    d = DA.run(None, {DA.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    d = np.asarray(Image.fromarray(d.astype(np.float32), mode="F").resize((L, L), Image.BILINEAR))
    full = np.zeros(m.shape, np.float32)
    ya, xa = max(0, y0), max(0, x0); yb, xb = min(m.shape[0], y0 + L), min(m.shape[1], x0 + L)
    full[ya:yb, xa:xb] = d[ya - y0:yb - y0, xa - x0:xb - x0]
    return full
HN = 600                                                       # figure height in normalised pixels


def normalise(name):
    img = Image.open(f"{IN}/{name}.png").convert("RGB")
    m = np.asarray(remove(img, session=seg, only_mask=True)) > 127
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=1))   # tidy specks, fill closed holes
    lab, n = ndimage.label(m); sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))                                  # the figure: the biggest blob
    ys, xs = np.nonzero(m); y0, y1 = ys.min(), ys.max()
    s = HN / (y1 - y0 + 1)
    legs = m[int(y0 + 0.62 * (y1 - y0)):int(y0 + 0.97 * (y1 - y0))]       # turning axis: centre of the legs
    lx = np.nonzero(legs)[1].mean()
    W = 2 * HN; H = HN + 40
    canvas = np.zeros((H, W), bool); rgb = np.full((H, W, 3), 230, np.uint8)
    sm = np.asarray(Image.fromarray(m).resize((round(m.shape[1] * s), round(m.shape[0] * s)), Image.NEAREST))
    si = np.asarray(img.resize((round(m.shape[1] * s), round(m.shape[0] * s)), Image.LANCZOS))
    ox, oy = int(round(W / 2 - lx * s)), int(round(20 - y0 * s))
    ya, xa = max(0, oy), max(0, ox); yb, xb = min(H, oy + sm.shape[0]), min(W, ox + sm.shape[1])
    canvas[ya:yb, xa:xb] = sm[ya - oy:yb - oy, xa - ox:xb - ox]; rgb[ya:yb, xa:xb] = si[ya - oy:yb - oy, xa - ox:xb - ox]
    dep = np.zeros((H, W), np.float32)
    if A.depth:
        sd = np.asarray(Image.fromarray(depth_anything(img, m), mode="F").resize((sm.shape[1], sm.shape[0]), Image.BILINEAR))
        dep[ya:yb, xa:xb] = sd[ya - oy:yb - oy, xa - ox:xb - ox]
    DEP.append(dep)
    return canvas, rgb


names = A.views.split(",")
DEP = []
V = [normalise(n) for n in names]
t_cut = time.time() - T0
Hc, Wc = V[0][0].shape
# voxel grid in normalised units: y up from the feet (0..1 = figure height), x and z across
N = A.res; vs = 1.0 / N; half = 0.42
xs = np.arange(-half, half, vs); ys = np.arange(0, 1.0 + vs, vs)
X, Y, Z = np.meshgrid(xs, ys, xs, indexing="ij")


def project(theta, sign):
    """Orthographic view turned by theta about the vertical axis: pixel column and row of every voxel."""
    c, s = math.cos(theta), math.sin(theta) * sign
    u = X * c + Z * s
    return np.round(Wc / 2 + u * HN).astype(int), np.round(20 + (1 - Y) * HN).astype(int)


def carve(sign):
    out = np.zeros(X.shape, np.int8)
    for k, (m, _) in enumerate(V):
        mm = ndimage.binary_dilation(m, iterations=A.tol) if A.tol else m
        px, py = project(math.radians(k * A.step), sign)
        ok = (px >= 0) & (py >= 0) & (px < Wc) & (py < Hc)
        inside = np.zeros(X.shape, bool); inside[ok] = mm[py[ok], px[ok]]
        out += ~inside
    return out <= A.miss


def agreement(occ, sign):
    """Per view: how well the carved shape's outline matches the view's cut-out (IoU)."""
    res = []
    for k, (m, _) in enumerate(V):
        px, py = project(math.radians(k * A.step), sign)
        sil = np.zeros_like(m); ok = occ & (px >= 0) & (py >= 0) & (px < Wc) & (py < Hc)
        sil[py[ok], px[ok]] = True; sil = ndimage.binary_closing(sil, iterations=2)
        res.append(float((sil & m).sum() / max(1, (sil | m).sum())))
    return res


signs = [A.sign] if A.sign else [1.0, -1.0]
best = None
for sg in signs:
    occ = carve(sg); ag = agreement(occ, sg)
    if best is None or np.mean(ag) > np.mean(best[2]): best = (sg, occ, ag)
    print(f"turning direction {sg:+.0f}: per-view agreement {[round(a, 3) for a in ag]}, mean {np.mean(ag):.3f}")
sign, occ, ag = best
lab, n = ndimage.label(occ); occ = lab == (1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1)))))
t_carve = time.time() - T0 - t_cut


def depth_step(occ, sign):
    """Carve dents with Depth Anything. Its depth is relative, so per view it is fitted (locally affine) to
    trusted points: hull surface that lies on another view's outline rim, i.e. touches the real surface."""
    S = np.argwhere(occ & ~ndimage.binary_erosion(occ)); P = np.stack([xs[S[:, 0]], ys[S[:, 1]], xs[S[:, 2]]], 1)
    rim = np.zeros(len(S), np.int8)                 # how many views see this surface voxel on their outline
    proj = []
    for k, (m, _) in enumerate(V):
        th = math.radians(k * A.step); c, s = math.cos(th), math.sin(th) * sign
        pu = np.clip(np.round(Wc / 2 + (P[:, 0] * c + P[:, 2] * s) * HN).astype(int), 0, Wc - 1)
        pv = np.clip(np.round(20 + (1 - P[:, 1]) * HN).astype(int), 0, Hc - 1)
        edge_d = ndimage.distance_transform_edt(~(m & ~ndimage.binary_erosion(m)))
        onrim = edge_d[pv, pu] <= 1.5; rim += onrim; proj.append((pu, pv, onrim, c, s))
    votes = np.zeros(occ.shape, np.int8); X3 = np.stack([X, Y, Z], -1)
    for k, (m, _) in enumerate(V):
        pu, pv, onrim, c, s = proj[k]; dd = np.array([-s, 0.0, c]); d = P @ dd
        order = np.argsort(d)                          # nearest written last, so it wins
        zb = np.full((Hc, Wc), -np.inf, np.float32); vid = np.full((Hc, Wc), -1)
        zb[pv[order], pu[order]] = d[order]; vid[pv[order], pu[order]] = order
        core = ndimage.binary_erosion(m, iterations=3) & (vid >= 0)
        trusted = core.copy(); trusted[core] = (rim[vid[core]] - onrim[vid[core]]) > 0
        x = DEP[k]; w = trusted.astype(np.float32); g = lambda a: ndimage.gaussian_filter(a, 30)
        Sw, Sx, Sy = g(w), g(w * x), g(w * np.where(trusted, zb, 0))
        Sxx, Sxy = g(w * x * x), g(w * x * np.where(trusted, zb, 0))
        a = (Sxy - Sx * Sy / (Sw + 1e-6)) / (Sxx - Sx * Sx / (Sw + 1e-6) + 1e-6); a = np.clip(a, 0, None)
        b = (Sy - a * Sx) / (Sw + 1e-6); pred = a * x + b
        ok_fit = core & (Sw > 0.02)
        floor = np.where(ok_fit, np.maximum(pred, zb - A.cap * vs) + A.margin * vs, np.inf)   # carve what is nearer than this
        u = np.round(Wc / 2 + (X * c + Z * s) * HN).astype(int); r = np.round(20 + (1 - Y) * HN).astype(int)
        okp = occ & (u >= 0) & (r >= 0) & (u < Wc) & (r < Hc)
        dv = X * dd[0] + Z * dd[2]
        hit = np.zeros(occ.shape, bool); hit[okp] = dv[okp] > floor[r[okp], u[okp]]
        votes += hit
        print(f"  view {k}: trusted px {int(trusted.sum())}, fitted px {int(ok_fit.sum())}, voxels to carve {int(hit.sum())}")
    cut = occ & (votes >= A.votes); np.save(f"{OUT}/{A.out}_cut.npy", np.packbits(cut)); np.save(f"{OUT}/{A.out}_occ.npy", np.packbits(occ))
    occ2 = occ & ~cut
    lab, n = ndimage.label(occ2); occ2 = lab == (1 + int(np.argmax(ndimage.sum(occ2, lab, range(1, n + 1)))))
    print(f"depth step carved {int(cut.sum())} voxels ({100 * cut.sum() / occ.sum():.1f}%)")
    return occ2


if A.depth:
    occ = depth_step(occ, sign); ag = agreement(occ, sign)
    print("agreement after depth step", [round(a, 3) for a in ag])

# mesh + colour from the most head-on view (orthographic z-buffer per view for visibility)
vol = ndimage.gaussian_filter(np.pad(occ, 2).astype(np.float32), 0.9)
Vt, F, Nrm, _ = measure.marching_cubes(vol, 0.5)
# smoothed normals for choosing colours: voxel steps make raw normals jitter between neighbouring views
sv = ndimage.gaussian_filter(np.pad(occ, 2).astype(np.float32), A.nsmooth)
G = np.stack([ndimage.map_coordinates(np.gradient(sv, axis=a), Vt.T, order=1) for a in range(3)], 1)
Ns = -G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
if (Ns * Nrm).sum(1).mean() < 0: Ns = -Ns
Vt = (Vt - 2) * vs; P = np.stack([Vt[:, 0] - half, Vt[:, 1], Vt[:, 2] - half], 1)
col = np.zeros((len(P), 3)); wsum = np.zeros(len(P)); bestf = np.full(len(P), -2.0)
surf = occ & ~ndimage.binary_erosion(occ); S = np.argwhere(surf)
Sp = np.stack([xs[S[:, 0]], ys[S[:, 1]], xs[S[:, 2]]], 1)
for k, (m, rgb) in enumerate(V):
    th = math.radians(k * A.step); c, s = math.cos(th), math.sin(th) * sign
    def uv(Q): return np.round(Wc / 2 + (Q[:, 0] * c + Q[:, 2] * s) * HN).astype(int), np.round(20 + (1 - Q[:, 1]) * HN).astype(int)
    depth_dir = np.array([-s, 0.0, c])                   # toward this view's camera (bigger = nearer)
    su, sv = uv(Sp); sd = Sp @ depth_dir
    zb = np.full((Hc, Wc), -np.inf); ok = (su >= 0) & (sv >= 0) & (su < Wc) & (sv < Hc)
    np.maximum.at(zb, (sv[ok], su[ok]), sd[ok]); zb = ndimage.maximum_filter(zb, 3)
    pu, pv = uv(P); pd = P @ depth_dir; okp = (pu >= 0) & (pv >= 0) & (pu < Wc) & (pv < Hc)
    vis = np.zeros(len(P), bool); vis[okp] = pd[okp] >= zb[pv[okp], pu[okp]] - 2.5 * vs
    face = Ns @ depth_dir                               # how directly this view sees the surface
    core = ndimage.binary_erosion(m, iterations=4)       # sample well inside the cut-out: no background specks
    use = vis & (face > 0.15) & core[np.clip(pv, 0, Hc - 1), np.clip(pu, 0, Wc - 1)]
    w = np.where(use, face, 0) ** A.cpow                      # blend the views that face it most
    col[use] += w[use, None] * rgb[pv[use], pu[use]] / 255.0; wsum += w
    bestf = np.maximum(bestf, np.where(use, face, -2))
col = np.where(wsum[:, None] > 0, col / np.maximum(wsum, 1e-9)[:, None], 0)
t_mesh = time.time() - T0 - t_cut - t_carve
np.savez(f"{OUT}/{A.out}.npz", V=P.astype(np.float32), F=F.astype(np.int32), C=col.astype(np.float32), sign=sign)
with open(f"{OUT}/{A.out}.obj", "w") as f:                # OBJ with vertex colours (widely read)
    for p, c_ in zip(P, col): f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c_[0]:.3f} {c_[1]:.3f} {c_[2]:.3f}\n")
    for t in F + 1: f.write(f"f {t[0]} {t[2]} {t[1]}\n")
print(json.dumps({"views": names, "sign": sign, "agreement": [round(a, 3) for a in ag], "mean_agreement": round(float(np.mean(ag)), 3),
                  "voxels": int(occ.sum()), "triangles": len(F), "uncoloured_vertices": int((bestf < -1).sum()),
                  "s_cutout": round(t_cut, 1), "s_carve": round(t_carve, 1), "s_mesh_colour": round(t_mesh, 1)}))
