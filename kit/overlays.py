# Per input view: where the picture's outline disagrees with the 3D model carved from all 8 views; plus measurements.
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import json, math, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from rembg import remove, new_session
IN, O, OUT = f"{ROOT}/data/round1", f"{ROOT}/out/round1", f"{ROOT}/out/round1/overlays"
import os; os.makedirs(OUT, exist_ok=True)
seg = new_session("u2netp"); HN = 600; N = 220; half = 0.42; vs = 1 / N
xs = np.arange(-half, half, vs); ys = np.arange(0, 1 + vs, vs); sh = (len(xs), len(ys), len(xs))
ld = lambda f: np.unpackbits(np.load(f))[:np.prod(sh)].reshape(sh).astype(bool)
occ = ld(f"{O}/kai4_occ.npy") & ~ld(f"{O}/kai4_cut.npy")
X, Y, Z = np.meshgrid(xs, ys, xs, indexing="ij"); Xo, Yo, Zo = X[occ], Y[occ], Z[occ]
meas = []
for k in range(8):
    name = f"P1-0{k+1}"; img = Image.open(f"{IN}/{name}.png").convert("RGB")
    m = np.asarray(remove(img, session=seg, only_mask=True)) > 127
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m)); lab, n = ndimage.label(m)
    m = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    yy, xx = np.nonzero(m); y0, y1 = yy.min(), yy.max(); s = HN / (y1 - y0 + 1)
    legs = m[int(y0 + .62 * (y1 - y0)):int(y0 + .97 * (y1 - y0))]; lx = np.nonzero(legs)[1].mean()
    # model outline drawn back into this picture's own pixels
    th = math.radians(45 * k); u = Xo * math.cos(th) + Zo * math.sin(th)
    px = np.round(lx + u * HN / s).astype(int); py = np.round(y0 + (1 - Yo) * HN / s).astype(int)
    sil = np.zeros_like(m); ok = (px >= 0) & (py >= 0) & (px < m.shape[1]) & (py < m.shape[0]); sil[py[ok], px[ok]] = True
    sil = ndimage.binary_closing(ndimage.binary_dilation(sil, iterations=2), iterations=3)
    a = np.asarray(img).astype(np.float32) * 0.45 + 140
    a[m & ~sil] = (230, 40, 40); a[sil & ~m] = (40, 90, 230)
    pad = 40; crop = Image.fromarray(a.clip(0, 255).astype(np.uint8)).crop((xx.min() - pad, y0 - pad, xx.max() + pad, y1 + pad))
    crop.thumbnail((700, 900)); crop.save(f"{OUT}/{name}_{45*k:03d}deg_overlay.jpg", quality=90)
    iou = float((m & sil).sum() / (m | sil).sum())
    meas.append({"image": name, "angle_deg": 45 * k, "outline_match": round(iou, 3),
                 "drawn_but_unsupported_px": int((m & ~sil).sum()), "expected_but_missing_px": int((sil & ~m).sum()),
                 "figure_height_px": int(y1 - y0 + 1), "feet_line_y": int(y1), "top_of_head_y": int(y0),
                 "legs_centre_x": round(float(lx), 1), "image_size": list(img.size)})
json.dump(meas, open(f"{OUT}/measurements.json", "w"), indent=1)
for r in meas: print(r)
