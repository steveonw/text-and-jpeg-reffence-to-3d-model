"""python3 r2_shots.py MODEL.npz OUTDIR [views] [--turn N]
Writes the model as JSON and renders it with cpu3d from the R2 cameras (level and head views) and an optional turntable."""
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import json, math, subprocess, sys, numpy as np
model, out = sys.argv[1], sys.argv[2]
views = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else "1,2,3,4,5,6,7,8").split(",")]
turn = int(sys.argv[sys.argv.index('--turn') + 1]) if '--turn' in sys.argv else 0
CAM = {int(v["id"][3:]): v for v in json.load(open(f'{ROOT}/data/round2/cameras.json'))['views']}
d = np.load(model); V, F, C = d['V'], d['F'], d['C']
mj = model.replace('.npz', '_model.json')
json.dump({'positions': V.ravel().round(5).tolist(), 'indices': F[:, [0, 2, 1]].ravel().tolist(), 'colors': C.ravel().round(4).tolist()}, open(mj, 'w'))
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
job = out + '/job.json'; import os; os.makedirs(out, exist_ok=True)
json.dump({'model': mj, 'out': out, 'W': W, 'H': H, 'shots': shots}, open(job, 'w'))
subprocess.run(['node', f'{ROOT}/kit/r2_render.mjs', job], check=True)
