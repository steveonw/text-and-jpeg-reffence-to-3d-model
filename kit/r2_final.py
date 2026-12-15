# Join body (calibrated, 8 level + 5 high/top views, strict, depth step from clay) and high-res head (no depth step),
# then pull the surface in by the carving's known outward bias (cut-out slack + half a voxel). Writes final npz + OBJ.
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import numpy as np, sys
body, head, out = sys.argv[1], sys.argv[2], sys.argv[3]
def part(d, keep):
    V, F, C = d['V'], d['F'], d['C']; kf = keep(V[F]).all(1); F = F[kf]; used = np.unique(F); rm = -np.ones(len(V), int); rm[used] = np.arange(len(used))
    return V[used], rm[F], C[used]
bv, bf, bc = part(np.load(body), lambda P: P[..., 1] < 0.852); hv, hf, hc = part(np.load(head), lambda P: P[..., 1] >= 0.842)
V = np.vstack([bv, hv]).astype(float); F = np.vstack([bf, hf + len(bv)]); C = np.vstack([bc, hc]); ishead = np.r_[np.zeros(len(bv), bool), np.ones(len(hv), bool)]
n = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
for i in range(3): np.add.at(n, F[:, i], fn)
n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
if (n * (V - np.c_[np.zeros(len(V)), V[:, 1], np.zeros(len(V))])).sum(1).mean() < 0: n = -n
bias = np.where(ishead, 1.5 / 5362.8 + 0.5 / 1200, 1.5 / 1090 + 0.5 / 400)
V = (V - n * bias[:, None]).astype(np.float32)
np.savez(out + '.npz', V=V, F=F, C=C)
with open(out + '.obj', 'w') as f:
    f.write('# Kai, reconstructed from the round-2 pictures only (camera file used for calibration)\n'
            '# units: Kai = 1 tall, y up, origin on the floor between his feet, front faces +z; vertex colours (v x y z r g b)\n')
    for v, c in zip(V, C): f.write('v %.5f %.5f %.5f %.4f %.4f %.4f\n' % (*v, *c))
    for t in F: f.write('f %d %d %d\n' % (t[0] + 1, t[2] + 1, t[1] + 1))
print(len(V), 'vertices', len(F), 'triangles')
