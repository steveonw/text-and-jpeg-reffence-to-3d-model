"""Fill unseen colors and render the Round 1 model and comparison sheets."""
import argparse
import json
import numpy as np
from PIL import Image
from render import ROOT, export_archive, renderer_options, run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("name")
parser.add_argument("--archive", help="Replay a published .obj.gz without carving")
renderer_options(parser)
args = parser.parse_args()
n = args.name
O = ROOT/"out/round1"
O.mkdir(exist_ok=True, parents=True)
model = f'{O}/{n}_model.json'
if args.archive:
    export_archive(args.archive, model)
else:
    from scipy.spatial import cKDTree

    with np.load(f'{O}/{n}.npz') as d:
        V, F, C = d['V'], d['F'], d['C'].copy()
    bad = C.sum(1) == 0
    _, ix = cKDTree(V[~bad]).query(V[bad], k=6)
    C[bad] = C[~bad][ix].mean(1)
    np.save(f'{O}/{n}_C.npy', C)
    with open(model, 'w') as stream:
        json.dump({'positions': V.ravel().round(5).tolist(),
                   'indices': F[:, [0, 2, 1]].ravel().tolist(),
                   'colors': C.ravel().round(4).tolist()}, stream)
run("round1", args, model, f'{O}/render_{n}')
names = [f'P1-0{k}' for k in range(1, 9)]
s = Image.new('RGB', (200 * 8, 620), 'white')
for k, nm in enumerate(names):
    s.paste(Image.open(f'{ROOT}/data/round1/{nm}.png').convert('RGB').crop((240, 40, 1040, 1240)).resize((200, 300)), (k * 200, 0))
    s.paste(Image.open(f'{O}/render_{n}/view_{k*45}.png').convert('RGB').crop((56, 0, 456, 600)).resize((200, 300)), (k * 200, 315))
s.save(f'{O}/{n}_compare.png')
f = Image.new('RGB', (4 * 260, 260), 'white')
for i, k in enumerate([0, 1, 2, 7]):
    f.paste(Image.open(f'{O}/render_{n}/view_{k*45}.png').convert('RGB').crop((171, 0, 341, 170)).resize((260, 260)), (i * 260, 0))
f.save(f'{O}/{n}_face.png')
