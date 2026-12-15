# kai_view.py NAME : fill unseen colours, render with cpu3d, write NAME_compare.png (inputs on top) and a face close-up
import os as _os
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # the repo folder
import json, sys, subprocess, numpy as np
from scipy.spatial import cKDTree
from PIL import Image
n = sys.argv[1]; O = f'{ROOT}/out/round1'
d = np.load(f'{O}/{n}.npz'); V, F, C = d['V'], d['F'], d['C'].copy()
bad = C.sum(1) == 0; _, ix = cKDTree(V[~bad]).query(V[bad], k=6); C[bad] = C[~bad][ix].mean(1)
np.save(f'{O}/{n}_C.npy', C)
json.dump({'positions': V.ravel().round(5).tolist(), 'indices': F[:, [0, 2, 1]].ravel().tolist(), 'colors': C.ravel().round(4).tolist()}, open(f'{O}/{n}_model.json', 'w'))
subprocess.run(['node', f'{ROOT}/kit/kai_render.mjs', f'{O}/{n}_model.json', f'{O}/render_{n}'], check=True, capture_output=True)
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
