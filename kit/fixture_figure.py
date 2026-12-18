"""Draw the 09A.1 evaluator sheet from generated volumes (optional Matplotlib)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np

from fixture_views import grid, images, project


def draw(folder, output):
    index = json.loads((folder/'evaluate/index.json').read_bytes())
    solids = {r['candidate']: grid(folder/'inspect'/k/'candidate.npy')
              for k, r in index['cases'].items()}
    ink, sub, teal, rust = '#142f3d', '#446373', '#007b73', '#c0441c'
    fig = plt.figure(figsize=(12, 7.7), dpi=158, facecolor='white')

    def text(x, y, value, size=12, color=ink, align='left', bold=False):
        fig.text(x, y, value, fontsize=size, weight='bold' if bold else 'normal',
                 color=color, ha=align, va='center')

    def show(center, bottom, height, array):
        width = height*7.7/12*array.shape[1]/array.shape[0]
        ax = fig.add_axes([center-width/2, bottom, width, height])
        ax.imshow(array, interpolation='nearest', aspect='auto')
        ax.axis('off')

    def material(a):
        clay = images(project(a, 'z+'))['clay'].astype(float)
        return np.where((clay > 0)[..., None], (clay[..., None]/239)*to_rgb('#84b6bf'), 1.)

    def rule(y):
        fig.add_artist(plt.Line2D([.025, .975], [y, y], lw=1, color='#bcd1d5'))

    text(.025, .959, 'Why the inspector needs a second view', 20, bold=True)
    text(.975, .957, f"09A.1    /    SEED {index['seed']}", 11, teal, 'right', True)
    rule(.914)
    text(.025, .867, '01    Plates', 15, teal, bold=True)
    text(.025, .794, 'Side outline', 12, bold=True)
    text(.025, .754, 'Given to inspector', 10.6, sub)
    text(.025, .654, 'Front relief', 12, bold=True)
    text(.025, .614, 'New source view', 10.6, sub)
    text(.025, .513, 'Center section', 12, bold=True)
    text(.025, .473, 'Evaluator only', 10.6, sub)
    xs = [.361, .598, .835]
    for x, key, title in zip(xs, ['solid', 'blind', 'through'],
                             ['Solid', 'Blind recess', 'Through-hole']):
        a = solids[key]
        text(x, .867, title, 13, ink, 'center', True)
        side = project(a, 'x+') > 0
        show(x, .725, .1, np.where(side[:, :, None], to_rgb(sub), 1.))
        show(x, .553, .166, material(a)[8:56])
        mid = a[:, 32, :].T[::-1]
        show(x, .45, .09, np.where(mid[20:44, :, None], to_rgb(teal), 1.))
    rule(.417)
    text(.025, .37, '02    Hands', 15, teal, bold=True)
    text(.025, .265, 'Front outline', 12, bold=True)
    text(.025, .223, 'Change from intact', 10.6, sub)
    text(.025, .15, '■   Extra material', 11.2, teal, bold=True)
    text(.025, .101, '■   Missing material', 11.2, rust, bold=True)
    ref = project(solids['intact'], 'z+') > 0
    for x, key, title in zip(xs, ['intact', 'bridge', 'missing-thumb'],
                             ['Intact', 'Bridged fingers', 'Missing thumb']):
        text(x, .37, title, 13, ink, 'center', True)
        a = solids[key]
        pic = material(a)
        hit = project(a, 'z+') > 0
        pic[hit & ~ref] = to_rgb(teal)
        pic[ref & ~hit] = to_rgb(rust)
        show(x, .063, .275, pic)
        n = int((hit != ref).sum())
        text(x, .033, f'{n} pixels changed', 11.5, sub, 'center')
    fig.savefig(output)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(args.folder, args.output)
