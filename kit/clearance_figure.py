"""Post-score overview of six matched cross-sections and clearance profiles."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from fixture_views import grid


def build(root,frozen,report,output):
    rows=json.loads(Path(report).read_bytes())['cases']
    cases={r['candidate']:(key,r) for key,r in rows.items() if r['family']!='plate'}
    fig=plt.figure(figsize=(11,7.5),facecolor='white',layout='constrained')
    gs=fig.add_gridspec(3,6,height_ratios=[1,1,.75])
    cmap=ListedColormap(['#edf2f4','#173e56','#d34f34','#f5cc69'])
    groups=[('intact','bridge','missing-thumb'),('offset-open','offset-thin-web','offset-throat')]
    colors=['#218183','#ce543b','#5575a8']
    titles={'intact':'Intact hand','bridge':'Finger bridge','missing-thumb':'Missing thumb',
            'offset-open':'Offset bore','offset-thin-web':'One-cell web','offset-throat':'Narrow throat'}
    for j,group in enumerate(groups):
        common=cases[group[1]][1]['measurement']['bottleneck_indices'][0]
        for col,label in enumerate(group):
            k,r=cases[label];m=r['measurement'];dim='xyz'.index(m['axis'])
            a=np.take(grid(Path(root)/'inspect'/k/'candidate.npy'),common,axis=dim)
            states=np.take(np.load(Path(frozen)/k/'states.npy'),common,axis=dim)
            view=a.astype('u1'); view[states==2]=2;view[states==3]=3
            ax=fig.add_subplot(gs[j,col*2:col*2+2])
            ax.imshow(view.T,origin='lower',extent=(0,64,0,64),cmap=cmap,vmin=0,vmax=3,interpolation='nearest')
            b=m['corridor_bounds'];ax.add_patch(Rectangle((b[0][0],b[1][0]),b[0][1]-b[0][0],b[1][1]-b[1][0],fill=False,linestyle='--',edgecolor='#199c89',lw=1.7))
            w=m['profile_cells'][common-m['axial_range'][0]]
            rad=min(m['cap_cells'],w+2)/2
            x,y=m['center_boundaries'];ax.add_patch(Rectangle((x-rad,y-rad),2*rad,2*rad,fill=False,edgecolor='#e29a35',lw=1.6))
            ax.set_title(f"{titles[label]} | {m['width_cells']} cells",fontsize=12,fontweight='bold',color='#183044')
            ax.set_xlabel(f"{m['transverse_axes'][0].upper()} cell boundary · {m['axis'].upper()} slice {common}",fontsize=9)
            ax.set_ylabel(m['transverse_axes'][1].upper(),fontsize=9)
            ax.set_xticks([0,16,32,48,64]);ax.set_yticks([0,16,32,48,64]); ax.tick_params(labelsize=8)
        ax=fig.add_subplot(gs[2,j*3:j*3+3])
        for color,label in zip(colors,group):
            m=cases[label][1]['measurement']; start,stop=m['axial_range']
            ax.step(np.arange(start,stop),m['profile_cells'],where='mid',label=titles[label],color=color,lw=2)
        ax.set_title('Finger passage' if j==0 else 'Offset passage',fontsize=11,fontweight='bold')
        ax.set_xlabel('Axial slice (cell index)',fontsize=9);ax.set_ylabel('Square width (cells)',fontsize=9)
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper right');ax.set_ylim(-.4,13);ax.tick_params(labelsize=8)
    fig.suptitle('Candidate sections and confined clearance · seed 9303',fontsize=17,fontweight='bold',color='#183044')
    fig.savefig(output,dpi=150);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','frozen','report','output'):p.add_argument(name,type=Path)
    a=p.parse_args();build(a.root,a.frozen,a.report,a.output)
