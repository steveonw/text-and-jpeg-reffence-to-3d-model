"""Render exact candidate predictions versus observed withheld masks, after scoring."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from fixture_views import project,images

def build(root,frozen,report,output):
    cases=json.loads(Path(report).read_bytes())['cases']
    choices=[next((k,r) for k,r in cases.items() if r['candidate']=='solid' and r['design']=='through'),
             next((k,r) for k,r in cases.items() if r['candidate']=='offset-thin-web'),
             next((k,r) for k,r in cases.items() if r['candidate']=='missing-thumb')]
    fig,axes=plt.subplots(3,4,figsize=(10.8,7.8),facecolor='white',layout='constrained',gridspec_kw={'height_ratios':[1,1,1]})
    for n,(key,r) in enumerate(choices):
        a=np.load(Path(frozen)/key/'variants.npy',allow_pickle=False); ids=r['hypothesis_ids']
        e=r['selected_source_evaluation'];v=e['primary_camera']
        if r['candidate']=='solid': selected=[0,next(i for i,m in enumerate(ids) if 'shallow' in m),next(i for i,m in enumerate(ids) if 'through' in m)]
        elif r['candidate']=='offset-thin-web':selected=[0,1,e['mask_survivor_indices'][0]]
        else:selected=[0,1,2]
        for j,num in enumerate(selected):
            ax=axes[n,j];sim=images(project(a[num],v))['mask']
            ax.imshow(sim,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            initial=num in r['initial_compatible_indices']; survives=num in e['mask_survivor_indices']
            ax.set_title(ids[num].replace('feature_0_','F0 ').replace('feature_1_','F1 ').replace('_',' '),
                         fontsize=11,fontweight='bold')
            ax.set_xlabel('survives new mask' if survives else ('rejected by new mask' if initial else 'initially rejected'),
                          color='#16766b' if survives else '#b74c31',fontsize=9)
            ax.set_xticks([]);ax.set_yticks([])
        ax=axes[n,3]
        folder=Path(root)/'evaluate'/key/e['source_group_evaluator_only']
        mask=np.array(Image.open(folder/f'{v}-mask.png'))
        ax.imshow(mask,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set_title(f"Withheld source {v}",fontsize=11,fontweight='bold',color='#16766b')
        ax.set_xlabel(f"{len(e['mask_survivor_indices'])}/{len(r['initial_compatible_indices'])} survive (all variants)",fontsize=9)
        ax.set_xticks([]);ax.set_yticks([])
        axes[n,0].set_ylabel({'solid':'Hidden plate hole','offset-thin-web':'Hidden web','missing-thumb':'Missing thumb'}[r['candidate']],
                             fontsize=11,fontweight='bold',labelpad=10)
    fig.suptitle('A source observation rejects alternatives — not a repair decision',fontsize=16,fontweight='bold',color='#183044')
    fig.savefig(output,dpi=150);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','frozen','report','output'):p.add_argument(n,type=Path)
    a=p.parse_args();build(a.root,a.frozen,a.report,a.output)
