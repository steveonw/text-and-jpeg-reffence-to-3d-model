"""Private evaluator figure: source truth, candidate and trial cross-sections."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fixture_views import grid,project
from check_edits import reconstruct

def build(root,frozen,score,out):
    root,frozen,score,out=map(Path,(root,frozen,score,out));r=json.loads(score.read_bytes())
    chosen=['bridge','web','missing-boss-measured','missing-skin-measured','missing-thumb']
    fig,axes=plt.subplots(len(chosen),4,figsize=(12,12.5),facecolor='#f4f8f8')
    fig.subplots_adjust(left=.15,right=.98,top=.88,bottom=.06,hspace=.28,wspace=.10)
    fig.text(.04,.966,'09A.5 / Evidence-guided repairs',color='#18364a',fontsize=23,weight='bold')
    fig.text(.04,.933,'Reviewer-only source truth · Seed '+str(r['seed'])+' · all geometry remains in grid coordinates',color='#516b74',fontsize=12)
    for i,name in enumerate(chosen):
        key,v=next((k,v) for k,v in r['cases'].items() if v['case']==name)
        b=grid(root/'inspect'/key/'candidate.npy');truth=grid(root/'evaluate'/key/'truth.npy')
        final=grid(frozen/key/'result.npy');j=json.loads((frozen/key/'journal.json').read_bytes())
        if name=='missing-thumb':
            trial=next(t for t in j['trials'] if t['id']=='09a4:near_low_depth')
            a=reconstruct(b,trial['proposal'],j['evidence_sha256'])
            use='y+';status='REJECTED';detail='mask-compatible in Z, wrong depth'
        else:
            a=final;use='z+';status='COMMITTED';detail=f'{v["before_truth_error"]} → {v["after_truth_error"]} true error cells'
            if name in ('missing-boss-measured','missing-skin-measured'):use='y+'
        if name=='missing-skin-measured':
            y=int(np.argmax((a!=b).sum((0,2))));p=[q[:,y,:].T[::-1] for q in (b,a,truth)];use=f'Y slice {y}'
        else:p=[project(b,use)>0,project(a,use)>0,project(truth,use)>0]
        def rgb(m):
            arr=np.zeros((64,64,3),dtype=np.uint8);arr[:]=[231,238,239];arr[m]=[35,65,79];return arr
        panels=[rgb(q) for q in p]
        d=rgb(p[0]&p[1]);d[p[0]&~p[1]]=[196,79,58];d[~p[0]&p[1]]=[5,143,127]
        panels.append(d)
        for k,ax in enumerate(axes[i]):
            ax.imshow(panels[k],interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if i==0:ax.set_title(['Original','Proposed','Source (private)','Mask / slice change'][k],fontsize=11,weight='bold',color='#18364a')
        label={'bridge':'Finger bridge','web':'Bore web','missing-boss-measured':'Missing boss','missing-skin-measured':'Finger surface','missing-thumb':'Missing thumb'}[name]
        axes[i,0].set_ylabel(f'{label}\n{use}  •  {status}',rotation=0,ha='right',va='center',fontsize=10,color='#18364a',labelpad=8)
        axes[i,1].set_xlabel(detail,fontsize=9,color='#087e71' if status=='COMMITTED' else '#a1392d')
    fig.text(.12,.018,'Red: removed   ·   Teal: added   ·   Projections and a selected slice do not certify the whole source',fontsize=10,color='#516b74')
    fig.savefig(out,dpi=135);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','frozen','score','out'):p.add_argument(k)
    a=p.parse_args();build(a.root,a.frozen,a.score,a.out)
