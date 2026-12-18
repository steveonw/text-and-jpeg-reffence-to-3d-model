"""Post-score 09A.4 reviewer: never deliver to a blind inspector."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from fixture_views import project,images


def png(a):
    buf=BytesIO();Image.fromarray(a).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()


def load_review(root,frozen,score):
    score=json.loads(Path(score).read_bytes())
    cases=[]
    for key,r in score['cases'].items():
        h=json.loads((frozen/key/'hypotheses.json').read_bytes())
        a=np.load(frozen/key/'variants.npy',allow_pickle=False)
        selected=r['selected_source_evaluation']
        view=r['recommendation']['primary_camera'] if selected else h['observed_axis']+'+'
        group=selected['source_group_evaluator_only'] if selected else None
        actual_path=root/'evaluate'/key/group if group else root/'inspect'/key
        observed=root/'inspect'/key
        source_obs={kind:png(np.array(Image.open(observed/f"{h['observed_axis']}+-{kind}.png"))) for kind in ('mask','clay')}
        actual={kind:png(np.array(Image.open(actual_path/f'{view}-{kind}.png'))) for kind in ('mask','clay')}
        variants=[]
        for i,(m,v) in enumerate(zip(a,h['hypotheses'])):
            sim=images(project(m,view))
            variants.append(dict(id=v['id'],aliases=v['aliases'],changed=v['changed_cells'],
                                 supplied=v['supplied'],predicted={kind:png(sim[kind]) for kind in ('mask','clay')},
                                 survives_mask=i in selected['mask_survivor_indices'] if selected else None,
                                 survives_relief=i in selected['primary_controlled_relief_survivor_indices'] if selected else None,
                                 exact_truth=i in r['exact_truth_variant_indices_evaluator_only']))
        cases.append(dict(candidate=r['candidate'],design=r['design'],family=r['family'],
                          observed_axis=h['observed_axis'],source_obs=source_obs,view=view,selected=selected,
                          actual=actual,variants=variants,action=r['action'],recommendation=r['recommendation'],
                          ranking=r['ranking'],source_status=h['source_status'],appearance=h['appearance_alternative'],
                          initial_compatible=len(r['initial_compatible_indices']),exact_truth_count=len(r['exact_truth_variant_indices_evaluator_only'])))
    return dict(seed=score['seed'],summary=score['summary'],cases=cases)


def build(root,frozen,score,output):
    data=load_review(Path(root),Path(frozen),score)
    template=Path(__file__).with_name('hypothesis_review.html').read_text()
    Path(output).write_text(template.replace('/*DATA*/{}',json.dumps(data,separators=(',',':'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','frozen','score','output'):p.add_argument(name,type=Path)
    a=p.parse_args();build(a.root,a.frozen,a.score,a.output)
