"""Build a publishable, count-only 09A.4 summary; reads only scored JSON."""
import argparse
from html import escape
import json
from pathlib import Path

def build(report,output):
    data=json.loads(Path(report).read_bytes())
    rows=[]
    for r in data['cases'].values():
        selected=r['selected_source_evaluation']
        request=r['recommendation']['primary_camera'] if r['recommendation'] else '—'
        ranks='; '.join(f"{q['axis'].upper()}: {q['mask_separated_pairs']}/{q['pairs']} pairs" for q in r['ranking']) or 'No new direction'
        vals=[r['candidate'],r['design'],str(len(r['initial_compatible_indices'])),request,ranks,
              str(len(selected['mask_survivor_indices'])) if selected else '—',
              selected['outcome'].replace('_',' ') if selected else r['action'].replace('_',' ')]
        rows.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in vals)+'</tr>')
    s=data['summary']
    template='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CPU3D 09A.4 scored summary</title><style>body{font:15px system-ui;margin:0;background:#f1f5f6;color:#173345}main{max-width:1120px;margin:auto;padding:22px}h1{font-size:clamp(25px,4vw,36px)}.card{background:#fff;border:1px solid #cedde4;border-radius:10px;padding:15px;margin:12px 0}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}.number{font-weight:700;font-size:27px;display:block}.table{overflow:auto}table{border-collapse:collapse;width:100%;min-width:740px}td,th{text-align:left;padding:10px;border-bottom:1px solid #dbe4e8;vertical-align:top}th{background:#173345;color:white}tr:nth-child(even){background:#edf4f4}p{line-height:1.5}.muted{color:#52717d}.bar{display:flex;height:26px;border-radius:6px;overflow:hidden}.bar span{display:block}</style></head><body><main><p class="muted">CPU3D / PYTHON · STEP 09A.4</p><h1>Scored hypothesis and camera summary</h1><p>Public count-only review of synthetic seed SEED. This file contains no source observations, image pixels, or occupancy arrays. The complete reviewer is kept separately.</p><div class="metrics"><div class="card"><span class="number">HYPOTHESES</span>Initial geometries</div><div class="card"><span class="number">REQUESTS</span>Camera requests</div><div class="card"><span class="number">REDUCED / REQUESTS</span>New views reduced the compatible set</div></div><div class="card"><h2>After the new source mask</h2><div class="bar"><span style="flex:ONE;background:#21877c"></span><span style="flex:MULTIPLE;background:#7895aa"></span><span style="flex:OUTSIDE;background:#ce5936"></span></div><p>ONE single compatible · MULTIPLE multiple compatible · OUTSIDE outside proposed set. No geometry certified or edit authorized.</p></div><div class="card table"><table><thead><tr><th>Candidate</th><th>Reviewed source design (evaluator)</th><th>Initially compatible</th><th>Requested camera</th><th>Predicted pair separation</th><th>New mask survivors</th><th>Outcome</th></tr></thead><tbody>ROWS</tbody></table></div><p class="muted">Candidate-only counterfactuals were frozen before evaluator data. A single surviving mask does not prove the full source shape.</p></main></body></html>'''
    values={'SEED':data['seed'],'HYPOTHESES':s['initial_hypotheses'],'REQUESTS':s['camera_requests'],'REDUCED':s['selected_view_reduced_mask_set'],
            'ONE':s['selected_view_one_mask_compatible'],'MULTIPLE':s['selected_view_multiple_mask_compatible'],'OUTSIDE':s['selected_view_outside_proposed_set']}
    for k,v in values.items():template=template.replace(k,str(v))
    Path(output).write_text(template.replace('ROWS',''.join(rows)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();build(a.report,a.output)
