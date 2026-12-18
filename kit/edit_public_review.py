"""Public count-only 09A.5 review — no image pixels, grids or ray coordinates."""
import argparse
import html
import json
from pathlib import Path

def build(score,out):
    r=json.loads(Path(score).read_bytes());s=r['summary']
    cells=[]
    for name in ('cases','exact_corrections','adversarial_rejections','exact_rollbacks','unresolved_errors','clean_changed','accepted_harmed_cells','held_out_mask_regressions'):
        cells.append(f'<div class="stat"><strong>{s[name]}</strong>{html.escape(name.replace("_"," "))}</div>')
    rows=[]
    for v in sorted(r['cases'].values(),key=lambda q:(not q['committed'],q['case'],q['design'])):
        label=html.escape(v['case']+' / '+v['design'])
        rows.append(f'<tr><td>{label}</td><td>{v["range_samples"]}</td><td>{v["extra_removed"]}</td><td>{v["missing_restored"]}</td><td>{v["before_truth_error"]} → {v["after_truth_error"]}</td><td>{"Commit" if v["committed"] else "Retain"}</td></tr>')
    mimics=[]
    for v in r['cases'].values():
        for t in v['trials']:
            if t['id'].startswith('09a4:near_') and t['mask_compatible']:
                mimics.append(f'<li>{html.escape(t["id"])}: supplied mask matches, {t["truth_error_cells"]} true error cells remain; rejected ({html.escape(", ".join(t["reasons"]))}).</li>')
    Path(out).write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CPU3D Step 09A.5 numeric review</title><style>body{max-width:960px;margin:auto;padding:24px 16px;color:#193648;font:16px/1.5 system-ui;background:#f7f9f9}h1{font-size:32px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}.stat{background:#e5f0ef;border-radius:8px;padding:12px;font-size:14px}.stat strong{font-size:26px;display:block}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:9px;border-bottom:1px solid #c5d6d9;font-size:14px}th{background:#193648;color:white}.sc{overflow:auto}small{color:#586f78}</style><h1>09A.5 · Reversible local edits</h1><p>Independent numeric scoring on calibrated synthetic fixtures. No withheld pixels, geometry or coordinates are embedded.</p><div class="grid">'''+''.join(cells)+'''</div><h2>Committed vs retained</h2><div class="sc"><table><thead><tr><th>Case</th><th>Range samples</th><th>Removed cells</th><th>Restored cells</th><th>True error cells</th><th>Decision</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table></div><h2>Rejected silhouette-only proposals</h2><ul>'''+''.join(mimics)+'''</ul><p><small>Trusted synthetic first-hit range localizes a surface cell; it does not certify any unobserved interior. No default pipeline or source geometry changed. The full reviewer is private.</small></p></html>''')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('score');p.add_argument('out');a=p.parse_args();build(a.score,a.out)
