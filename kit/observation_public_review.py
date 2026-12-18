"""Make a dependency-free count-only 09A.7 review from public aggregate JSON."""
import argparse,json
from pathlib import Path

def render(m):
    data=json.dumps(m,separators=(',',':')).replace('</','<\\/')
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CPU3D | 09A.7 matched observation review</title><style>
:root{color-scheme:light;--ink:#193648;--muted:#516974;--line:#cbd9dc;--accent:#007c77}*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;margin:0;color:var(--ink);background:#f1f5f5}main{max-width:1000px;margin:auto;padding:30px 20px 50px}h1{font-size:clamp(24px,4vw,38px);margin:0 0 10px}p{line-height:1.5;color:var(--muted)}h2{font-size:19px;margin:0 0 15px}
.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;margin-top:20px}
.kpis{display:flex;flex-wrap:wrap;display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px}.kpi{flex:1;min-width:130px;padding:13px;background:#edf5f4;border-radius:8px}
.kpi strong{font-size:24px;display:block}.kpi span{font-size:12px;color:var(--muted)}button{font:inherit;border:1px solid var(--line);padding:9px 16px;border-radius:7px;background:white;color:var(--ink);cursor:pointer;margin-right:5px}button[aria-pressed=true]{background:var(--accent);color:white;border-color:var(--accent)}button:focus-visible{outline:3px solid #eb9638}
.barline{display:flex;display:grid;grid-template-columns:115px 1fr 70px;gap:8px;align-items:center;margin:12px 0}.track{flex:1;height:22px;background:#e5eeee;border-radius:4px;overflow:hidden}.fill{height:100%;background:#007c77}.fill.ai{background:#6d5a92}.fill.oracle{background:#a8b6ba}.number{min-width:57px;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}td,th{text-align:right;padding:11px 9px;border-bottom:1px solid var(--line)}td:first-child,th:first-child{text-align:left}th{color:var(--muted);font-size:12px}h3{font-size:16px;margin-top:18px}
@media(max-width:500px){main{padding:20px 12px}.panel{padding:14px}.barline{grid-template-columns:90px 1fr 58px;font-size:13px}.kpi strong{font-size:20px}} </style></head>
<body><main><h1>09A.7 &middot; Which observation helps?</h1><p>Matched single-observation pilot. Every policy has the same sensor quota and the same frozen editor. Compare additional corrected cells over the no-observation edit, not over the raw candidate.</p>
<div class="panel"><div class="kpis" id="kpis"></div></div>
<section class="panel"><h2>Additional useful correction</h2><div role="group" aria-label="Sensor"><button id="mask" aria-pressed="true">One mask</button><button id="range" aria-pressed="false">One range frame</button></div><p id="sensorinfo"></p><div id="bars"></div>
<p>The oracle is the best allowed single observation, computed after all choices froze. It is not a deployable policy. Mask and range are separate arms, not additive improvements.</p>
<div class="scroll"><table><thead><tr><th>Policy</th><th>Gain</th><th>Positive</th><th>Oracle gap</th><th>Correct-cell harm</th><th>Gauge correct</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section class="panel"><h2>What changed our thinking</h2><p id="finding"></p><p>The original static witness gate declined a valid two-cell atomic replacement; an experimental gate passed the targeted positive and negative controls. That revision was not enabled in the matched trial.</p><p>One cooperative blinded AI run, not OS isolated. Reused template families are correlated; new cases are synthetic. No real sensor prices, token costs or sequential view results. All decisions and ground-truth opportunity tables remain private.</p></section>
<section class="panel"><h2>Next investigation</h2><p>Keep the older selector as the reference baseline. Improve hypothesis coverage for rounded or hidden passages; test sparse range probes and the artist-inspired scale brush in separately controlled stages. No inferred geometry is silently certified.</p></section></main>
<script>const data='''+data+''';const labels={fixed:"Fixed",random:"Random",legacy:"Legacy",frontier:"New CPU",agent:"AI"};const order=["fixed","random","legacy","frontier","agent"];
function el(tag,x,cls){const a=document.createElement(tag);if(x!==undefined)a.textContent=x;if(cls)a.className=cls;return a}
function show(s){document.getElementById("mask").setAttribute("aria-pressed",s==="mask");document.getElementById("range").setAttribute("aria-pressed",s==="range");const d=data.fresh[s];document.getElementById("sensorinfo").textContent=d.cases+" eligible cases across "+d.groups+" distinct public-input groups; "+d.opportunities+" had a positive opportunity.";
const bars=document.getElementById("bars");bars.innerHTML="";const tr=document.getElementById("rows");tr.innerHTML="";
function bar(title,n,cls){const line=el("div",undefined,"barline");line.appendChild(el("span",title));const track=el("div",undefined,"track"),fill=el("div",undefined,"fill "+cls);fill.style.width=(100*Math.max(0,n)/Math.max(1,d.optimum_gain))+"%";track.appendChild(fill);line.appendChild(track);line.appendChild(el("span",n.toLocaleString(),"number"));bars.appendChild(line)}
bar("Oracle",d.optimum_gain,"oracle");for(const k of order){const p=d[k];bar(labels[k],p.gain,k==="agent"?"ai":"");const row=el("tr");for(const v of [labels[k],p.gain,p.positive_cases,p.regret,p.harm,p.gauge_correct+"/"+p.gauge_cases])row.appendChild(el("td",v));tr.appendChild(row)}
}
const kpis=document.getElementById("kpis");for(const [v,l] of [[data.cases,"synthetic cases"],[data.distinct_public_groups,"public-input groups"],[data.all_frozen_outcomes,"frozen outcomes"],[data.all_outcomes_correct_cell_harm,"correct cells harmed"]]){const a=el("div",undefined,"kpi");a.appendChild(el("strong",v));a.appendChild(el("span",l));kpis.appendChild(a)}
document.getElementById("finding").textContent="Legacy recovered "+data.fresh.mask.legacy.gain+" of "+data.fresh.mask.optimum_gain+" attainable mask cells, and "+data.fresh.range.legacy.gain+" of "+data.fresh.range.optimum_gain+" range cells. AI and the new CPU heuristic obtained identical final grids on every eligible case in both arms. They improved more small range cases than legacy but underestimated large rounded through-hole opportunities.";
document.getElementById("mask").onclick=()=>show("mask");document.getElementById("range").onclick=()=>show("range");show("mask");</script></body></html>'''

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('measurements');p.add_argument('out');a=p.parse_args()
    Path(a.out).write_text(render(json.loads(Path(a.measurements).read_text())))
