# Step 09A.13 — support-aware connected subsets (pilot)
 
**Decision:** retain the unchanged evidence-only verifier and use the bounded selective brush as the next experimental comparison baseline. No production default change.
 
## Design
 
09A.12 established more direct support but rejected much of the mixed-sign ribbon edit as a disconnection. The new method starts with the original 09A.10 batch result. Only cells directly authorized by calibrated first-hit evidence and the supplied stroke remain eligible. Label remaining proposed changes in six-connected mixed-sign components, then try largest first. The connected-only ablation retries rejected groups after an accepted increment; the split arm also partitions failed topology/non-regression groups along a longest axis and relabels each child. Every increment is checked on the current accepted state against the original verifier and original protected witnesses. The cumulative change is bounded to 4,096 cells. Check the combined proposal against the original candidate again and require an exact rollback. Never fill a hidden contact, disconnect a model, or promote an inferred donor/ghost depth. The original gate counts six-connected components; it is not a complete manifold, rigging or physical-integrity proof.
 
Search cap: 48 extra group attempts per case per measurement budget. Largest-first greedy order, deterministic tie-break, rejected singleton groups may be retried after progress. No optimality claim. The original batch result is kept as seed; its verified changes cannot be undone. All three methods receive identical frozen acquisition requests and exact responses from 09A.12 no-extra-ghost-weight certification. Compute costs are not matched; observations are.
 
## Fresh pilot results
 
48 paired cases, 42 distinct public groups, 12 families, two fresh seeds; 24 intentional controls. Four new families: offset splice, opposed shifts, split surface patches, thin flange. One case-pair restricts camera availability. Public initial requests, four readings, follow-up requests, all exact replies and outcomes are sealed before independent scoring. Private answer key and generator remain in private evidence.
 
| Policy | Mask only corrected | 4 rays corrected | 16 rays corrected | 16 rays supported uncommitted | Extra group attempts at 16 | Harm |
|---|---:|---:|---:|---:|---:|---:|
| Batch | 1460 | 1562 | 1790 | 465 | 0 | 0 |
| Connected | 1460 | 1565 | 1937 | 318 | 118 | 0 |
| Connected + split | 1460 | 1565 | 2228 | 27 | 163 | 0 |
 
At 16 rays: 2,255 directly eligible cells; batch repairs 79.4%, split repairs 98.8% (not overall reconstruction accuracy). +438 correct cells from split over batch, eight wins / 40 ties / zero losses; +291 over connected-only, three wins / 45 ties. 59 accepted groups and 20 splitting steps; no cap hit, maximum 34 attempts in any case. 432 total policy/budget outcomes, zero harm; all 24 controls unchanged. Two exact corrected cases; 8,293 starting wrong cells, 6,065 remain. Three defects invisible to available signed first-hit views. 27 directly eligible cells still unresolved; 6,038 remaining wrong cells have no direct eligible edit within this stroke/evidence. Conflicting source cases defer entirely.
 
Example: fresh twisted-ribbon case with 161 eligible cells, batch corrects 2, split corrects 159. Across both ribbons: batch 143 vs split 300. Thin flange 63 vs 142; opposed shifts 196 vs 361. A held-over regression check on the two 09A.12 ribbon cases recovered 151 and 177 cells vs original 0 and 3, not part of the fresh pilot. 
 
## Public CLI
 
Use existing 09A.12 measurement planner with known calibrated camera availability. Do not invent depth replies from the candidate itself.
 
```sh
python kit/brush_certify_cli.py plan CASE initial.json --policy certify_no_ghost
python kit/brush_certify_cli.py follow CASE initial.json prefix.json follow.json
python kit/selective_brush_cli.py CASE initial.json replies.json out --followup follow.json --prefix prefix.json --repair split
```
 
Outputs verified.npy, review.json (individual group proposals/verdicts and aggregate reversible journal), selective_layers.npz (committed and directly supported-but-uncommitted additions/removals). Input untouched. Group attempt cap 48; `--repair batch`, `--repair connected`, `--repair split` enable comparisons. `--cap` may reduce compute. All source, topology, witness and no-regression gates are unchanged.
 
## 09A.14 proposed: action-aware acquisition
 
Now the limiting resource is evidence, not handling most eligible cells. Hold selective search fixed; design bounded, matched-budget ray selection for useful connected repair groups, especially exposed source hits near missing attachment contacts and measurements that can complete separated supported patches. Compare 09A.12 direct-cell priority and a contact/context objective at identical actual signed readings, keep unknown geometry and view availability explicit. Measure verified corrections, newly supported cells, residual supported-but-blocked, harm and computational cost. Test novel shapes, hidden alternatives, contradictory masks and controls. Additional real calibrated views, source measurements or explicit user intent are required for otherwise unobservable geometry; synthetic first hits are not real-photo depth. No production automation or AI inspector tested here.
 
[Aggregate measurements](../../results/round2/09a13/measurements.json) · [Public summary](../../results/round2/09a13/summary.html)
