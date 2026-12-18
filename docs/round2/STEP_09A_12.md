# Step 09A.12 — distinguish, then certify (pilot)
 
**Decision:** retain the evidence-only gate. Prefer the simpler certification planner without extra ghost weighting for the next experiment; do not change production defaults.
 
The user’s comparative scale brush is a proposal generator, not an authority to reconstruct hidden depth. 09A.11 spent too much of its follow-up quota distinguishing alternatives. Here four common donor-weighted first hits are followed by twelve observations selected for expected new free/hit cell support. Softly downweight contradicted variants, retain a 25% unknown-probe bucket before feasibility filtering; local ±1/±3 depth probes are hypotheses only. Exclude known/protected cells and discount prospective overlaps. Compare identical optimizer with/without 3× unresolved ghost priority. The same original gate checks every output, including topology, source regression and journals.
 
## Results
48 paired synthetic cases (38 distinct public input groups), 12 families, two fresh seeds; 24 intentional controls. Four new geometries: twisted ribbon, slanted rails, blind recess and edge flare. Each non-mask arm paid exactly 4 and 16 signed rays per case. Some cameras withheld. The public proposal and initial requests, four exact source replies, follow-up requests and final outcomes were sealed before independent scoring. The private answer key and generator remain in the private evidence archive.
 
| Policy | Corrected at 4 | Corrected at 16 | Newly cell-certifiable vs mask | Harm |
|---|---:|---:|---:|---:|
| Mask | 613 | 613 | 0 | 0 |
| Legacy | 657 | 815 | 375 | 0 |
| Weighted | 735 | 940 | 416 | 0 |
| Staged | 735 | 786 | 251 | 0 |
| Certify (ghost weight) | 735 | 983 | 766 | 0 |
| Certify (no extra ghost weight) | 735 | 983 | 767 | 0 |
 
Certify vs weighted: 9 wins, 2 losses, 37 ties; vs staged 11 wins, 2 losses, 35 ties; vs no-extra-ghost 48 ties. 24 controls unchanged in every arm. Only two exact corrected cases. Initial 7,018 wrong cells, 6,035 remain after certification. Two unwanted defects invisible even to all six signed first-hit views; three invisible to available cameras. 18 cases with no compatible raw variant after certification, so selecting a surviving variant cannot be assumed sufficient.
 
**Failure worth pursuing:** twisted ribbon yielded 240 newly certifiable cells, only 3 corrections vs weighted's 190. The original verifier rejects whole candidate edit batches producing new disconnected components. More direct evidence is not necessarily more eligible edited geometry. Neither loosen the topology gate nor interpret predicted supports as measurements. Next 09A.13: evidence-only connected-subset search and action-aware acquisition, compare against unchanged batch gate, explicitly preserve component/foreground witnesses, cap search, score both signs, protect controls and exact rollback. Size/depth/chisel estimation remains a proposal mechanism pending source support.
 
## Reproduce the public tool
The private trial cannot be rerun from public aggregates alone. Public tool accepts the existing calibrated packet and stroke schema; trusted observations must be provided, not derived from RGB or candidate render. No changes to candidate input. Example:
 
```sh
python kit/brush_certify_cli.py plan CASE initial.json --policy certify_no_ghost
# Supply four exact calibrated source replies (kind/version/samples).
python kit/brush_certify_cli.py follow CASE initial.json prefix.json follow.json
# Supply all 16 replies, preserving the first four.
python kit/brush_certify_cli.py review CASE initial.json replies.json out --followup follow.json --prefix prefix.json
```
 
Output: verified.npy (original gate result), review.json (receipt, ledger, compatibility and journal), ghost_layers.npz (six separate diagnostic Boolean layers). The ghost union is not a combined proposed mesh. Supported cell counts are potential authority, not commit guarantees; conflict flag blocks authority. `certify` is the weighted ablation; `certify_no_ghost` is the simpler experimental CLI default. No real-camera performance or autonomous AI claim.
 
[Aggregate measurements](../../results/round2/09a12/measurements.json) · [Public summary](../../results/round2/09a12/summary.html).
