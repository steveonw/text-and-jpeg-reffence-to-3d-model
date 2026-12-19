# NS.3 — Evidence-bounded scale brush

18 December 2026 | Independent reconstruction research track after NS.2. The
renderer pin, production assets, reconstruction defaults and 10A.1 deformation
queue remain unchanged.

## Question

Can the winning local negative-space hypothesis be turned into a bounded,
reversible brush without damaging correct material? Does a second direction
protect against incorrect source masks? Does a generic held-out view catch a
bad cut, or do we need to examine the opening from a more relevant angle?

## Implementation

In the registered NS.2 discrete slab (36×16×36; 44×44 masks) the brush scales
are 3, 6, 9 and 10.5 world cells around the supplied opening center. Scope is
the local body, not the external handle. A stroke can remove at most 192 cells,
the cumulative bound is 2,048 cells and there are at most 24 stroke attempts.
Within each increasing scale, cells are sorted radially, shallow-first for
equal radius, then by stable index. A stroke is atomic; no unrecorded change.
The prior is copied. Every transaction binds the evidence signature, base and
result grid hashes, exact cell IDs, stroke order, decisions and preview-only
cells. Replay recomputes the complete authorization and stroke sequence;
rollback refuses a changed result and restores the original bytes.

The candidate generator uses the unchanged NS.2 694-hypothesis class search.
A fixed winning class can try four additional taper, slope, asymmetric-rim
and combined modifications; a new shape needs both an absolute and relative
training score improvement over its straight counterpart. Unknown classes
are never promoted. The alternative bank is small and not a free-form fitter.

Five matched brush policies operate on the same prior, mask views, radius,
stroke budget and train-side safety checks:

- No-edit: untouched prior.
- Hypothesis: all cells targeted by the accepted shape, even without direct
  mask-ray evidence. This is a risky comparison arm, not approved authority.
- Direct-one: at least one available trusted background ray through the cell,
  regardless of class. Never uses RGB resemblance as empty.
- Direct-two: at least two distinct line directions; exact opposing cameras
  count as one direction. This guards against a single corrupted view, not
  common-mode source failure.
- Guided-one: intersection of the winning shape and direct-one evidence.

All edit arms reject a stroke that loses any new training foreground pixel,
increases the number of 6-connected solid components, exceeds scope, or
creates a body-spanning empty component without a connected witnessed path
inside that component. Two-direction path claims require two-direction
witnessed cells. Preview-only inferred cells are explicitly recorded.
No image or shadow alone certifies their removal. This is a local discrete
connectivity check, not a manifold or continuous mesh certificate.

Ordinary held-out masks can only veto the whole frozen candidate: no available
ray through a changed cell, or a newly lost foreground pixel. They do not
grant authority, rescore the shape or split a rejected transaction. A mask
that still contains foreground somewhere on a ray does not establish whether
the front part of that ray was incorrectly removed.

## Fresh trials

Two new 34-case batches (68 total) from disjoint seeds. 58 have accurate
available train masks (including hidden/ambiguous and unavailable controls);
8 substitute wrong training photos/masks for a solid painted patch (one
bad top view or coherently wrong multiview acquisition; some have missing or
side-only holdout); 2 deliberately inconsistent holdouts do not participate
in geometry accuracy denominators. Includes 10 newly tapered, sloped and
asymmetric examples; varied calibrated illumination rigs, colors and mild
noise. No real photographs or Kai. Training uses near-axial bottom in addition
to top and side/oblique where available. Public-only deterministic fitter
received only anonymous packets. All 340 policy transactions were frozen
before private scoring. Development run used an earlier path guard, is not
counted and is retained as historical evidence.

### Ordinary holdout results

Counts are cells, not percentages of visual similarity. Target among the
58 accurate-mask fixtures: 31,007 removed cells. Missing cells stay unresolved.

| Policy | Correctly removed, accurate masks | Wrongly removed, accurate masks | Wrongly removed, corrupted masks |
|---|---:|---:|---:|
| No-edit | 0 | 0 | 0 |
| Hypothesis | 11,240 | 384 | 3,280 |
| Direct-one | 9,727 | 0 | 3,936 |
| Direct-two | 7,097 | 0 | 2,188 |
| Guided-one | 7,476 | 0 | 3,280 |

The one-direction direct arm captures 2,251 more intended cells than the
guided intersection, even when the class guess abstains. Two directions
sacrifice 2,630 valid cells vs one, but reject both single-corrupt-view
cases entirely. Coherent bad training masks still mislead both direct arms.
Ordinary holdout rolled back 2 unavailable-acquisition cases per edit arm,
but **none** of the remaining incorrect cuts by foreground loss. A generic
held-out silhouette can miss even an incorrect through-path; two-direction
left 4 corrupt cases with false paths and one-direction left 6.

On the 10 new-shape fixtures the ungated straight winner would remove
1,146 valid and 322 wrong cells, versus 1,086 valid and 230 wrong cells
with the refined variant bank. Only one tapered modification won; none of
the 10 were exactly recovered, and 60 fewer intended cells were proposed.
This is not evidence that arbitrary free-form shapes have been solved.

### Extra acquisition audit

After freeze (and before opening final keys for scoring), the separate audit
protocol requested two fixed additional near-axis views of every case.
These are simulated calibrated accurate masks of the private fixture, not
another AI or independently captured real photos. No new RGB, no refit and
no promotion of previously vetoed transactions. Two arms: (1) veto if extra
silhouette loses foreground, (2) stricter whole-transaction veto unless every
candidate cell is also explicitly witnessed as empty by the extra review rays.

| Policy | Correct removal after extra mask veto, accurate masks | Wrong removal, accurate masks | Wrong removal, corrupted masks |
|---|---:|---:|---:|
| Hypothesis | 11,240 | 384 | 0 |
| Direct-one | 9,727 | 0 | 656 |
| Direct-two | 7,097 | 0 | 0 |
| Guided-one | 7,476 | 0 | 0 |

Near-axis review vetoed 4 wrong transactions in each edit arm. The two
single-view corrupted partial cuts in the direct-one arm survived because
they remained occluded in the new masks, although the final geometry was
wrong (304 and 352 cells). Direct-two had zero false removals on this finite
test set after the added accurate review, not a guarantee for bad registration
or incorrect independent review. The strict entire-transaction rule vetoed
**all** nonzero surviving transactions, including all valid removals. Requiring
new-ray evidence per transaction without splitting/renewal is too conservative.

Across the 58 clean cases direct-one recovers 31.37% of intended removals,
direct-two 22.89%. All ten true through paths in informative clean cases were
reconstructed by both direct arms. Shallow and blind recess cells generally
remain invisible to background rays; cast shadows still inform hypotheses,
not edit authority. All 14 cases in four identical-observation groups generated
identical substantive frozen transactions and no edits. All 340 base/edited
transaction rollbacks were byte-exact. No production model was edited.

## Reproduce

```sh
python -m pip install numpy scipy pillow
python -m unittest discover -s tests -p 'test_negative_space_ns3*.py' -v
python kit/negative_space_ns3_trial.py generate --out out/ns3-example --seed 33411
python kit/negative_space_ns3_trial.py fit --public out/ns3-example/public --out out/ns3-pred
# Independently record FREEZE_SHA256 before opening the private key.
python kit/negative_space_ns3_trial.py score --public out/ns3-example/public --private out/ns3-example/private --pred out/ns3-pred --receipt RECORD_SHA --out out/ns3-score
python kit/negative_space_ns3_review.py acquire --public out/ns3-example/public --private out/ns3-example/private --pred out/ns3-pred --receipt RECORD_SHA --out out/ns3-extra
python kit/negative_space_ns3_review.py review --public out/ns3-example/public --private out/ns3-example/private --pred out/ns3-pred --receipt RECORD_SHA --score out/ns3-score --acq out/ns3-extra --out out/ns3-review
python kit/negative_space_ns3_trial.py aggregate --score out/ns3-score --pred out/ns3-pred --out out/ns3-measurements.json
python kit/negative_space_ns3_review.py aggregate --score out/ns3-review --out out/ns3-acquisition.json
```

Both final packets, independent freeze receipts and review images, masks,
full private scores, source and replay logs are retained in Library. Only
anonymous aggregate numbers and synthetic fixture code are published.
The first batch's public-only repeat reproduced both prediction and receipt
bytes. All 509 tests in the full suite (including 28 brush tests) passed;
the three newly added extra-acquisition tests also passed separately (512
distinct tests across both checks).

## Next NS.4 gate

Use a fixed budget of acquisition requests, selected from unresolved proposed
cells and competing hypotheses, not from the hidden answer. Re-open a NEW
frozen transaction only after receiving a new independent registered view:
partition the brush into directly corroborated cells and still-hidden cells.
Do not salvage or promote an already rejected frozen transaction by using
held-out truth. Hold back another view for veto/scoring. For blind recesses
where silhouette rays cannot establish floor depth, investigate calibrated
surface-depth/range or multi-view correspondence evidence; shadows remain
provisional. Stress one bad source, common-mode bad sources, masked/missing
views and entirely unobservable depth. Compare against no-edit and NS.3
fixed-view controls with equal acquisition budgets. Retain rollback and
no-auto-production-edit policy.
