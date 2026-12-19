# NS.21 - Read-only discovery of paired opening rims

19 December 2026. Synthetic fixtures only.

## Results

50 synthetic cases; 20 read-only paired-rim candidates (14 background-supported, 6 appearance-only). 14 of 24 intended pairs recovered exactly; 10 withheld/missed under unavailable, cropped, low-resolution or low-contrast observations. Four paint/shadow candidates and two shared-false mask candidates are not repairs. No previews or authorizations. Six identical-input groups (2, 3 and 2 members per replica) returned identical results. All 1,112 kit tests passed (38 new), frozen score replay exact. Maximum source 547,596 triangles. Every emitted rim matched its cue pixels exactly on these aligned synthetic plates. No target range, shape completion or source edit.

## Method and limits

Supply a pinned indexed source, a right-handed calibrated local orthographic frame, viewport and three uint8 images: upper BG/FG/UNKNOWN mask, horizontally mirrored native lower BG/FG/UNKNOWN mask, and upper grayscale. Opposite cameras count as one direction. Use full-scene projected triangle bounds to raster pixel-center first and last source triangle IDs without depth cropping. Separate enclosed paired background discrepancies from foreground grayscale priority cues (relative darkness only). The fixed 8-connected component, halo, sampling and coverage gates withhold conflicts, unavailable pixels, viewport/silhouette contacts and undersampled cues. Select visible source face sets by cue support, require at least 4 samples per face, 85% face support and 95% cue/rim IoU. Both source patches must pass the NS.12 disk test, have unique reverse-wound matched convex rims, separated heights, complete derived incident normal scope clear of protected faces, and NS.13 full-scene swept-prism clearance. Only records with paired_rim_candidate status contain geometry candidates; kind describes the cue even when unresolved. They are only hypotheses. Never synthesize a floor or claim darkness implies depth.

Analytic orthographic target silhouettes use independent polygon crossing, with scripted grayscale (not light inference). Source IDs are randomized by fixture; the anonymous packets do not contain truth face IDs. Freeze public inputs and hidden labels, then predictions; only then score. Identical dark pocket, painted patch and shadow plates cannot be distinguished. An unchanged source and hidden cavity share plates. Coherently false opposite masks likewise match a real opening. Two dense fixtures (122,496 and 547,596 faces) use a local calibrated crop, not a scan of the entire object at equal resolution. Real segmentation, nonaxial views, nonconvex or unmatched rims, perspective, realistic shadows and arbitrary occlusion are outside this prototype. No physical evidence or apply command.

## Reproduce

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_negative_space_ns21.py'
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns21_trial --out /tmp/ns21-fresh --seed 2103026 --count 2
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=kit python -m negative_space_ns21_trial --out /tmp/ns21-fresh --rescore --expected-pins /path/to/external-pins.json

CLI: negative_space_ns21_cli.py inspect / verify, external source/packet/receipt pins. [Synthetic measurements](../../results/round2/ns21/measurements.json).

Proposed NS.22: feed discovered rim candidates into the separate NS.20 hypothesis/range gate with independently simulated observations; distinguish true openings, blind pockets, paint/shadow and shared-mask errors before considering any preview.
