# CPU3D H.6 — Handoff and private evidence index

**Completed 2026-12-19 (EST). Next: H.7 — surface relief fusion.**

Read the [one-page H.6 handoff PDF](cpu3d-h6-handoff.pdf) and the H.6 experiment summary in this repository first.

## Resume state

- H.6 registration fits protected head and feet, independently checks a body stripe, and only then considers local repair. It does not provide measured depth or calibrated cameras.
- Six controlled routing decisions matched intent. The camera-only case improved local fit from 65.68% to 99.90% without changing geometry. The raw nominal-camera brush incorrectly moved 2,128 vertices.
- In the artificial mixed camera/damage case, four known-camera validation views scored 89.32% for the damaged source, 88.51% for the raw brush, and 90.80% for H.6. Maximum point error increased despite improved average error; the candidate is partial recovery, not an exact repair.
- All five original generated reference fits were withheld. The original Rook remains unchanged. No physical measurements or new generated-art holdout were acquired.
- Verification at H.6 completion: 1,488 kit tests and all four renderer CI jobs passed; 120 archive entries verified; the 24 focused tests and one exact camera replay passed from the extracted archive.

## Look up these exact filenames in the owner's ChatGPT Library

The full evidence is **private in the owner's Library**. Search by filename (including extension). A new assistant session should obtain the files through the authorized Library connection or ask the owner to attach them. This repository does not grant access to those files.

| Exact Library filename | What to use it for |
| --- | --- |
| `cpu3d-h6-handoff.pdf` | One-page restart sheet and H.7 direction; public copy also in this folder. |
| `cpu3d-h6-evidence.zip` | Complete reproducible private evidence: frozen source and reference images, cameras, controlled fit packets and truth, first-pass and final diagnostics, code, candidate GLBs, results, logs, and SHA256SUMS. Unpack and verify checksums before using. |
| `Rook-H6-findings.md` | Detailed methods, limitations, numeric findings, replay commands and publication links. |
| `Rook-H6-reference-alignment.png` | Five original-reference comparisons, nominal/proposed camera and residual overlays. |
| `Rook-H6-controlled-comparison.png` | Controlled validation comparison across original, raw and registered brush arms. |
| `Rook-H6-controlled-turntable.mp4` | Matched clay-shaded rotating inspection with residuals. |
| `Rook-H6-controlled-repair-review.glb` | Partial repair of the artificially damaged C03 case only; NOT an improved replacement for original Rook. |

## H.7 starting task

Use the H.6 archive to establish a fixed scaffold and protected anchors, then make independently cached per-view image-derived relief hypotheses with camera, crop, scale, light/algorithm, confidence, and provenance. Fuse only compatible hypotheses. Compare unchanged scaffold, H.6 and relief-fused proposals under matched budgets and fresh heldout renders. Inspect clay geometry and negative-space gaps. Do not interpret inferred relief as independent metric depth; preserve the original model unless a meaningful improvement survives the checks.

## Companion repositories

- [Kit H.6](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model/blob/main/docs/STEP_H6.md)
- [CPU3D H.6](https://github.com/steveonw/cpu3d-phyon/blob/main/docs/HYBRID_H6.md)
- [Completed H.6 renderer CI](https://github.com/steveonw/cpu3d-phyon/actions/runs/50474611528)

Public handoff only: no private reference art, private GLBs, private archive, account IDs, or private download links are committed.
