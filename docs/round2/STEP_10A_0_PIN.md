# Step 10A.0 — renderer pin compatibility follow-up

18 December 2026. The local maintenance run verified 192/290 archived views but could not retrieve the large calibrated model. [GitHub Actions run 50250400664](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model/actions/runs/50250400664) checked out the complete public kit at workflow commit `1ebe56658a4824f3b9a00092d9856c4421dff8a4` and the exact renderer candidate `8f327ecf19c47a3672a51563b19d1a5c681c5651`. Both jobs passed the pinned source-input Git blob checks and rendered every archived view.

| Public archived case | OpenMP 1 | OpenMP 8 |
|---|---:|---:|
| Round 1 | 82/82 | 82/82 |
| Round 2 image-only | 98/98 | 98/98 |
| Round 2 calibrated | 98/98 | 98/98 |
| Mug | 12/12 | 12/12 |
| Total | 290/290 | 290/290 |

All saved RGBA+depth hashes matched exactly; each mask, foreground coverage and finite-depth check passed. The workflow separately installed the exact candidate GitHub archive (cpu3d-phyon 0.8.5), verified the package's native worker count and confirmed its kit renderer entry point. This is a frozen reference compatibility test, not a fresh Node rendering or camera matrix comparison, and does not establish new performance measurements or private character deformation quality.

**Decision:** advance `requirements-render.txt` from `dac133ff3d441ddcc42c6b0c0632ef7d42eccf0c` to `8f327ecf19c47a3672a51563b19d1a5c681c5651` only after both jobs succeeded. Existing old commit remains available for rollback. The workflow has only read access to repository contents; promotion is a separate commit. No source mesh or private asset changed. The renderer's [four configuration maintenance CI](https://github.com/steveonw/cpu3d-phyon/actions/runs/50249829425) also passed at this candidate. Next: 10A.1 joint deformation stabilization.
