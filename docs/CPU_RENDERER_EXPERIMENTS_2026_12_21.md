# CPU3D lighting and matrix-renderer research — session checkpoint

**21 December 2026 · Completed experimental checkpoint, not production.**

The stable CPU3D Hybrid v1.0 skill remains frozen: named parts first, local carving where useful, independent module assembly, actual GLB export and clean original Studio CPU raster preview. The separate CPU3D engine, model geometry, evidence gates and production defaults were not changed.

Following steveonw's suggestions, the session explored sparse one-bounce indirect-light rays inspired by CPU LiDAR sampling (no integration of LiDAR code), deterministic digit-driven rotating golden/pi/e sampling, +1/-2 counter feedback, turn frequency, cached Gaussian irradiance reconstruction, adaptive 1/2/4/8-ray prefixes, opportunistic CPU scheduling, and native matrix/tiled raster parallelism. The team stopped after the eight-worker scaling test; this is a preserved research branch of work rather than a new skill release.

| Completed benchmark | Result |
| --- | --- |
| Static fractional-pi counter drift and fixed 1.25x turn | 1.758% and 1.714% indirect-light normalized error at seeds 198 and 731 (384 cumulative samples, finite 512-ray reference). |
| Adaptive ray budget | 5.385 actual rays per active anchor on average; 32.69% fewer moving-frame probe rays vs fixed eight. Four approximate combined-light checkpoint errors under 1%. |
| Opportunistic prefetch | Only ~0.65% faster, with 1,458,877 discarded speculative rays. Not adopted. |
| Four-worker SIMD/tiled raster and native G-buffer | Original 0.600745 s/frame to optimized 0.399214 s/frame; same 48 tone-mapped images. |
| Fresh optimized worker scaling | 4 workers: 0.386245 s/frame, 2.59 FPS; 8 workers: 0.220345 s/frame, 4.54 FPS. 42.95% less time, 1.753x throughput, every RGB8 pixel identical across all 48 frames. |

Static bar with test walls, 622,388 triangles, 640x400, 48-frame moving camera, fixed lights, 16 eight-ray warmup passes. CPU only. Timings exclude setup, warmup, first-frame average, disk output, encoding and reference calculations. No full path tracing, validated dynamic cache, universal speed claim or renderer release.

## Handoff and replay

- [Complete engine research history, decisions and reproduction instructions](https://github.com/steveonw/cpu3d-phyon/blob/faafef63165a4772b8c9508f01628afe477f5138/docs/CPU_RENDERER_EXPERIMENTS_2026_12_21.md).
- [Source and measurement snapshot (86 files, text-encoded ZIP)](https://github.com/steveonw/cpu3d-phyon/blob/faafef63165a4772b8c9508f01628afe477f5138/research/renderer-2026-12-21/source-and-results.zip.b64).
- [Raw four/eight-worker results](https://github.com/steveonw/cpu3d-phyon/blob/faafef63165a4772b8c9508f01628afe477f5138/research/renderer-2026-12-21/eight-worker-matrix-results.json).

The original private GLB and rendered images/videos are not in the public archive. The exact tested source and historical measurements are preserved. A new chat should start by reading the linked engine note and ask the creator before any next research direction, promotion, or skill change. **Keep the stable production renderer and skill intact, and do not restart the prior perfection-gate cycle.**
