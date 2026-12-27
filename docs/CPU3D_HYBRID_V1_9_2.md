# CPU3D Hybrid v1.9.2 — Production skill pointer

2026-12-26. The approved production release lives in [cpu3d-ai-skill-and-workflow](https://github.com/steveonw/cpu3d-ai-skill-and-workflow/tree/880afb2524123dbca3eae907fe5db36daafc98e9). [Release notes and experiments](https://github.com/steveonw/cpu3d-ai-skill-and-workflow/blob/main/docs/CPU3D_HYBRID_V1_9_2.md).

Claude's photo-check patch combines real-size checks, named-part camera landmarks, a locked perspective camera, and side-by-side manual lettering reads. Up to four rough alignment runs, stop sooner when adequate; at most two detailed repair passes. Human use is optional, not a numeric anatomy gate. All four construction methods and the original Studio CPU rasterizer remain unchanged.

Original Studio smoke, four-method smoke, hard-surface smoke and photo-check smoke passed. In an artistic character test, landmark RMS fell from 12.4 to 5.4 px after local repairs and initial camera refitting; the final camera remained locked. This is not independent measured accuracy or a controlled version-to-version comparison. No art or model assets are published.

This is a documentation update only. Historical kit, research baselines, and evidence-led gates are unchanged.
