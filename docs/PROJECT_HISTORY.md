# CPU3D Hybrid — A Short Project History

*December 2026*

## From an experiment to a tool

CPU3D began with a question: could a general-purpose AI create and render useful, editable 3D models on an ordinary CPU, without relying on a dedicated 3D-generation neural network or GPU? The project drew on [alparn/cpu3d](https://github.com/alparn/cpu3d), the original JavaScript CPU renderer, and developed a Python implementation with a native C acceleration path, reproducible tests and a growing collection of rendering tools.

Development took place across three extended OpenAI ChatGPT sessions. The first two ran until their conversation context windows were exhausted. Repository documentation, test results and Markdown/PDF handoffs carried the work into subsequent sessions rather than starting again. The project creator, steveonw, directed the research, proposed experiments, evaluated visual results and decided which approaches to retain; AI assistants wrote and tested the code.

## A collaborative research process

The project also used OpenRouter to gather independent perspectives from five model families: Gemini, Claude, Grok, GPT and Muse. Their OpenRouter labels include Gemini Pro Latest, Claude Fable Latest, Grok Latest, GPT Astra Latest and Muse Wonder. The documented December 15 review supplied ideas about rasterization, clipping, scene identity, incremental rendering and workload profiling. These ideas were treated as hypotheses to test, not automatically accepted as facts. Claude also provided separate bug-fixing help, independent technical review and a second opinion on the skill. The development records include fixes for scene defaults, scale handling and clean test discovery. Comparing different assistants helped reveal weaknesses that a single conversation could overlook.

Early reconstruction experiments used a synthetic mug and an original character, Kai, to test silhouette carving, calibrated cameras, depth, color projection and localized refinement. The Reference-to-3D Studio skill provided another approach to compare against. Later negative-space and hybrid-repair experiments explored protected geometry, evidence consistency and reversible edits.

## The turning point: CPU3D Hybrid v1.0

The H.9 and H.10 gripper experiments demonstrated a fundamental limitation: generated reference images can disagree even when a proposed model looks convincing. Rather than repeatedly pursuing perfect reconstruction gates for every artistic model, the project creator proposed building recognizable parts first and treating difficult details as separately carved components, such as a facial mask, recessed vent or garment insert.

On December 19, 2026, this approach became the stable CPU3D Hybrid v1.0 workflow. Models are assembled from named, editable parts, selectively carved where useful, exported as real geometry and inspected with the clean original Studio CPU rasterizer. Strict evidence-led reconstruction remains available separately; an artistic interpretation is not a claim of measured accuracy.

Tests progressed to human characters, an open bar with a bartender, a detailed starship, forest environments with animals, vehicles and a continuous camera flythrough. In a later exploratory run, a 60-second forest camera tour was rendered at 720p in about 95 seconds with six CPU workers. These are practical demonstrations, not formal comparisons with other systems. The result is a reusable, human-directed, AI-assisted production workflow, not a fully autonomous neural 3D generator.

## December 25, 2026: Hybrid v1.1 and v1.2

The creator approved FastCut and continuous cross-section lofts as complementary construction methods alongside named parts and original local SDF carving in v1.1. The subsequent Fen character test found that whole-body references alone did not sufficiently describe anatomy and accessories. Local detail views and both 45-degree free-camera checks supported targeted changes to face, hands, boots and pouch; the constructor modules and original renderer remained unchanged. This became v1.2, an adaptive artistic workflow, not a calibrated reconstruction claim. The new [CPU3D AI Skill & Workflow repository](https://github.com/steveonw/cpu3d-ai-skill-and-workflow) is the canonical portable skill distribution; this repository retains the earlier modeling and evidence-led research. See [v1.2 notes](CPU3D_HYBRID_V1_2.md).

## Acknowledgments and records

Thanks to alparn for the original CPU3D renderer; steveonw for the research direction and creative decisions; and the three OpenAI sessions and OpenRouter and Claude reviewers for helping challenge assumptions, diagnose bugs and refine the approach.

- [Python renderer and research handoff](https://github.com/steveonw/cpu3d-phyon/blob/main/AI_HANDOFF.md)
- [Five-model OpenRouter review](https://github.com/steveonw/cpu3d-phyon/blob/main/docs/REVIEW.md)
- [Early reconstruction progress](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model/blob/main/docs/PROGRESS.md)
- [H.9 handoff](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model/blob/main/docs/H9_HANDOFF.md) and [H.10 findings](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model/blob/main/docs/STEP_H10.md)
- [Frozen Hybrid v1.0 workflow](https://github.com/steveonw/text-and-jpeg-reffence-to-3d-model/blob/main/docs/CPU3D_HYBRID_V1.md)
