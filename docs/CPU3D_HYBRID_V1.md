# CPU3D Hybrid v1.0 — stable production workflow

2026-12-19 | Production workflow frozen; research remains opt-in.
2026-12-21 | Reference-first production clarification; tools and renderer unchanged.

## Decision

The target is attractive, usable, editable static 3D objects, characters and scenes on an ordinary CPU. The production path is parts-first construction with local carving only where geometry needs it. Do not spend routine model runs repeatedly chasing research acceptance thresholds.

1. Before constructing any new artistic asset or scene, obtain and inspect at least one relevant reference picture: supplied art first, otherwise one generated concept or a suitable existing visual reference when permitted. If none can be obtained, request a picture and defer the new build. For a scene, one overview can guide all modules; add views only for consequential ambiguities. Keep the accepted anchor unchanged and reuse it for revisions or rerenders. Technical smoke-test fixtures do not require an image. Synthetic views are artistic guidance, not metric geometry.
2. Plan named modules, silhouette, proportions, interfaces and negative space in one coordinate system.
3. Build actual parts: profiles, lofts, sweeps, solid shapes, shells, repeated assemblies and surface detail.
4. Treat a difficult carve as its own fitted component: e.g. eye-socket mask, garment insert, animal muzzle, recessed vent. Preserve the stock/source and unchanged modules. Do not default to carving the whole subject.
5. Assemble independent assets with explicit transforms and retain originals. Deliver named GLB meshes, optionally a Blender authoring file, and clean actual-export previews and turntables.
6. Reopen, check valid finite geometry and compare the actual-export preview against the accepted reference for composition, proportions, pose and recognizable details. Inspect important contact and clearance from useful angles: for example, hands holding cards, arms clearing a table, hands above piano keys rather than through them, and the black/white key pattern. Make at most one bounded correction pass unless a real blocking error requires resolution. Preserve the last valid version. Report known limits and deliver instead of reopening research indefinitely.

## Implementation

The portable utilities in [kit/hybrid_v1](../kit/hybrid_v1/) are the reuse layer, not an automatic prompt-to-geometry generator. An operator still constructs geometry appropriate to the reference.

- parts.py — real named mesh modules, loft/ring construction, sweeps, ellipsoids, vertex colors and static GLB export.
- carve.py — padded positive-inside local stock, negative cutters, VTK Flying Edges extraction and basic edge/sample diagnostics.
- preview.py / native.py / raster.cpp — static indexed triangle GLB readback, scene transforms, vertex-sampled color and original Studio C++ raster, plus clean PNGs and FFmpeg orbit.
- smoke.py — original small parts-and-carve fixture, export, actual readback, four views and encoded orbit.

The included raster.cpp is the pre-experimental Studio raster (SHA-256 e237c2c0ddc755ed1d596df3468f259b0eb21ee0b7ca0af6abc99dbdc490dcd5). It is not the separate CPU3D Python engine runtime. It has not been modified for this freeze. Optional shaded mode is simple deterministic directional light, not a physically-based renderer. Blender studio appearance rendering is optional and separately labeled. A previous matched bar comparison found identical original/experimental native raster outputs; the sandy appearance arose in the separate studio-lighting render. Do not infer geometry quality from render sampling noise.

## Practical trials

These are previous operator-authored geometry examples, not automated inference benchmark runs. Private input images and output meshes are intentionally not published. Triangle counts refer to exported/read-back static meshes; the frozen preview read the three scene/ship files again without changing the original bytes.

| Case | Export evidence | Hybrid lesson |
|---|---:|---|
| Human character | 734,326 triangles; 158 mesh pieces | Fitted difficult facial/garment modules alongside constructed parts |
| Open bar with bartender | 622,380 triangles; 945 meshes | Independent actor and environment merged without geometry loss |
| Industrial starship | 377,424 triangles; 62 modules | Repeated hull systems plus locally carved vent modules |
| Forest clearing | 657,242 triangles; 33 modules | Constructed landscape/animals, two unique carved facial shapes reused where appropriate |
| Portable smoke fixture | 55,528 triangles; 4 modules | Real assembled GLB, carved sockets, readback and MP4 |

The preview adapter’s smoke check and readback of the bar, ship and forest passed. This does not certify rigging, printing, watertight scene unions, exact physical accuracy or independent withheld-view consistency. Overlapping solids and open plant/surface meshes are intentional where suitable. The preview is static and opaque; vertex-sampled images do not reproduce all texture detail. The prior H/NS experiments and unchanged historical thresholds remain available for explicit measurement-oriented work. A failed required research gate retains the original as the recommendation; an artistic alternate must be labeled. This release is not a new H/NS accuracy milestone or full engine regression rerun.

## Scope

Use the stable workflow for more production models and scene composition before reconsidering major algorithm changes. New experiments must be isolated from stable defaults until they demonstrate a practical benefit. The public code and docs are generic; no private concept artwork or authored scene meshes are included.

Related engine: https://github.com/steveonw/cpu3d-phyon
