# Four-method construction
Use per-module geometry choice, not a new global modeling pass. Always begin with an inspected visual anchor for artistic builds. Start with parts, loft continuous forms, use profile cuts where appropriate, and use full local SDF when shape truly requires it. Deliver a named real mesh, inspect the actual export, make one useful correction and stop. No new evidence thresholds.

## Parts and lofts
Import the helpers from kit/hybrid_v1 (add that directory to sys.path). Use parts.reset(), parts.grp(name), parts.add(p,f,color). Preserve the author-coordinate convention Z-up, -Y forward. The exporter handles Y-up once. Color is 0–255 sRGB.

    from loft import Sweep, Profile, build_loft
    import numpy as np
    import parts
    parts.reset()
    parts.grp("LOFT | continuous neck")
    sw=Sweep([(0,0,.1),(0,0,.7),(0,-.2,1.1)],[(.25,.22),(.20,.17),(.12,.10)])
    p,f,t,a=sw.skin(rows=48,angles=32)
    parts.add(p,f,[100,135,110],"loft")

Sweep uses PCHIP interpolation of centerline and two elliptical radii. The frame projects a preferred side vector onto each section; choose a side that stays away from the tangent, use a different frame or split a tricky twist; no guarantee against self-intersection or pinching. Use nonduplicate control points and positive radii. Sweep.sample() provides surface attachment positions; eval() provides center, radii, tangent and section basis. For non-elliptical horizontal sections, Profile(z,center_xy,radii_by_angle) and build_loft(profile,rows,n) create a capped single-star-shaped form; use strictly increasing z, positive radii and at least 3 angular samples. sections_from_meshes is a specialized convex-hull approximation of a bilateral fixture; it fills concavities and assumes symmetry about y=0. Avoid it for arbitrary asymmetric geometry or multiple disconnected cross sections. Hand-author sections or split modules instead.

## FastCut: true local profile geometry
Define coordinates (x,z), thickness along author y; bottom < all pocket levels < top. Cuts are ordered deepest first, with None meaning a through-hole. One layer is a list of polygons plus floor; use simple valid polygons with at least three distinct vertices. Do not repeat their closing vertex. Avoid zero-width/tangent or self-touching features.

    from fastcut import layered_profiles, rectangle
    outer=rectangle(-.25,.25,-.20,.20)
    hole=rectangle(-.16,-.06,-.08,.08)
    groove=rectangle(.05,.17,-.03,.03)
    p,f=layered_profiles(outer,[([hole],None),([groove],.015)],-.04,.04)
    parts.grp("FASTCUT | vent and groove")
    parts.add(p+[0,-.20,1],f,[145,153,147],"profile")

Layered profiles require libgeos_c.so.1 exposing GEOSConstrainedDelaunayTriangulation (GEOS >= 3.10); if missing, use the original carver or ordinary geometry, not an invented result. FastCut row_shell(z,widths,field,nx) builds a closed volume for paired single-valued front/back surfaces (NumPy only); field(x,z) returns front_y, back_y, unused third value. Maintain back > front across the support, positive widths and ordered stations. It cannot handle hidden overhangs or arbitrarily undercut cavities. Cuts with real 3D complexity belong in carve.py. Check closure and winding before any intentional flat-render vertex split; inspect hole depth and sharp edges.

Repeated scales: cut one normalized template, then instance or copy into named groups. For a curved carrier, subdivide edges consistently (shared midpoint per indexed edge, split each triangle into four); avoid large triangles bridging a curved skin. Use each vertex's local longitudinal and lateral coordinates to sample Sweep.eval at the corresponding t and angular offset. Compute elliptical surface p=c+u*rx*cos(a)+v*ry*sin(a); normal=unit(u*cos(a)/rx+v*sin(a)/ry); offset each vertex by its signed template thickness along this normal. Place the base just under the surface and recompute normals via parts.add. Avoid cap clipping/foldovers, let neighboring plates overlap intentionally when appropriate. No automated whole-body UV unwrap or arbitrary Boolean union is supplied.

## Local SDF precision
Keep original carve.py for padded 3D stock and actual subtractive cutters. Use small regions for cost and resolution; preserve the original helper. Read the [v1.0 workflow](../../docs/CPU3D_HYBRID_V1.md) for positive-inside field convention. Do not turn an actual cavity into a painted mark. When independently measured reconstruction is requested, route to the legacy evidence protocol rather than treating a convincing artistic part as measured geometry.

## Validation and limits
Run smoke_four_methods.py with NumPy, SciPy, VTK, GEOS, Pillow and C++17 compiler for a small fixture using both loft variants, FastCut profiles and rows, parts and original carve. The fixture checks topology, source preservation and actual GLB reread/preview; it is not an artistic benchmark. Use original preview.py for hero/turntable. Intentional open membranes/sheets and overlapping modules are acceptable for visual models; no rigging, watertight global union, printability or metric claim unless demonstrated separately. Timing of already-authored procedural code is not end-to-end prompt-to-model authoring.
