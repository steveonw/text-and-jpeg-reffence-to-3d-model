"""Join the two intact signed carves, then export a master and a lighter static mesh."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import igl
import manifold3d as mf
import numpy as np
import pymeshlab as ml
import trimesh
from scipy.spatial import cKDTree

from r2_audit import topology
from render import read_archive


def largest(solid):
    if solid.status() != mf.Error.NoError or solid.is_empty():
        raise ValueError(f"Invalid solid: {solid.status()}")
    return max(solid.decompose(), key=lambda s: s.volume())


def part(path):
    with np.load(path) as d:
        v = np.ascontiguousarray(d["V"],"f8")
        f = np.ascontiguousarray(d["F"][:,[0,2,1]],"u8")
    return largest(mf.Manifold(mf.Mesh64(v, f)))


def join(body, head):
    # Cut the original solids instead of trying to cap the already open seams
    # of r2_final. Keep a 0.010 unit overlap in the collar.
    base = body.trim_by_plane((0,-1,0), -.852)
    top = head.trim_by_plane((0,1,0), .842)
    shell = largest(base+top).simplify(.000002)
    data = largest(shell).to_mesh64()
    v = data.vert_properties[:,:3].astype("f4").astype(float)
    f = data.tri_verts.astype("i8")
    # A pinched contact can leave tiny disjoint islands at float precision.
    n, labels = igl.facet_components(f)
    if n > 1:
        keep = f[labels==np.argmax(np.bincount(labels))]
        used, local = np.unique(keep.ravel(),return_inverse=True)
        v, f = v[used], local.reshape(-1,3)
    return v, f


def simplify(v, f, target):
    # Protect original faces near any self-intersections introduced by a
    # collapse. Retry from the master, never from a damaged reduction.
    allowed = np.ones(len(f),bool)
    for attempt in range(4):
        meshes = ml.MeshSet()
        meshes.add_mesh(ml.Mesh(v, f.astype("i4"), f_scalar_array=allowed.astype(float)))
        if attempt:
            meshes.compute_selection_by_condition_per_face(condselect="fq > 0.5")
            if meshes.current_mesh().selected_face_number()!=int(allowed.sum()):
                raise ValueError("Unexpected simplification selection")
        target_selected = target - int((~allowed).sum())
        if target_selected <= 0:
            raise ValueError("Too few triangles for the protected regions")
        meshes.meshing_decimation_quadric_edge_collapse(targetfacenum=target_selected,
                preservenormal=True, preservetopology=True, optimalplacement=True,
                qualitythr=.4, selected=bool(attempt))
        model = meshes.current_mesh()
        small = model.vertex_matrix().astype("f4").astype(float)
        faces = model.face_matrix().astype("i8")
        bad = conflicts(small,faces)
        print("Reduction",attempt+1,len(faces),"triangles,",len(bad),"intersecting faces",flush=True)
        if not len(bad):
            return small,faces
        loc = small[faces[bad]].reshape(-1,3)
        allowed &= cKDTree(loc).query(v[f].mean(axis=1))[0] > .003*(attempt+1)
    raise ValueError("Could not obtain a clean reduction")


def appearance(points, source):
    # Interpolate the original painted surface. No scoring images are used.
    with np.load(source) as data:
        v, f, c = data["V"].astype(float), data["F"].astype("i8"), data["C"]
    _, ids, near = igl.point_mesh_squared_distance(points, v, f)
    a,b,d = v[f[ids]].transpose(1,0,2)
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = igl.barycentric_coordinates(near,a,b,d)
    weights[~np.isfinite(weights).all(1)] = [1.,0.,0.]
    return np.clip(np.einsum("ij,ijk->ik",weights,c[f[ids]]),0,1).astype("f4")


def conflicts(v, f):
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(v, f.astype("i4")))
    ms.compute_selection_by_self_intersections_per_face()
    return np.flatnonzero(ms.current_mesh().face_selection_array())


def store(dest, name, geometry, source):
    v,f = geometry
    checks = topology(v,f)
    checks["self_intersecting_faces"] = len(conflicts(v,f))
    print(name, checks, flush=True)
    errors = ("open_edges","nonmanifold_edges","winding_conflicts","split_fans",
              "degenerate_faces","duplicate_positions","self_intersecting_faces")
    if any(checks[k] for k in errors) or checks["components"]!=1 or checks["oriented_volume"]<=0:
        raise ValueError(f"Invalid output mesh {name}")
    c = appearance(v,source)
    np.savez(dest/(name+".npz"),V=v.astype("f4"),F=f[:,[0,2,1]].astype("i4"),C=c)
    obj, glb = [dest/("kai-"+name+suffix) for suffix in (".obj.gz",".glb")]
    with gzip.GzipFile(obj, "wb", compresslevel=5, mtime=0) as stream:
        np.savetxt(stream, np.column_stack([v,c]), fmt="v %.9f %.9f %.9f %.7f %.7f %.7f")
        np.savetxt(stream,f+1,fmt="f %d %d %d")
    # glTF COLOR_0 expects linear values, whereas the kit OBJ uses sRGB.
    lin = np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    colors = np.rint(255*lin).astype("u1")
    tri = trimesh.Trimesh(v,f,vertex_colors=colors,process=False)
    tri.export(glb, include_normals=True)
    again = trimesh.load(glb, force="mesh", process=False)
    np.testing.assert_array_equal(again.vertices, v)
    np.testing.assert_array_equal(again.faces, f)
    np.testing.assert_array_equal(again.visual.vertex_colors[:,:3],colors)
    ov,of,oc = read_archive(obj)
    np.testing.assert_allclose(ov,v,atol=5.1e-10,rtol=0)
    np.testing.assert_array_equal(of,f)
    np.testing.assert_allclose(oc,c,atol=5.1e-8,rtol=0)
    checks["files"] = {p.name:dict(bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest())
                       for p in (glb,obj)}
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    root = ap.parse_args().folder
    if any((root/name).exists() for name in ["sealed.npz","compact.npz","exports.json",
            "kai-sealed.obj.gz","kai-compact.obj.gz","kai-sealed.glb","kai-compact.glb"]):
        ap.error("Preserve previously exported files. Use a fresh trial folder.")
    start = time.perf_counter()
    source = root/"signed-zero.npz"
    master = join(part(root/"body-signed-zero.npz"),part(root/"head-signed-zero.npz"))
    joined = time.perf_counter()
    checks = {"sealed":store(root,"sealed",master,source)}
    start_reduce = time.perf_counter()
    small = simplify(*master,50000)
    reduced = time.perf_counter()
    checks["compact"] = store(root,"compact",small,source)
    checks["timing_seconds"] = dict(join=joined-start, simplify=reduced-start_reduce,
                                    total=time.perf_counter()-start)
    (root/"exports.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__ == "__main__":
    main()
