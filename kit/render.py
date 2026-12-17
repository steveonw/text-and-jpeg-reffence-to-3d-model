"""Select the renderer for the kit. Python is the default. Node is an optional reference."""
import argparse
import gzip
import json
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {"round1": "kai_render.mjs", "round2": "r2_render.mjs", "mug": "gt.mjs"}


def renderer_options(parser):
    parser.add_argument("--renderer", choices=("node", "python"), default="python")
    parser.add_argument("--buffers", action="store_true",
                        help="Also save depth, masks and camera matrices with the Python renderer")


def engine_module():
    # Prefer the installed package. Keep the explicit source override and
    # sibling checkout for developers working on both repositories.
    source = os.environ.get("CPU3D_PYTHON")
    if source is None:
        try:
            from cpu3d import kit_render
            return kit_render
        except ModuleNotFoundError as exc:
            if exc.name != "cpu3d":
                raise
        source = ROOT.parent/"cpu3d-phyon"
    folder = Path(source).resolve()
    if not (folder/"kit_render.py").is_file():
        raise SystemExit("Install requirements-render.txt or set CPU3D_PYTHON to the renderer checkout.")
    sys.path.insert(0, str(folder))
    try:
        import kit_render
        return kit_render
    finally:
        sys.path.pop(0)


def _python_engine():
    return engine_module().render_kit


def run(mode, options, *args, arrays=None):
    if options.renderer == "node":
        if options.buffers:
            raise SystemExit("--buffers requires the Python renderer")
        if mode == "round2" and Path(args[0]).is_file():
            job = json.loads(Path(args[0]).read_bytes())
            if job.get("unlit") or job.get("depth_png") or any("calibration" in shot for shot in job["shots"]):
                raise SystemExit("Orthographic and unlit jobs require the Python renderer")
        subprocess.run(["node", str(ROOT/"kit"/SCRIPTS[mode]), *args], check=True)
        return
    if options.renderer != "python":
        raise ValueError("Expected node or python")
    paths = (ROOT/"out/mug/gt",) if mode == "mug" else args
    try:
        _python_engine()(mode, paths, buffers=options.buffers, arrays=arrays)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


def write_model(dest, vertices, indices, colors):
    """Preserve the replayable JSON while passing the identical values to Python."""
    data = dict(positions=vertices.ravel().tolist(), indices=indices.ravel().tolist(),
                colors=colors.ravel().tolist())
    Path(dest).write_text(json.dumps(data, allow_nan=False))
    return vertices, indices, colors


def export_npz(dest, v, f, c):
    # Carving order differs from the renderer. Swap once and keep the kit's rounding.
    return write_model(dest, v.round(5), f[:, [0, 2, 1]], c.round(4))


def read_archive(source):
    """Read only the kit's vertex-colored, triangulated OBJ exports. Winding is final."""
    import numpy as np

    # Split into two byte buffers. NumPy parses the numeric columns in C,
    # avoiding millions of Python number objects during OBJ loading.
    vertices, faces = bytearray(), bytearray()
    with gzip.open(source, "rb") as stream:
        for line in stream:
            line = line.lstrip()
            if not line or line.startswith(b"#"):
                continue
            if line.startswith((b"v ", b"v\t")):
                vertices.extend(line[1:])
            elif line.startswith((b"f ", b"f\t")):
                faces.extend(line[1:])
            else:
                raise ValueError("Expected the kit's colored OBJ format")
    if not vertices or not faces:
        raise ValueError("Invalid OBJ geometry")
    if faces.translate(None, b"0123456789 \t\r\n"):
        raise ValueError("Expected positive integer triangle indices")
    v = np.loadtxt(BytesIO(vertices), dtype=float, comments=None, ndmin=2)
    f = np.loadtxt(BytesIO(faces), dtype=np.int64, comments=None, ndmin=2)
    if (v.shape[1] != 6 or f.shape[1] != 3 or not np.isfinite(v).all()
            or f.min() < 1 or f.max() > len(v)):
        raise ValueError("Invalid OBJ geometry")
    if v[:, 3:].min() < 0 or v[:, 3:].max() > 1:
        raise ValueError("Expected vertex colors between 0 and 1")
    return v[:, :3], f-1, v[:, 3:]


def export_archive(source, dest):
    return write_model(dest, *read_archive(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, fields in (("mug", ()), ("round1", ("model", "out")), ("round2", ("job",))):
        cmd = sub.add_parser(name)
        renderer_options(cmd)
        for field in fields:
            cmd.add_argument(field)
        cmd.set_defaults(fields=fields)
    args = parser.parse_args()
    run(args.mode, args, *(getattr(args, key) for key in args.fields))


if __name__ == "__main__":
    main()
