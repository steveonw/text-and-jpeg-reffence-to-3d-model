"""Select the renderer for the kit. The original Node commands are the default."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {"round1": "kai_render.mjs", "round2": "r2_render.mjs", "mug": "gt.mjs"}


def renderer_options(parser):
    parser.add_argument("--renderer", choices=("node", "python"), default="node")
    parser.add_argument("--buffers", action="store_true",
                        help="Also save depth, masks and camera matrices with the Python renderer")


def command(mode, args, *, renderer="node", buffers=False):
    if renderer == "node":
        if buffers:
            raise ValueError("--buffers requires --renderer python")
        return ["node", str(ROOT/"kit"/SCRIPTS[mode]), *args]
    if renderer != "python":
        raise ValueError("Expected node or python")
    engine = Path(os.environ.get("CPU3D_PYTHON", ROOT.parent/"cpu3d-phyon"))/"kit_render.py"
    if not engine.is_file():
        raise ValueError("Set CPU3D_PYTHON to a cpu3d-phyon checkout with kit_render.py")
    paths = [str(ROOT/"out/mug/gt")] if mode == "mug" else args
    return [sys.executable, str(engine), mode, *paths, *(["--buffers"] if buffers else [])]


def run(mode, options, *args):
    try:
        cmd = command(mode, list(args), renderer=options.renderer, buffers=options.buffers)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    subprocess.run(cmd, check=True)


def export_archive(source, dest):
    """Read only the kit's vertex-colored, triangulated OBJ exports. Winding is final."""
    import numpy as np

    vertices, faces = [], []
    with gzip.open(source, "rt") as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "v" and len(fields) == 7:
                vertices.append([float(x) for x in fields[1:]])
            elif fields[0] == "f" and len(fields) == 4:
                faces.append([int(x)-1 for x in fields[1:]])
            else:
                raise ValueError("Expected the kit's colored OBJ format")
    v, f = np.asarray(vertices), np.asarray(faces)
    if not len(v) or not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Invalid OBJ geometry")
    if v[:, 3:].min() < 0 or v[:, 3:].max() > 1:
        raise ValueError("Expected vertex colors between 0 and 1")
    with open(dest, "w") as stream:
        json.dump(dict(positions=v[:, :3].ravel().tolist(), indices=f.ravel().tolist(),
                       colors=v[:, 3:].ravel().tolist()), stream)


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
