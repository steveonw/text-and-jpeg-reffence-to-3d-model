"""Offline checks for renderer selection, model winding and camera jobs."""
import argparse
import gzip
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"kit"))
import render


class RenderTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.file = self.root/"demo.npz"
        self.v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                           [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)
        self.f = np.array([[0, 1, 2], [1, 2, 4]])
        self.c = np.full_like(self.v, .321098)
        np.savez(self.file, V=self.v, F=self.f, C=self.c)

    def test_python_is_default(self):
        parser = argparse.ArgumentParser()
        render.renderer_options(parser)
        opts = parser.parse_args([])
        self.assertEqual((opts.renderer, opts.buffers), ("python", False))
        with patch.object(render, "_python_engine") as engine, patch.object(render.subprocess, "run") as spawn:
            render.run("mug", opts)
            engine.return_value.assert_called_once_with("mug", (ROOT/"out/mug/gt",),
                                                        buffers=False, arrays=None)
            spawn.assert_not_called()

    def test_explicit_node(self):
        opts = argparse.Namespace(renderer="node", buffers=False)
        with patch.object(render.subprocess, "run") as spawn, patch.object(render, "_python_engine") as engine:
            for mode, script in render.SCRIPTS.items():
                args = {"round1": ["in", "out"], "round2": ["job"], "mug": []}[mode]
                render.run(mode, opts, *args)
                spawn.assert_called_with(["node", str(ROOT/"kit"/script), *args], check=True)
            engine.assert_not_called()
        opts.buffers = True
        with self.assertRaisesRegex(SystemExit, "Python"):
            render.run("round2", opts, "job")

    def test_invalid_override(self):
        with patch.dict(os.environ, CPU3D_PYTHON=str(self.root)):
            with self.assertRaisesRegex(SystemExit, "CPU3D_PYTHON"):
                render._python_engine()

    def test_exported_arrays_match_json(self):
        model = self.root/"model.json"
        arrays = render.export_npz(model, self.v, self.f, self.c)
        raw = json.loads(model.read_text())
        for a, k in zip(arrays, ("positions", "indices", "colors")):
            self.assertEqual(a.ravel().tolist(), raw[k])
        with patch.object(render, "_python_engine") as engine:
            render.run("round2", argparse.Namespace(renderer="python", buffers=True), "job", arrays=arrays)
            self.assertIs(engine.return_value.call_args.kwargs["arrays"], arrays)

    def test_colored_obj(self):
        archive, dest = self.root/"a.obj.gz", self.root/"model.json"
        with gzip.open(archive, "wt") as f:
            f.write("# test\nv 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nf 1 3 2\n")
        render.export_archive(archive, dest)
        self.assertEqual(json.loads(dest.read_text())["indices"], [0, 2, 1])

    def test_malformed_archive(self):
        for suffix in ("f 1 1 2", "f 0 1 1", "f 1 1 1.1", "f 1/1 1 1", "vt 1 1"):
            with gzip.open(self.root/"a.gz", "wt") as f:
                f.write("v 0 0 0 1 0 1\n"+suffix)
            with self.assertRaises(ValueError):
                render.export_archive(self.root/"a.gz", self.root/"model.json")

    def shots(self, *extra):
        out = self.root/"shots"
        argv = ["r2_shots.py", str(self.file), str(out), *extra]
        with patch.object(sys, "argv", argv), patch.object(render, "run") as launch:
            runpy.run_path(str(ROOT/"kit/r2_shots.py"))
        mode, opts, job = launch.call_args.args
        self.assertEqual(mode, "round2")
        return opts, json.loads(Path(job).read_text())

    def test_npz_defaults(self):
        opts, job = self.shots()
        self.assertEqual(opts.renderer, "python")
        self.assertEqual((job["W"], job["H"]), (640, 640))
        self.assertEqual([s["name"] for s in job["shots"]], [f"R2-{i:02d}" for i in range(1, 9)])
        m = json.loads(Path(job["model"]).read_text())
        self.assertEqual(m["indices"], [0, 2, 1, 1, 4, 2])
        self.assertEqual(m["colors"], [.3211]*21)

    def test_top_and_turn(self):
        opts, job = self.shots("18,9", "--turn", "2", "--renderer", "python", "--buffers")
        self.assertEqual((opts.renderer, opts.buffers), ("python", True))
        self.assertEqual([s["name"] for s in job["shots"]], ["R2-18", "R2-09", "turn_000", "turn_001"])
        self.assertNotEqual(job["shots"][0]["pos"][2], job["shots"][0]["target"][2])

    def test_calibrated_shots(self):
        args, job = self.shots("1,10,18", "--unlit", "--depth-png", "--turn", "2")
        self.assertEqual((job["W"], job["H"]), (1280, 1280))
        self.assertTrue(job["unlit"] and job["depth_png"])
        self.assertEqual(job["shots"][1]["calibration"]["centre_px"], [640, 560])
        self.assertEqual(job["shots"][2]["calibration"]["pixels_per_unit"], 1090)
        self.assertTrue(all("calibration" in s and "fov" not in s for s in job["shots"]))
        _, job = self.shots("18", "--orthographic")
        self.assertNotIn("unlit", job)
        self.assertNotIn("depth_png", job)

    def test_node_cannot_replay_calibrated_job(self):
        self.shots("18", "--orthographic")
        opts = argparse.Namespace(renderer="node", buffers=False)
        with patch.object(render.subprocess, "run") as spawn, self.assertRaisesRegex(SystemExit, "Python"):
            render.run("round2", opts, self.root/"shots/job.json")
        spawn.assert_not_called()

    def test_npz_round1_fill(self):
        folder = self.root/"out/round1"
        folder.mkdir(parents=True)
        self.c[0] = 0
        np.savez(folder/"sample.npz", V=self.v, F=self.f, C=self.c)

        def fake_render(mode, options, model, out, *, arrays):
            self.assertEqual((mode, options.renderer), ("round1", "python"))
            self.assertEqual(json.loads(Path(model).read_text())["indices"], [0, 2, 1, 1, 4, 2])
            Path(out).mkdir()
            for a in range(0, 360, 45):
                Image.new("RGB", (512, 640)).save(Path(out)/f"view_{a}.png")

        (self.root/"data").symlink_to(ROOT/"data", target_is_directory=True)
        with patch.object(render, "ROOT", self.root), patch.object(render, "run", fake_render), \
                patch.object(sys, "argv", ["kai_view.py", "sample"]):
            runpy.run_path(str(ROOT/"kit/kai_view.py"))
        np.testing.assert_allclose(np.load(folder/"sample_C.npy")[0], .321098)
        with Image.open(folder/"sample_compare.png") as im:
            self.assertEqual(im.size, (1600, 620))


if __name__ == "__main__":
    unittest.main()
