"""Small offline controls for the holdout metrics, inputs and report."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kit"))
import r2_score as score
from r2_report import BG, EXCESS, MISSING, FAR, NEAR, maps


class Metrics(unittest.TestCase):
    def test_units_missing_excess_and_sign(self):
        ref = np.array([[np.nan, 0, -.1, .1, .2]])
        z = np.array([[.4, np.nan, -.11, .11, .23]])
        d = score.measure(ref, z)
        self.assertEqual([d[k] for k in score.COUNTS], [4,4,3,1,1])
        self.assertAlmostEqual(d["iou"], .6)
        self.assertAlmostEqual(d["mae_pct"], 5/3)
        self.assertAlmostEqual(d["p90_abs_pct"], 2.6)
        for k in ("mean_bias_pct", "median_bias_pct", "median_abs_pct"):
            self.assertAlmostEqual(d[k], 1)
        self.assertAlmostEqual(score.measure(z, ref)["mean_bias_pct"], -1)

    def test_undefined_scores_are_not_zero(self):
        empty = np.full((1,2), np.nan)
        hit = np.array([[0, np.nan]])
        rows = [score.measure(*pair) for pair in ((empty,empty), (empty,hit), (hit,empty), (hit,hit[:,::-1]))]
        self.assertEqual([d["status"] for d in rows],
                         ["both_empty","empty_reference","empty_prediction","disjoint"])
        self.assertEqual([d["iou"] for d in rows], [None, 0, 0, 0])
        totals = score.summarize(rows)
        self.assertEqual((totals["depth_views"],totals["iou_views"]), (0,3))
        self.assertIsNone(totals["mae_pct"])
        json.dumps(totals, allow_nan=False)

    def test_common_pixels_are_required(self):
        r = np.array([[0., 0., 0., np.nan]])
        p = np.array([[.02, 0., np.nan, 0.]])
        t = np.array([[.01, np.nan, .5, .25]])
        paired = score.compare(r,p,t)
        self.assertEqual(paired["common_pixels"], 1)
        self.assertEqual(paired["triangles_vs_points"]["shared"], 2)
        self.assertEqual(paired["points"]["mae_pct"], 2)
        self.assertEqual(paired["triangles"]["mae_pct"], 1)
        self.assertGreater(score.measure(r,t)["mae_pct"], score.measure(r,p)["mae_pct"])

    def test_view_means(self):
        r = np.zeros((2,3))
        a = score.measure(r, r+.01)
        b = score.measure(r[:1,:1], r[:1,:1]+.03)
        summary = score.summarize([a,b])
        self.assertEqual(summary["shared"], 7)
        self.assertAlmostEqual(summary["mae_pct"], 2)

    def test_invalid_arrays(self):
        for x in (np.ones(2), np.ones((1,3)), np.array([[1,np.inf]])):
            with self.assertRaises(ValueError):
                score.measure(np.zeros((1,2)), x)

    def test_palette_and_display_clipping(self):
        r = np.array([[np.nan, np.nan, 0, 0, 0]])
        z = np.array([[np.nan, 0, np.nan, -.03, .04]])
        mask, depth = maps(r,z)
        np.testing.assert_array_equal(mask[0,:3], [BG, EXCESS, MISSING])
        np.testing.assert_array_equal(depth[0], [BG, EXCESS, MISSING, FAR, NEAR])
        self.assertAlmostEqual(score.measure(r,z)["mae_pct"], 3.5)


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_holdout_identity(self):
        cams = score.cameras()
        self.assertEqual([c["azimuth_deg"] for c in cams], list(np.arange(22.5,360,45)))
        self.assertEqual([c["id"] for c in cams], [f"holdout-{n}" for n in range(1,9)])

    def test_reject_training_substitution(self):
        full = json.loads(score.JUDGE.read_bytes())
        full["cameras"][0]["azimuth_deg"] = 0
        path = self.tmp/"bad.json"
        score.write_json(path, full)
        with patch.object(score, "JUDGE", path), self.assertRaises(ValueError):
            score.cameras()

    def test_uint16_and_bounds(self):
        q = np.zeros(score.SHAPE, np.uint16)
        q[1, 1:4] = [1,32768,65535]
        path = self.tmp/"depth.png"
        record = {"id":"example", "bounds_xyxy":[1,1,3,1]}
        Image.fromarray(q).save(path)
        d = score.truth(path, record)
        self.assertTrue(np.isnan(d[0,0]))
        np.testing.assert_allclose(d[1,1:4], np.array([-32767.,0.,32767.])/54500)
        with self.assertRaises(ValueError):
            score.truth(path, dict(record, bounds_xyxy=[0,0,1,1]))
        Image.fromarray(q.astype("u1")).save(path)
        with self.assertRaises(ValueError):
            score.truth(path, record)

    def test_npz_obj_winding(self):
        v = np.array([[0,0,0],[1,0,0],[0,1,0]], dtype="f4")
        path = self.tmp/"model.npz"
        np.savez(path, V=v, F=[[0,1,2]])
        obj = self.tmp/"model.obj.gz"
        with gzip.open(obj, "wt") as stream:
            stream.write("v 0 0 0 0 0 0\nv 1 0 0 0 0 0\nv 0 1 0 0 0 0\nf 1 3 2\n")
        for a,b in zip(score.load_geometry(path), score.load_geometry(obj)):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(score.load_geometry(obj)[1], [[0,2,1]])
        np.savez(path, V=v, F=[[0,-1,2]])
        with self.assertRaises(ValueError):
            score.load_geometry(path)

    def test_fresh_output(self):
        keep = self.tmp/"saved"
        keep.write_bytes(b"saved")
        with patch.object(sys, "argv", ["r2_score.py",str(self.tmp)]), patch("sys.stderr"), self.assertRaises(SystemExit):
            score.main()
        self.assertEqual(keep.read_bytes(), b"saved")

    def test_point_sampler_keeps_closest_surface(self):
        front = np.array([[0, .5, .25], [0, .499, .25], [.001, .5, .25]])
        v = np.vstack([front, front-[0, 0, .5]])
        draw, info = score.points((v, np.array([[0,1,2], [3,4,5]]), np.zeros_like(v)))
        self.assertEqual(info["steps"],3)
        z = draw(dict(score.cameras()[0], right=[1,0,0], toward_camera=[0,0,1]))
        self.assertAlmostEqual(z[640,640], .25)
        self.assertTrue(np.isnan(z[0,0]))


if __name__ == "__main__":
    unittest.main()
