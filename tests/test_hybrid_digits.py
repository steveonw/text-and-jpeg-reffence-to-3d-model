import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from hybrid_digits import foreground_runs,lane_bounds,section_limits,ellipse_field,compact_blend,blend_fields
class DigitTests(unittest.TestCase):
 def test_runs(self):self.assertEqual(foreground_runs(np.array([0,1,1,0,1,0,1,1],bool),2),[(1,3),(6,8)])
 def test_empty(self):self.assertEqual(foreground_runs(np.zeros(5,bool)),[])
 def test_lanes(self):np.testing.assert_allclose(lane_bounds([[0,2],[4,6],[8,10],[12,14]]),[3,7,11])
 def test_overlap(self):
  with self.assertRaises(ValueError):lane_bounds([[0,3],[2,5]])
 def test_limits(self):
  a=section_limits(np.array([[1,1,0,1,1],[0,0,0,1,0]],bool),np.arange(5),[2.5]);np.testing.assert_allclose(a[0],[[0,1],[3,4]]);self.assertTrue(np.isnan(a[1,0]).all());np.testing.assert_array_equal(a[1,1],[3,3])
 def test_ellipse(self):
  np.testing.assert_allclose(ellipse_field([0,2,4],[0,0,0],0,0,2,3),[2,0,-2])
 def test_tilt(self):self.assertAlmostEqual(float(ellipse_field(1,1,0,0,2,2,slope=1)),1)
 def test_bad_radius(self):
  with self.assertRaises(ValueError):ellipse_field(1,2,0,0,0,1)
 def test_blend(self):
  np.testing.assert_allclose(compact_blend([-1,0,.5,1,2],0,1),[0,0,.5,1,1])
  np.testing.assert_allclose(blend_fields([1,2,3],[4,6,8],[0,.5,1],.5),[1,3,5.5])
 def test_exact_support(self):np.testing.assert_array_equal(blend_fields([.123456789],[10],[0]),[.123456789])
 def test_bad_weight(self):
  with self.assertRaises(ValueError):blend_fields(1,2,1.1)
 def test_bad_runs(self):
  with self.assertRaises(ValueError):foreground_runs(np.array([0,1]))
if __name__=='__main__':unittest.main()
