import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from hybrid_profile import paired_profile,cross_section,protected_vertex_ring
class HybridProfile(unittest.TestCase):
 def test_opposite(self):
  a=np.zeros((4,20),bool);a[0:3,4:16]=True;b=a[:,::-1].copy()
  p,k=paired_profile(a,b,center=10,scale=10);np.testing.assert_allclose(p[:3],.55);self.assertTrue(np.isnan(p[3]));self.assertFalse(k[3])
 def test_conflict(self):
  a=np.zeros((1,20),bool);a[:,4:16]=1;b=np.zeros_like(a);b[:,8:17]=1
  p,k=paired_profile(a,b,center=10,scale=10,max_disagreement_px=1);self.assertFalse(k[0]);self.assertTrue(np.isnan(p[0]))
 def test_invalid(self):
  with self.assertRaises(ValueError):paired_profile(np.ones((4,5)),np.ones((4,5)),center=2,scale=1)
 def kw(self):return dict(halfwidth=2,y_low=0,y_high=10,fade_y=2,left=0,right=0,crest=3)
 def test_center_and_edge(self):
  p=cross_section([1,1,1,1],[0,-2,2,3],5,**self.kw());np.testing.assert_array_equal(p,[3,1,1,1])
 def test_top_bottom(self):
  np.testing.assert_array_equal(cross_section(1,0,[-1,0,10,11],**self.kw()),np.ones(4))
 def test_symmetric(self):
  a=cross_section(0,[-1,1],5,**self.kw());self.assertEqual(a[0],a[1]);self.assertTrue(0<a[0]<3)
 def test_clip(self):
  self.assertEqual(cross_section(0,0,5,max_shift=.5,**self.kw()),.5);self.assertEqual(cross_section(8,0,5,max_shift=.5,**self.kw()),7.5)
 def test_invalid_width(self):
  with self.assertRaises(ValueError):cross_section(0,0,5,**(self.kw()|{'halfwidth':0}))
 def test_ring(self):
  f=np.array([[0,1,2],[2,3,4],[4,5,6]]);i,r=protected_vertex_ring(f,np.array([True,False,False,False,False,False,False]));np.testing.assert_array_equal(i,[True,False,False]);np.testing.assert_array_equal(r,[True,True,True,False,False,False,False])
 def test_exact_outside(self):
  p=np.array([-.0001,1.234567890123]);np.testing.assert_array_equal(cross_section(p,[100,-100],5,**self.kw()),p)
if __name__=='__main__':unittest.main()
