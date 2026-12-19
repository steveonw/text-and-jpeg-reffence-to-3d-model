import sys,unittest,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'));sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from hybrid_stage import rounded_rectangle_sdf,rounded_arch_field,protected_geometry,view_score,roi_from_projected_box,screen,profile_extrusion_field,box_membership,local_contacts
class HybridStageTests(unittest.TestCase):
 def test_rectangle(self):np.testing.assert_allclose(rounded_rectangle_sdf([0,2,3],[0,0,0],[0,0],[2,1],.25),[-1,0,1])
 def test_invalid_rectangle(self):
  with self.assertRaises(ValueError):rounded_rectangle_sdf(0,0,[0,0],[2,1],2)
 def test_open_arch(self):
  a=rounded_arch_field([0,1.8,0],[0,0,1.8],[0,0,0],outer_center=[0,0],outer_half=[2,2],outer_corner=.35,inner_center=[0,-.5],inner_half=[1.3,1.7],inner_corner=.2,z_center=0,half_depth=.5,edge=.1)
  self.assertLess(a[0],0);self.assertGreater(a[1],0);self.assertGreater(a[2],0)
 def test_depth(self):
  a=rounded_arch_field([1.8,1.8],[0,0],[0,.8],outer_center=[0,0],outer_half=[2,2],outer_corner=.35,inner_center=[0,-.5],inner_half=[1.3,1.7],inner_corner=.2,z_center=0,half_depth=.5,edge=.1);self.assertGreater(a[0],0);self.assertLess(a[1],0)
 def test_roi(self):
  a=roi_from_projected_box((8,8),np.array([[1,1],[3,1],[1,3],[3,3]]*2),0);self.assertEqual(a.sum(),4)
 def test_mask_gap(self):
  t=np.ones((7,7),bool);t[2:5,2:5]=False;roi=np.ones_like(t);r=view_score(t,np.ones_like(t),roi);self.assertEqual(r['gap_pixels'],9);self.assertEqual(r['covered_gap_pixels'],9)
 def test_empty_roi(self):
  z=np.zeros((7,7),bool);self.assertIsNone(view_score(z,z,z)['roi_iou'])
 def fixture(self):
  p=np.array([[0,0,0],[0,1,0],[0,0,1],[2,1,1]],np.float32);f=np.array([[0,1,2],[1,3,2]],np.uint32);c={'n':p.copy()};b=[[1,0,0],[3,2,2]];return p,f,c,b
 def test_reindex(self):
  p,f,c,b=self.fixture();q=p[[3,1,2,0]];g=np.array([3,1,2,0])[f];self.assertTrue(protected_geometry(p,f,c,q,g,{'n':q},b)['passed'])
 def test_protected_winding(self):
  p,f,c,b=self.fixture();g=f.copy();g[0]=g[0,::-1];self.assertFalse(protected_geometry(p,f,c,p,g,c,b)['passed'])
 def test_protected_attributes(self):
  p,f,c,b=self.fixture();n=p.copy();n[0,2]=.01;self.assertFalse(protected_geometry(p,f,c,p,f,{'n':n},b)['passed'])
 def test_new_protected_vertex(self):
  p,f,c,b=self.fixture();q=np.vstack([p,[.5,.5,.5]]).astype('f4');self.assertFalse(protected_geometry(p,f,c,q,f,{'n':q},b)['passed'])
 def rows(self,delta=.01):
  a=dict(iou=.9,roi_iou=.8,covered_gap_pixels=4);b=dict(iou=.9,roi_iou=.8+delta,covered_gap_pixels=3);return [dict(baseline=a,candidate=b)]
 def topo(self):return dict(boundary=0,nonmanifold=0,winding_conflicts=0,duplicate_faces=0,zero_or_tiny_faces=0,components=1)
 def test_pass(self):self.assertTrue(screen(self.rows(),self.rows(),self.topo(),self.topo(),{'passed':True},{'before':1,'after':0})['screen_pass'])
 def test_holdout_missing(self):self.assertFalse(screen(self.rows(),[],self.topo(),self.topo(),{'passed':True},{'before':1,'after':0})['screen_pass'])
 def test_no_gain(self):self.assertFalse(screen(self.rows(),self.rows(0),self.topo(),self.topo(),{'passed':True},{'before':1,'after':0})['screen_pass'])
 def test_contact_regression(self):self.assertFalse(screen(self.rows(),self.rows(),self.topo(),self.topo(),{'passed':True},{'before':0,'after':1})['screen_pass'])
 def test_gap_regression(self):
  a=self.rows();a[0]['candidate']['covered_gap_pixels']=5;self.assertFalse(screen(a,self.rows(),self.topo(),self.topo(),{'passed':True},{'before':1,'after':0})['screen_pass'])
 def test_mesh_regression(self):
  t=self.topo();t['components']=2;self.assertFalse(screen(self.rows(),self.rows(),self.topo(),t,{'passed':True},{'before':1,'after':0})['screen_pass'])
 def test_variable_profile_extrusion(self):
  out=profile_extrusion_field([-1,-1],[.1,.1],0,[.05,.2],.01);self.assertLess(out[0],0);self.assertGreater(out[1],0)
 def test_disjoint_protection_scope(self):
  b=[[[-3,0,0],[-1,1,1]],[[1,0,0],[3,1,1]]];np.testing.assert_array_equal(box_membership([[-2,.5,.5],[0,.5,.5],[2,.5,.5]],b),[True,False,True])
 def test_open_gripper_gap(self):
  t=np.zeros((5,5),bool);t[1,1:4]=True;t[2:4,[1,3]]=True;roi=np.ones_like(t);v=view_score(t,np.ones_like(t),roi);self.assertEqual(v['gap_pixels'],2);self.assertEqual(v['covered_gap_pixels'],2)
 @unittest.skipUnless(importlib.util.find_spec("vtk"),"VTK contact audit requires VTK")
 def test_local_contacts(self):
  p=np.array([[0,0,0],[1,0,0],[0,1,0],[.25,.25,-1],[.25,.25,1],[.75,.25,0],[3,0,0],[4,0,0],[3,1,0]],float);f=np.array([[0,1,2],[3,4,5],[6,7,8]],dtype='u4');self.assertEqual(local_contacts(p,f,[[-.1,-.1,-.1],[1,1,.1]])['pairs'],1)
if __name__=='__main__':unittest.main()
