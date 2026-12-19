import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import unittest
import numpy as np
from appearance_separation import *
LP=dict(samples=800,ambient_bounds=[.05,.65],vector_bound=1.1,min_direction_norm=.12,max_direction_norm=1.15,max_fit_mae=3,max_check_mae=4)
P=dict(alpha_bounds=[.45,1.8],min_intensity=12,min_visible_pixels=100,min_baseline_mae=.7,min_absolute_gain=.35,min_relative_gain=.15,min_fraction_per_view_best=.45,opposed_sign_veto=True,min_direction_sep_deg=25,no_supported_view_regression_mae=.3,per_light_regression=.3,max_candidate_mae=2.4,roi_iou_tolerance=.002,whole_iou_tolerance=.001,no_gap_regression=True,min_enclosed_background_pixels=8)
BASE=dict(roi_iou=1,iou=1,covered_gap_pixels=0)
S=[dict(id='minus',amplitude=-.01),dict(id='plus',amplitude=.01)]
def rec(y,g,h,**kwargs):
 r=dict(camera_supported=True,usable=True,azimuth=y,baseline_mae=2,baseline_shape=BASE,rows={'minus':dict(gain=g,shape=BASE),'plus':dict(gain=h,shape=BASE)},enclosed_background_pixels=0);r.update(kwargs);return r
class AppearanceTests(unittest.TestCase):
 def test_vertex_intensity(self):
  q=vertex_intensity(np.array([[0,0,1],[0,0,-1]]),np.ones(2),np.eye(3),[.2,0,0,.6])
  np.testing.assert_allclose(q[:,0],[204,51],atol=1e-5)
 def test_albedo_range(self):
  with self.assertRaises(ValueError):vertex_intensity(np.array([[0,0,1]]),np.array([1.2]),np.eye(3),[.2,0,0,.6])
 def test_clamp(self):
  q=vertex_intensity(np.array([[0,0,1]]),np.ones(1),np.eye(3),[.8,0,0,.8]);self.assertEqual(q[0,0],255)
 def light_data(self):
  rng=np.random.default_rng(77);n=rng.normal(size=(30,30,3));n/=np.linalg.norm(n,axis=2,keepdims=True);a=rng.uniform(.35,.8,(30,30));p=np.array([.24,.3,-.25,.55]);y=pixel_prediction(n,a,p);train=np.ones((30,30),bool);train[20:]=False;check=~train;return n,a,p,y,train,check
 def test_known_light_recovery(self):
  n,a,p,y,tr,ch=self.light_data();r=fit_light(n,a,y,tr,ch,LP);self.assertTrue(r['qualified']);np.testing.assert_allclose(r['params'],p,atol=1e-4)
 def test_protected_check_not_fit(self):
  n,a,p,y,tr,ch=self.light_data();x=y.copy();x[ch]+=30;r=fit_light(n,a,x,tr,ch,LP);self.assertFalse(r['qualified']);np.testing.assert_allclose(r['params'],p,atol=1e-4)
 def test_overlap_forbidden(self):
  n,a,p,y,tr,ch=self.light_data()
  with self.assertRaises(ValueError):fit_light(n,a,y,tr,tr,LP)
 def test_insufficient_train(self):
  n,a,p,y,tr,ch=self.light_data();tr[:]=False;r=fit_light(n,a,y,tr,ch,LP);self.assertFalse(r['qualified'])
 def test_light_diverse(self):self.assertTrue(light_diversity([[.2,1,0,0],[.2,0,1,0],[.2,0,0,1]])['qualified'])
 def test_light_duplicates(self):self.assertFalse(light_diversity([[.2,0,0,1]]*3)['qualified'])
 def test_light_coplanar(self):self.assertFalse(light_diversity([[.2,1,0,0],[.2,0,1,0],[.2,-1,0,0]])['qualified'])
 def test_light_two(self):self.assertFalse(light_diversity([[.2,1,0,0],[.2,0,1,0]])['qualified'])
 def test_light_zero(self):self.assertFalse(light_diversity([[.2,0,0,0],[.2,0,1,0],[.2,0,0,1]])['qualified'])
 def test_ratio_material_only(self):
  p=np.stack([np.ones((5,5))*80,np.ones((5,5))*110,np.ones((5,5))*150]);a=np.linspace(.6,1.3,25).reshape(5,5);y=p*a
  q=shared_reflectance_loo(y,p,np.ones((5,5),bool));self.assertAlmostEqual(q['mae'],0,places=10)
 def test_ratio_inconsistent(self):
  p=np.array([[80,100],[100,110],[150,170]],float);y=p.copy();y[0]*=.5
  r=shared_reflectance_loo(y,p,np.ones(2,bool));self.assertGreater(r['mae'],8)
 def test_ratio_cap(self):
  p=np.ones((3,4))*100;y=p*.2;r=shared_reflectance_loo(y,p,np.ones(4,bool));self.assertAlmostEqual(r['mae'],25)
 def test_ratio_empty(self):self.assertIsNone(shared_reflectance_loo(np.ones((3,3)),np.ones((3,3)),np.zeros(3,bool)))
 def test_ratio_shape(self):
  with self.assertRaises(ValueError):shared_reflectance_loo(np.ones((3,3)),np.ones((2,3)),np.ones(3,bool))
 def test_ratio_no_single_light(self):
  with self.assertRaises(ValueError):shared_reflectance_loo(np.ones((1,3)),np.ones((1,3)),np.ones(3,bool))
 def test_ratio_holdout_no_fit_leak(self):
  p=np.ones((3,1))*100;y=np.array([[100],[100],[150]]);r=shared_reflectance_loo(y,p,np.ones(1,bool));self.assertAlmostEqual(r['per_light'][2],50)
 def test_fixed_support(self):
  b=np.ones((30,30),bool);m=np.stack([b,b,b]);m[1,15,15]=False;v=b.copy();v[:,18:]=False;p=np.ones(m.shape)*60;p[:,10,10]=1
  r=fixed_support(m,b,b,v,p);self.assertFalse(r[15,15]);self.assertFalse(r[10,10]);self.assertFalse(r[:,18:].any());self.assertTrue(r.any())
 def test_hole_pixel(self):
  p=np.zeros((25,25),bool);p[3:22,3:22]=True;t=p.copy();t[10:15,10:15]=False
  self.assertEqual(enclosed_background_count(t,p,np.ones_like(p)),25)
 def test_dark_still_foreground(self):
  p=np.ones((25,25),bool);self.assertEqual(enclosed_background_count(p,p,p),0)
 def test_relative_gain(self):self.assertAlmostEqual(relative_gain({'mae':2,'per_light':[2,2,2]},{'mae':1,'per_light':[1,1,1]},P),1)
 def test_per_light_guard(self):self.assertIsNone(relative_gain({'mae':2,'per_light':[1,2,3]},{'mae':1,'per_light':[1.5,.5,1]},P))
 def test_large_residual_guard(self):self.assertIsNone(relative_gain({'mae':5,'per_light':[5,5,5]},{'mae':3,'per_light':[3,3,3]},P))
 def test_relight_consensus(self):self.assertEqual(route_relief({'a':rec(0,1,-1),'b':rec(35,1,-1)},S,P)['selected'],'minus')
 def test_opening_veto(self):self.assertEqual(route_relief({'a':rec(0,1,-1),'b':rec(35,1,-1,enclosed_background_pixels=10)},S,P)['reason'],'negative_space_requires_geometry_review')
 def test_no_qualified_relight(self):self.assertEqual(route_relief({'a':rec(0,1,-1,usable=False),'b':rec(35,1,-1,usable=False)},S,P)['reason'],'no_qualified_relight_stack')
 def test_material_explanation(self):self.assertEqual(route_relief({'a':rec(0,.1,0,baseline_mae=.1),'b':rec(35,.1,0,baseline_mae=.1)},S,P)['reason'],'unchanged_geometry_material_compatible')
 def test_opposite_veto(self):self.assertEqual(route_relief({'a':rec(0,1,-1),'b':rec(35,-1,1)},S,P)['reason'],'opposite_sign_evidence')
 def test_one_view(self):self.assertIsNone(route_relief({'a':rec(0,1,-1)},S,P)['selected'])
 def test_opposite_camera(self):self.assertIsNone(route_relief({'a':rec(0,1,-1),'b':rec(180,1,-1)},S,P)['selected'])
 def test_unknown_anchor_texture(self):
  n,a,p,y,tr,ch=self.light_data();y[tr]*=np.where(np.arange(tr.sum())%2,.3,1.4);self.assertFalse(fit_light(n,a,y,tr,ch,LP)['qualified'])
if __name__=='__main__':unittest.main()
