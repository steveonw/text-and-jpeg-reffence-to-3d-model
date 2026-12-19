import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import unittest
import numpy as np
from relief_fusion import *
P=dict(anchor_mae_max=4,min_visible_pixels=20,min_baseline_mae=1,min_absolute_gain=.6,min_relative_gain=.18,min_fraction_per_view_best=.45,opposed_sign_veto=True,min_direction_sep_deg=25,no_supported_view_regression_mae=.3,roi_iou_tolerance=.002,whole_iou_tolerance=.001,no_gap_regression=True)
S=[dict(id='minus',amplitude=-.01),dict(id='plus',amplitude=.01)]
BASE=dict(roi_iou=.99,iou=.99,covered_gap_pixels=0)
def rec(a,g,h,*,usable=True,supported=True,base=5,shape=None):
    return dict(camera_supported=supported,usable=usable,azimuth=a,baseline_mae=base,baseline_shape=BASE,rows={'minus':dict(gain=g,shape=shape or BASE),'plus':dict(gain=h,shape=BASE)})
class TestRelief(unittest.TestCase):
    def test_key_deterministic(self):self.assertEqual(content_id(np.arange(5),{'a':1,'b':2}),content_id(np.arange(5),{'b':2,'a':1}))
    def test_key_pixels(self):self.assertNotEqual(content_id(np.arange(5)),content_id(np.arange(5)+1))
    def test_key_dtype(self):self.assertNotEqual(content_id(np.array([1],np.int32)),content_id(np.array([1],np.int64)))
    def test_key_camera(self):self.assertNotEqual(content_id({'yaw':0}),content_id({'yaw':1}))
    def test_key_light(self):self.assertNotEqual(content_id([1,0,0]),content_id([0,1,0]))
    def test_key_length_framing(self):self.assertNotEqual(content_id(b'a',b'bc'),content_id(b'ab',b'c'))
    def test_specs(self):self.assertEqual(len(candidate_specs([0,1],[1,2],[.5],[-.1,.1])),8)
    def test_specs_zero(self):
        with self.assertRaises(ValueError):candidate_specs([0],[0],[1],[0])
    def test_specs_inf(self):
        with self.assertRaises(ValueError):candidate_specs([0],[float('inf')],[1],[.1])
    def test_normals(self):
        n=normals([[0,0,0],[1,0,0],[0,1,0]],np.array([[0,1,2]]));np.testing.assert_allclose(n,[[0,0,1]]*3)
    def test_light(self):
        c=clay_colors(np.array([[0,0,1],[0,0,-1]]),np.eye(3),[0,0,1])
        self.assertGreater(c[0,0],c[1,0]);np.testing.assert_equal(c[:,0],c[:,1])
    def test_support_no_background(self):
        t=np.zeros((30,30),bool);t[5:25,5:25]=True;r=np.ones_like(t);v=r.copy();v[:,15:]=False
        x=stable_support(t,t,r,v);self.assertTrue(x.any());self.assertFalse((x&~t).any());self.assertFalse(x[:,15:].any())
    def test_mae(self):self.assertEqual(mae(np.array([[255]],np.uint8),np.array([[0]],np.uint8),np.ones((1,1),bool)),255)
    def test_mae_empty(self):self.assertIsNone(mae(np.ones((1,1)),np.zeros((1,1)),np.zeros((1,1),bool)))
    def test_consensus(self):self.assertEqual(select({'a':rec(0,3,-1),'b':rec(35,2,-1)},S,P)['selected'],'minus')
    def test_one_view(self):self.assertIsNone(select({'a':rec(0,3,-1)},S,P)['selected'])
    def test_opposite_direction_not_two(self):self.assertIsNone(select({'a':rec(0,3,-1),'b':rec(180,2,-1)},S,P)['selected'])
    def test_nearly_parallel(self):self.assertIsNone(select({'a':rec(0,3,-1),'b':rec(20,2,-1)},S,P)['selected'])
    def test_conflict(self):self.assertEqual(select({'a':rec(0,3,-1),'b':rec(35,-1,3)},S,P)['reason'],'opposite_sign_evidence')
    def test_neutral_veto(self):self.assertIsNone(select({'a':rec(0,3,-1),'b':rec(35,3,-1),'c':rec(65,-.4,-.1)},S,P)['selected'])
    def test_gap_veto(self):self.assertIsNone(select({'a':rec(0,3,-1),'b':rec(35,3,-1,shape=BASE|{'covered_gap_pixels':1})},S,P)['selected'])
    def test_unsupported_excluded(self):self.assertIsNone(select({'a':rec(0,3,-1),'b':rec(35,3,-1,supported=False)},S,P)['selected'])
    def test_unusable_not_vote(self):self.assertIsNone(select({'a':rec(0,3,-1),'b':rec(35,3,-1,usable=False)},S,P)['selected'])
    def test_missing_hypothesis(self):
        a=rec(0,3,-1);del a['rows']['minus'];self.assertIsNone(select({'a':a,'b':rec(35,3,-1)},S,P)['selected'])
    def test_low_gain(self):self.assertIsNone(select({'a':rec(0,.2,-1),'b':rec(35,.2,-1)},S,P)['selected'])
    def test_shape_per_view_veto(self):self.assertIsNone(select({'a':rec(0,3,-1),'b':rec(35,3,-1,shape=BASE|{'iou':.98})},S,P)['selected'])
    def test_silhouette_tie_retains(self):self.assertIsNone(choose_silhouette({'a':rec(0,3,-1),'b':rec(35,3,-1)},S,P))
    def test_silhouette_gain(self):
        a=rec(0,3,-1,shape=BASE|{'roi_iou':.995});self.assertEqual(choose_silhouette({'a':a},S,P),'minus')
    def test_unknown_light(self):
        mask=np.ones((32,32),bool);roi=np.zeros_like(mask);roi[:,12:20]=True
        z=np.zeros(mask.shape,np.uint8);r,s=view_record(target=z,baseline=z,mask=mask,base_mask=mask,roi=roi,visible=mask,anchors=~roi,proposals=[],policy=P,light_known=False)
        self.assertFalse(r['usable']);self.assertEqual(r['reason'],'unknown_light_or_material')
    def test_wrong_light(self):
        mask=np.ones((32,32),bool);roi=np.zeros_like(mask);roi[:,12:20]=True
        z=np.zeros(mask.shape,np.uint8);r,s=view_record(target=z+30,baseline=z,mask=mask,base_mask=mask,roi=roi,visible=mask,anchors=~roi,proposals=[],policy=P,light_known=True)
        self.assertFalse(r['usable']);self.assertEqual(r['reason'],'protected_photometric_disagreement')
    def test_missing_support_in_trial(self):
        mask=np.ones((32,32),bool);roi=np.zeros_like(mask);roi[:,12:20]=True
        z=np.zeros(mask.shape,np.uint8);actual=mask.copy();actual[16,16]=False
        r,s=view_record(target=z,baseline=z,mask=mask,base_mask=mask,roi=roi,visible=mask,anchors=~roi,proposals=[('bad',z,actual)],policy=P,light_known=True)
        self.assertIsNone(r['rows']['bad']['gain'])
    def test_scope_fade_and_protection(self):
        p=np.array([[0,0,0],[.1,0,0],[0,.1,0],[.1,.1,0],[1,1,0]],np.float32); f=np.array([[0,1,2],[1,3,2]],np.int64)
        q=compact_move(p,f,[[-.2,-.2,-.1],[.3,.3,.1]],{'center':[0,0],'radius':.2,'amplitude':.01})
        self.assertIsNotNone(q);self.assertTrue(np.array_equal(q[4],p[4]));self.assertLessEqual(np.max(np.linalg.norm(q-p,axis=1)),.018)
    def test_cap(self):
        p=np.zeros((3,3),'f4');f=np.array([[0,1,2]])
        with self.assertRaises(ValueError):compact_move(p,f,[[-1,-1,-1],[1,1,1]],{'center':[0,0],'radius':.2,'amplitude':.03})
if __name__=='__main__':unittest.main()
