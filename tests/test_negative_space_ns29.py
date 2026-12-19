"""Synthetic-only cross-axis appearance evidence tests."""
import unittest,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'kit'))
import numpy as np
from negative_space_ns29 import *
from negative_space_ns29_trial import scene,render,samples,anchors,camera

class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.rgb=np.tile(np.array([180,60,180],np.uint8)[None,None,None,:,None],(4,2,5,1,3))
        self.visible=np.ones((4,2,5,3),bool);self.available=self.visible.copy();self.fg=self.visible.copy()
        self.d=np.array([[0,0,1.],[.6,0,.8],[-.6,0,.8],[0,0,1.]])
        self.lights=[0,1,2,0]
    def run_case(self,**kwargs):
        return classify(Evidence(self.rgb,self.visible,self.available,self.fg),self.d,self.lights,**kwargs)
    def test_persistent_dark(self):
        r=self.run_case()
        np.testing.assert_array_equal(r['decision'],PERSIST_DARK);np.testing.assert_array_equal(r['support_axes'],3);self.assertFalse(r['authorized'])
    def test_bright(self):
        self.rgb[:]=np.array([60,180,60])[None,None,None,:,None];np.testing.assert_array_equal(self.run_case()['decision'],PERSIST_BRIGHT)
    def test_quiet(self):
        self.rgb[:]=120;np.testing.assert_array_equal(self.run_case()['decision'],NO_CONTRAST)
    def test_no_repeated_axes_vote(self):
        self.d[:]=[0,0,1];np.testing.assert_array_equal(self.run_case()['decision'],UNRESOLVED)
    def test_opposite_group(self):
        self.d[2]=[0,0,-1.];np.testing.assert_array_equal(self.run_case()['decision'],UNRESOLVED)
    def test_light_diversity(self):
        self.lights=[0]*4;np.testing.assert_array_equal(self.run_case()['decision'],UNRESOLVED)
    def test_one_offset_disagrees(self):
        self.rgb[1,0,3]=180;self.assertEqual(self.run_case()['decision'][0],UNRESOLVED)
    def test_mixed_polarity(self):
        self.rgb[1,0]=np.array([60,180,60])[None,:,None];self.assertEqual(self.run_case()['decision'][0],UNRESOLVED)
    def test_duplicate_conflict_blocks_axis(self):
        self.rgb[3,0]=180;self.assertEqual(self.run_case()['decision'][0],UNRESOLVED)
    def test_missing_axis_blocks(self):
        self.visible[1,0]=False;self.assertEqual(self.run_case()['decision'][0],UNRESOLVED)
    def test_unavailable_duplicate_is_not_negative(self):
        self.available[3,0]=False;self.assertEqual(self.run_case()['decision'][0],PERSIST_DARK)
    def test_partial_missing_is_conservative(self):
        self.available[1,0,2]=False;self.assertEqual(self.run_case()['decision'][0],UNRESOLVED)
    def test_bg_witness_not_paint(self):
        self.fg[:,0,:,1]=False;r=self.run_case();self.assertEqual(r['decision'][0],SILHOUETTE);self.assertTrue(r['background_samples'][0]);self.assertFalse(r['authorized'])
    def test_background_conflict_not_paint(self):
        self.fg[0,0,:,1]=False;r=self.run_case();self.assertEqual(r['decision'][0],UNRESOLVED);self.assertTrue(r['background_samples'][0])
    def test_invisible_bg_not_witness(self):
        self.visible[:,0]=False;self.fg[:,0]=False;r=self.run_case();self.assertEqual(r['decision'][0],UNRESOLVED);self.assertFalse(r['background_samples'][0])
    def test_single_edge_not_line(self):
        self.rgb[:,0,:,0]=60;self.assertEqual(self.run_case()['decision'][0],UNRESOLVED)
    def test_proposal_scoped(self):
        self.rgb[0,0,0]=180;r=self.run_case();src=np.full((2,3),150,np.uint8)
        c=proposal(Evidence(self.rgb,self.visible,self.available,self.fg),r,src)
        np.testing.assert_array_equal(c[0],src[0]);np.testing.assert_array_equal(c[1],60)
    def test_proposal_no_geometry_authorization(self):
        r=self.run_case();r['authorized']=True
        with self.assertRaises(ValueError):proposal(Evidence(self.rgb,self.visible,self.available,self.fg),r,np.zeros((2,3),np.uint8))
    def test_bad_dtype(self):
        self.rgb=self.rgb.astype(float)
        with self.assertRaises(ValueError):self.run_case()
    def test_bad_visibility_shape(self):
        self.visible=self.visible[:1]
        with self.assertRaises(ValueError):self.run_case()
    def test_bad_camera(self):
        self.d[0]=[0,0,2.]
        with self.assertRaises(ValueError):self.run_case()
    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):self.run_case(minimum_contrast=5,quiet=10)
    def test_invalid_min_axes(self):
        with self.assertRaises(ValueError):self.run_case(min_axes=1)
    def test_bad_lights(self):
        self.lights=[0,1]
        with self.assertRaises(ValueError):self.run_case()

class TestProcedural(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads((Path(__file__).parents[1]/'results/round2/ns29-protocol.json').read_text())
        cls.s=scene(2919,0);cls.p=anchors(cls.cfg)
    def test_twin_fit_arrays_exact(self):
        for view in self.cfg['fit_views']:
            a=samples(self.cfg,self.s,'painted_line',view,self.p)
            b=samples(self.cfg,self.s,'static_shadow_twin',view,self.p)
            for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_twin_novel_different(self):
        v=self.cfg['novel_views'][0]
        a=render(self.cfg,self.s,'painted_line',v,target=True,novel=True)[0]
        b=render(self.cfg,self.s,'static_shadow_twin',v,target=True,novel=True)[0]
        self.assertTrue(np.any(a!=b))
    def test_true_gap_foreground_diff(self):
        v=self.cfg['fit_views'][0]
        a=render(self.cfg,self.s,'open_gap',v);b=render(self.cfg,self.s,'open_gap',v,target=True)
        self.assertGreater((a[1]&~b[1]).sum(),0)
    def test_occluder_visible_source_only(self):
        v=self.cfg['fit_views'][0];a=render(self.cfg,self.s,'occluded_paint',v)
        self.assertGreater((a[3]==2).sum(),0)
        self.assertLess(samples(self.cfg,self.s,'occluded_paint',v,self.p)[1].mean(),1.)
    def test_rgb_edit_preserves_all_depth(self):
        v=self.cfg['novel_views'][0];a=render(self.cfg,self.s,'painted_line',v)
        b=render(self.cfg,self.s,'painted_line',v,edit=(self.p[::10],np.zeros((len(self.p[::10]),3),np.uint8)))
        np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[2],b[2]);self.assertTrue(np.any(a[0]!=b[0]))
if __name__=='__main__':unittest.main()
