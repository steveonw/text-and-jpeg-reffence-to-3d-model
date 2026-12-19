"""Synthetic-only verification of fixed ray contrast and appearance fit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'kit'))
import unittest
import numpy as np
from negative_space_ns28 import pair_indices,line_metrics,aggregate,compare_metrics,fit_line_colors
class TestLineMetric(unittest.TestCase):
    def setUp(self):
        self.ref=np.zeros((7,9,3),np.uint8);self.ref[:,4:]=200
        self.mask=np.ones(self.ref.shape[:2],bool)
    def test_identical(self):
        x=line_metrics(self.ref,self.ref,self.mask)
        self.assertGreater(x['line'][0],0)
        self.assertGreater(x['quiet'][0],0)
        for k in x:self.assertEqual(x[k][1],0)
    def test_blur(self):
        c=self.ref.copy();c[:,3:5]=100
        x=line_metrics(self.ref,c,self.mask)
        self.assertGreater(x['line'][1],0)
        self.assertGreater(x['quiet'][1],0)
    def test_reversed_edge(self):
        c=255-self.ref;x=line_metrics(self.ref,c,self.mask)
        self.assertGreater(x['line'][1],0)
        self.assertEqual(x['line_sign'][0],x['line_sign'][1])
    def test_offset_is_not_line_loss(self):
        c=self.ref+20;x=line_metrics(self.ref,c,self.mask)
        self.assertAlmostEqual(x['line'][1],0.,places=9)
        self.assertGreater(x['rgb'][1],0)
        blurred=self.ref.copy();blurred[:,3:5]=100
        self.assertIsNone(compare_metrics({'view':x},{'view':line_metrics(self.ref,blurred,self.mask)})['line']['gain'])
    def test_intervening_pixel_needed(self):
        m=np.ones((3,5),bool);m[:,2]=False
        p=pair_indices(m);idx=np.arange(15).reshape(3,5)
        self.assertFalse(any(tuple(v)==(idx[1,1],idx[1,3]) for v in p))
    def test_invalid_mask(self):
        with self.assertRaises(ValueError):pair_indices(self.mask.astype(int))
    def test_invalid_step(self):
        with self.assertRaises(ValueError):pair_indices(self.mask,0)
    def test_rectangular_pair_count(self):
        self.assertEqual(len(pair_indices(self.mask)),7*7+5*9)
    def test_no_support(self):
        r=line_metrics(self.ref,self.ref,np.zeros_like(self.mask))
        self.assertIsNone(aggregate([r])['line']['mean'])
    def test_support_mismatch(self):
        a=line_metrics(self.ref,self.ref,self.mask)
        b=line_metrics(self.ref,self.ref,np.zeros_like(self.mask))
        with self.assertRaises(ValueError):compare_metrics({'v':a},{'v':b})
    def test_unequal_view_sets(self):
        x=line_metrics(self.ref,self.ref,self.mask)
        with self.assertRaises(ValueError):compare_metrics({'a':x},{'b':x})
    def test_bad_thresholds(self):
        with self.assertRaises(ValueError):line_metrics(self.ref,self.ref,self.mask,line_min=2,quiet_max=3)
    def test_weighted_pooling(self):
        a={'rgb':[10,100.],'line':[2,30.],'quiet':[3,9.],'line_sign':[2,1.]}
        b={'rgb':[20,600.],'line':[8,80.],'quiet':[7,7.],'line_sign':[8,2.]}
        self.assertAlmostEqual(aggregate([a,b])['rgb']['mean'],700/30)
    def test_view_regression(self):
        a=line_metrics(self.ref,self.ref,self.mask);b=line_metrics(self.ref,255-self.ref,self.mask)
        z=compare_metrics({'a':a,'b':b},{'a':b,'b':a})
        self.assertEqual(z['line']['delta'],0)
        self.assertGreater(z['line']['worst_view_regression'],0)
class TestFit(unittest.TestCase):
    def setUp(self):
        self.rgb=np.array([[0]*3,[255]*3,[90]*3,[110]*3,[130]*3],np.uint8)
        self.ids=np.array([[2,3,4],[2,3,4]])
        self.b=np.array([[1.,0,0],[0,1.,0]])
        self.t=np.array([[50]*3,[170]*3],np.uint8)
        self.w=np.ones(2);self.s=np.ones(5,bool);self.p=np.array([[0,1]],np.int64)
    def fit(self,**kwargs):
        d=dict(original=self.rgb,ids=self.ids,bary=self.b,target=self.t,weight=self.w,editable=self.s,pairs=self.p)
        d.update(kwargs)
        return fit_line_colors(**d)
    def test_edges_strengthen(self):
        a=self.fit(line_strength=0);b=self.fit(line_strength=3)
        self.assertGreater(int(b[3,0])-int(b[2,0]),int(a[3,0])-int(a[2,0]))
        np.testing.assert_array_equal(b[[0,1,4]],self.rgb[[0,1,4]])
    def test_scope(self):
        self.s[2]=False
        np.testing.assert_array_equal(self.fit()[2],self.rgb[2])
    def test_zero_blend(self):
        np.testing.assert_array_equal(self.fit(blend=0),self.rgb)
    def test_no_weight(self):
        np.testing.assert_array_equal(self.fit(weight=np.zeros(2)),self.rgb)
    def test_invalid_pair(self):
        with self.assertRaises(ValueError):self.fit(pairs=np.array([[0,2]]))
    def test_same_endpoint(self):
        with self.assertRaises(ValueError):self.fit(pairs=np.array([[1,1]]))
    def test_bad_strength(self):
        with self.assertRaises(ValueError):self.fit(line_strength=100)
    def test_bad_bary(self):
        b=self.b.copy();b[0,0]=2
        with self.assertRaises(ValueError):self.fit(bary=b)
    def test_invalid_weight(self):
        with self.assertRaises(ValueError):self.fit(weight=np.array([1.,-1.]))
    def test_zero_pairs(self):
        a=self.fit(pairs=np.empty((0,2),int))
        self.assertGreater(a[3,0],110)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):self.fit(ridge=np.nan)
if __name__=='__main__':unittest.main()
