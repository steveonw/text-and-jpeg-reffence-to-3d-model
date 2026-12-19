"""Synthetic-only checks of the geometry-locked RGB contract."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1]/'kit')]
import tempfile
import unittest
import numpy as np
from test_controlled_skinning_glb import fixture,raw_read,raw_write
from negative_space_ns27 import load_color,protect_extrema,candidate_bytes,export,audit_candidate,fit_colors,assess_region


class TestLock(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.p=Path(t.name)/'source.glb';self.o=Path(t.name)/'preview.glb'
        fixture(self.p);self.s=load_color(self.p)
        self.mask=np.array([False,False,False,True])
        self.rgb=self.s.rgb.copy();self.rgb[3]=[200,200,200]

    def test_export_exact(self):
        before=self.p.read_bytes()
        a=export(self.s,self.rgb,self.mask,self.o)
        self.assertEqual(a['rgb_bytes_changed'],3)
        self.assertEqual(a['non_rgb_bytes_changed'],0)
        self.assertFalse(a['authorized'])
        self.assertEqual(before,self.p.read_bytes())
        self.assertEqual(self.o.read_bytes(),candidate_bytes(self.s,self.rgb,self.mask))
        self.assertTrue(all(self.s.offset+12<=i<self.s.offset+15 for i,(x,y) in enumerate(zip(before,self.o.read_bytes())) if x!=y))

    def test_source_hash(self):
        with self.assertRaises(ValueError):load_color(self.p,'0'*64)

    def test_exclusive_export(self):
        export(self.s,self.rgb,self.mask,self.o)
        with self.assertRaises(FileExistsError):export(self.s,self.rgb,self.mask,self.o)

    def test_out_of_scope(self):
        self.rgb[0,1]=20
        with self.assertRaises(ValueError):candidate_bytes(self.s,self.rgb,self.mask)

    def test_non_rgb_tampering(self):
        export(self.s,self.rgb,self.mask,self.o)
        b=bytearray(self.o.read_bytes());b[self.s.offset-4]^=1;self.o.write_bytes(b)
        with self.assertRaises(ValueError):audit_candidate(self.s,self.o,self.mask)

    def test_alpha_tampering(self):
        export(self.s,self.rgb,self.mask,self.o)
        b=bytearray(self.o.read_bytes());b[self.s.offset+15]=254;self.o.write_bytes(b)
        with self.assertRaises(ValueError):audit_candidate(self.s,self.o,self.mask)

    def test_extrema(self):
        self.rgb[3,0]=0
        with self.assertRaises(ValueError):candidate_bytes(self.s,self.rgb,self.mask)

    def test_alias(self):
        d,b=raw_read(self.p);d['accessors'].append(dict(d['accessors'][3]));raw_write(self.p,d,b[:d['buffers'][0]['byteLength']])
        with self.assertRaises(ValueError):load_color(self.p)

    def test_overlap(self):
        d,b=raw_read(self.p);d['bufferViews'].append(dict(d['bufferViews'][3]));raw_write(self.p,d,b[:d['buffers'][0]['byteLength']])
        with self.assertRaises(ValueError):load_color(self.p)

    def test_metadata_tamper(self):
        export(self.s,self.rgb,self.mask,self.o);d,b=raw_read(self.o);d['asset']['generator']='changed'
        raw_write(self.o,d,b[:d['buffers'][0]['byteLength']])
        with self.assertRaises(ValueError):audit_candidate(self.s,self.o,self.mask)

    def test_wrong_scope_dtype(self):
        with self.assertRaises(ValueError):candidate_bytes(self.s,self.rgb,self.mask.astype(int))

    def test_anchors(self):
        s=protect_extrema(self.s.rgb,np.ones(4,bool))
        self.assertTrue(s[3]);self.assertFalse(s[:3].any())


class TestFit(unittest.TestCase):
    def setUp(self):
        self.c=np.array([[0]*3,[255]*3,[50]*3,[100]*3,[150]*3],np.uint8)
        self.i=np.array([[2,3,4],[2,3,4],[2,3,4]])
        self.b=np.eye(3)
        self.t=np.array([[90]*3,[110]*3,[180]*3])
        self.w=np.array([1.,1.,0.])
        self.scope=np.ones(5,bool)

    def fit(self,mode='ridge',**kwargs):
        args=dict(original=self.c,ids=self.i,bary=self.b,target=self.t,weight=self.w,editable=self.scope,mode=mode)
        args.update(kwargs)
        return fit_colors(**args)

    def test_recipes(self):
        for m in ('ridge','diagonal'):
            a=self.fit(m)
            self.assertGreater(a[2,0],50);self.assertGreater(a[3,0],100)
            np.testing.assert_array_equal(a[[0,1,4]],self.c[[0,1,4]])

    def test_no_support(self):
        np.testing.assert_array_equal(self.fit(weight=np.zeros(3)),self.c)

    def test_protected(self):
        self.scope[2]=False;np.testing.assert_array_equal(self.fit()[2],self.c[2])

    def test_bad_indices(self):
        self.i[0,0]=99
        with self.assertRaises(ValueError):self.fit()

    def test_bad_bary(self):
        self.b[0,0]=2
        with self.assertRaises(ValueError):self.fit()

    def test_bad_weight(self):
        self.w[0]=-1
        with self.assertRaises(ValueError):self.fit()

    def test_bad_recipe(self):
        with self.assertRaises(ValueError):self.fit('guess')

    def test_weighted_gate(self):
        a={'a':(20,10.),'b':(80,20.)};b={'a':(20,10.5),'b':(80,15.)}
        self.assertTrue(assess_region(a,b)['passes'])

    def test_view_regression_blocks(self):
        a={'a':(20,10.),'b':(80,20.)};b={'a':(20,11.),'b':(80,5.)}
        self.assertFalse(assess_region(a,b)['passes'])

    def test_support_mismatch(self):
        with self.assertRaises(ValueError):assess_region({'a':(20,10.)},{'a':(21,5.)})

    def test_zero_error_no_gain(self):
        self.assertFalse(assess_region({'a':(20,0.)},{'a':(20,0.)})['passes'])

    def test_small_gain_blocks(self):
        self.assertFalse(assess_region({'a':(20,10.)},{'a':(20,9.6)})['passes'])


if __name__=='__main__':unittest.main()
