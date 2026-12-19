import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import numpy as np
from negative_space_ns25 import triage, summarize, probe, axis_groups

class TestNS25(unittest.TestCase):
    def setUp(self):
        self.ref=np.zeros((31,31),bool); self.ref[4:27,4:27]=True
        self.rgb=np.zeros((31,31,3),np.uint8); self.window=np.ones_like(self.ref)
    def test_equal(self):
        t=triage(self.ref,[self.ref,self.ref]); self.assertFalse(t.excess.any() or t.missing.any())
    def test_extra_bridge(self):
        r=self.ref.copy();r[10:21,11:20]=False
        t=triage(self.ref,[r,r],2);self.assertEqual(t.excess.sum(),35);self.assertFalse(t.missing.any())
    def test_missing(self):
        p=self.ref.copy();p[10:21,11:20]=False
        t=triage(p,[self.ref,self.ref],2);self.assertEqual(t.missing.sum(),35)
        z=np.where(p,1.,np.nan)
        self.assertIsNone(probe(t,z,15,15)["source_visible_depth"])
        self.assertIsNone(probe(t,z,15,15)["target_depth"])
    def test_paint_ambiguity(self):
        r=self.ref.copy();r[10:21,11:20]=False
        t=triage(self.ref,[r,self.ref],2);self.assertFalse(t.excess.any());self.assertEqual(t.uncertain[10:21,11:20].sum(),99)
    def test_one_pixel_shift(self):
        p=np.roll(self.ref,1,axis=1)
        self.assertTrue(triage(p,[self.ref,self.ref],0).excess.any())
        self.assertFalse(triage(p,[self.ref,self.ref],1).excess.any())
    def test_unavailable(self):
        r=self.ref.copy();r[10:21,11:20]=False;a=np.ones_like(r);a[10:21,11:20]=False
        t=triage(self.ref,[r,r],2,available=a);self.assertFalse(t.excess.any())
    def test_no_false_edge(self):
        p=np.ones_like(self.ref);r=np.zeros_like(p)
        self.assertEqual(triage(p,[r,r],2).excess.sum(),27*27)
    def test_all_unknown(self):
        t=triage(self.ref,[self.ref,self.ref],2,available=np.zeros_like(self.ref));self.assertFalse(t.appearance.any() or t.excess.any() or t.missing.any())
    def test_color_not_geometry(self):
        t=triage(self.ref,[self.ref,self.ref]);s=summarize(t,self.window,self.rgb,self.rgb+100)
        self.assertEqual(s["rgb_mae"],100.);self.assertEqual(s["excess"],0);self.assertFalse(s["authorized"])
    def test_source_probe(self):
        r=self.ref.copy();r[10:21,11:20]=False;t=triage(self.ref,[r,r])
        w=probe(t,np.where(self.ref,.123,np.nan),15,15);self.assertEqual(w["source_visible_depth"],.123);self.assertIsNone(w["target_depth"]);self.assertFalse(w["authorized"])
    def test_axis_groups(self):
        self.assertEqual(axis_groups([[0,0,1],[0,0,-1],[1,0,0],[0,0,1]]),[[0,1,3],[2]])
    def test_bad_direction(self):
        with self.assertRaises(ValueError):axis_groups([[1,0,1]])
    def test_bad_inputs(self):
        for p,m,t in [(self.ref,[self.ref],2),(self.ref,[self.ref,self.ref],-1),(self.ref,[self.ref,self.ref],True),(self.ref.astype(int),[self.ref,self.ref],2),(self.ref,[self.ref,self.ref[:2]],2)]:
            with self.subTest(t=t):
                with self.assertRaises(ValueError):triage(p,m,t)
    def test_bad_depth(self):
        t=triage(self.ref,[self.ref,self.ref])
        with self.assertRaises(ValueError):probe(t,np.zeros_like(self.rgb[:,:,0]),15,15)
    def test_monotone(self):
        r=self.ref.copy();r[10:21,11:20]=False
        last=triage(self.ref,[r,r],0).excess
        for k in (1,2,4):
            p=triage(self.ref,[r,r],k).excess;self.assertFalse((p&~last).any());last=p

if __name__=="__main__":unittest.main()
