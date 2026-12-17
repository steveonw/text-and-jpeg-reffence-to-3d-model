"""Small synthetic controls. No trained weights, held-out photos or reference PNGs."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
from r2_field import outline, sample, fuse, surface_volume
from r2_trials import RECIPES, CLAY, trim, shrink


class Field(unittest.TestCase):
    def test_zero_between_pixel_centers(self):
        f = outline([[0,0,1,1]])
        u = np.array([[1.,1.25,1.5,1.75,2.]])
        d, valid = sample(f,u,np.zeros_like(u),2,0)
        np.testing.assert_allclose(d,[[-.25,-.125,0,.125,.25]])
        self.assertTrue(valid.all())

    def test_sloped_edge(self):
        col,row = np.meshgrid(np.arange(12),np.arange(10))
        f = outline(col>=row)
        u,v = np.array([[2.,4.,6.]]),np.array([[2.5,4.5,6.5]])
        d,_ = sample(f,u,v,4,0)
        np.testing.assert_array_equal(d,0)
        self.assertTrue(np.all(sample(f,u+.25,v,4,0)[0]>0))
        self.assertTrue(np.all(sample(f,u-.25,v,4,0)[0]<0))

    def test_narrow_hole_and_thin_feature(self):
        image = np.ones((5,7),bool)
        image[:,2:5:2] = False
        f = outline(image)
        self.assertTrue(np.all(f[:,2]<0))
        self.assertTrue(np.all(f[:,3]>0))
        self.assertTrue(np.all(f[:,4]<0))

    def test_pixel_slack_and_scale(self):
        f = outline([[0,1]])
        zero = np.array([[0.]])
        self.assertAlmostEqual(sample(f,zero,zero,2,1.5)[0].item(),.5)
        self.assertAlmostEqual(sample(f,zero,zero,10,1.5)[0].item(),.1)

    def test_outside_abstains(self):
        x = np.array([[-1.,-.49,0,1.,1.49,2.]])
        _, seen = sample(outline([[0,1]]),x,np.zeros_like(x),4,0)
        np.testing.assert_array_equal(seen, [[False,True,True,True,True,False]])

    def test_constant_crop(self):
        for value in (True,False):
            f = outline(np.full((5,7),value))
            self.assertTrue(np.all(f==f[0,0]))
            self.assertEqual(f[0,0]>0,value)

    def votes(self, positions, miss=0, chunk=2):
        def project(k, slab):
            u = np.full((5,2,1),positions[k],float)[slab]
            return u, np.zeros_like(u), None
        views=[(i,np.array([[0,1]]),1.) for i in range(len(positions))]
        return fuse((5,2,1),views,project,.1,0,miss,chunk)

    def test_contradictions_and_unknowns(self):
        self.assertTrue(np.all(self.votes([1,0,1])<0))
        self.assertTrue(np.all(self.votes([1,0,1],1)>0))
        self.assertTrue(np.all(self.votes([0,1,0],1)<0))
        self.assertTrue(np.all(self.votes([1,9])>0))
        self.assertTrue(np.all(self.votes([8,9])<0))
        self.assertTrue(np.all(self.votes([1,9],1)<0))

    def test_chunk_and_order_independence(self):
        for n in (0,1,2):
            a = self.votes([0,.3,.9,1], n, 1)
            b = self.votes([1,.9,0,.3], n, 12)
            np.testing.assert_array_equal(a,b)

    def test_cut_overrides_silhouette(self):
        f = np.array([[[.02,-.01,.04]]])
        v = surface_volume(f,np.array([[[False,False,True]]]),.1)
        np.testing.assert_allclose(v[2,2,2:5],[-.5,-.1,.4])
        self.assertTrue(np.all(v[0]<0))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            outline([])
        with self.assertRaises(ValueError):
            self.votes([1,1],2)
        with self.assertRaises(ValueError):
            sample(np.ones((1,1)),np.zeros(1),np.zeros(1),0,1)

    def test_recipe_separation(self):
        self.assertEqual(RECIPES["eight"][1],"1-8")
        self.assertNotIn("--depth",RECIPES["eight"]+RECIPES["head"])
        self.assertIn(CLAY, RECIPES["body"])
        self.assertEqual(CLAY,"1:19,2:20,3:21,4:22,5:23,6:24,7:25,8:26")
        self.assertNotIn("holdout",str(RECIPES))

    def test_overlap_and_original_offsets(self):
        a = np.array([[0,.846,0],[.1,.846,0],[0,.846,.1]],dtype="f4")
        data = dict(V=a,C=a,F=np.array([[0,1,2]]))
        for body in [True,False]:
            v,f,_ = trim(data,body)
            self.assertEqual(len(f),1)
            step = .5/400+1.5/1090 if body else .5/1200+1.5/5362.8
            np.testing.assert_allclose(np.linalg.norm(shrink(v,f,np.full(3,not body))-v,axis=1),
                                       step,atol=5e-8)
