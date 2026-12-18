import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import unittest
import numpy as np
from region_skinning import NAMES,PARENTS,RegionConfig,region_weights,distance_weights,deformation_metrics
from controlled_skinning import transforms,axis_angle,skin,audit_weights

def fixture():
    j=np.array([[0,.5,0],[0,.6,0],[0,.72,0],[0,.82,0],[0,.85,0],
                [.10,.77,0],[.18,.65,0],[.28,.54,0],[-.10,.77,0],[-.18,.65,0],[-.28,.54,0],
                [.05,.5,0],[.08,.3,0],[.09,.08,0],[-.05,.5,0],[-.08,.3,0],[-.09,.08,0]])
    ends=np.array([[.32,.48,0],[-.32,.48,0],[.09,.03,.07],[-.09,.03,.07]])
    cfg=RegionConfig((.085,.13),(.44,.46),(.805,.83),(.47,.56),(.012,.05),(.445,.50),(.025,.05),(.03,.04,.009,.009),(.036,.018),(.045,.028))
    v=np.array([[0,.94,0],[.32,.49,0],[-.32,.49,0],[.09,.03,.07],[-.09,.03,.07],
                [0,.68,-.10],[0,.66,0],[.18,.65,0],[.08,.3,0],[.10,.77,0]])
    a=np.zeros(len(v));a[5]=1
    return v,j,ends,cfg,a
class Region(unittest.TestCase):
    def test_normalized_partition(self):
        v,j,e,c,a=fixture();w,r=region_weights(v,j,e,c,a);self.assertTrue(audit_weights(w)['valid']);self.assertLessEqual((w>0).sum(1).max(),4)
        self.assertEqual(r['vertices_truncated'],0)
    def test_anchors(self):
        v,j,e,c,a=fixture();w,_=region_weights(v,j,e,c,a)
        for i,name in enumerate(['head','wrist.L','wrist.R','ankle.L','ankle.R','chest']):
            self.assertAlmostEqual(w[i,NAMES.index(name)],1)
    def test_elbow_and_knee_transition(self):
        v,j,e,c,a=fixture();w,_=region_weights(v,j,e,c,a)
        for i,n in [(7,6),(8,12)]:
            self.assertAlmostEqual(w[i,n],.5);self.assertAlmostEqual(w[i,n-1],.5)
    def test_isolated_elbow(self):
        v,j,e,c,a=fixture();w,_=region_weights(v,j,e,c,a);r=np.repeat(np.eye(3)[None],len(j),axis=0);r[6]=axis_angle([0,0,1],.6)
        m,_=transforms(j,PARENTS,r);p=skin(v,w,m)
        self.assertGreater(np.linalg.norm(p[1]-v[1]),.01);self.assertTrue(np.allclose(p[[0,2,3,4,5,6]],v[[0,2,3,4,5,6]],atol=1e-12))
    def test_baseline(self):
        v,j,e,c,a=fixture();w,_=distance_weights(v,j,e,.02);self.assertTrue(audit_weights(w)['valid']);self.assertLessEqual((w>0).sum(1).max(),4)
        self.assertTrue(np.any(w[5]!=region_weights(v,j,e,c,a)[0][5]))
    def test_invalid(self):
        v,j,e,c,a=fixture();a[0]=2
        with self.assertRaises(ValueError):region_weights(v,j,e,c,a)
        with self.assertRaises(ValueError):distance_weights(v,j,e,0)
        with self.assertRaises(ValueError):region_weights(v,j,e[:2],c)
    def test_rigid_face_metrics(self):
        v=np.array([[0.,0,0],[1,0,0],[0,1,0]]);f=np.array([[0,1,2]]);w=np.ones((3,1));m=np.eye(4)[None];m[0,:3,:3]=axis_angle([1,0,0],1.5)
        p=skin(v,w,m);r=deformation_metrics(v,p,f,w,m)
        self.assertEqual(r['edges_severe'],0);self.assertEqual(r['normal_flip_proxy'],0);self.assertAlmostEqual(r['area_ratio_p99'],1)
if __name__=='__main__':unittest.main()

class Relax(unittest.TestCase):
    def test_support_and_rigid_anchors(self):
        from region_skinning import relax_weights
        v=np.array([[0.,0,0],[.01,0,0],[1,0,0],[0,1,0]])
        f=np.array([[0,1,3],[1,2,3]])
        w=np.array([[1.,0,0],[.1,.9,0],[0,1,0],[0,0,1]])
        out,r=relax_weights(v,f,w,iterations=3,edge_floor=.001)
        self.assertTrue(np.array_equal(out[[0,2,3]],w[[0,2,3]]))
        self.assertTrue(np.all(out[w==0]==0));self.assertTrue(np.allclose(out.sum(1),1));self.assertGreater(r['changed_rows'],0)
        self.assertTrue(np.array_equal(w[1],[.1,.9,0]))
    def test_explicit_lock_and_bad_input(self):
        from region_skinning import relax_weights
        v=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        f=np.array([[0,1,2]])
        w=np.array([[.5,.5],[1.,0],[0,1.]])
        out,_=relax_weights(v,f,w,locked=np.ones(3,bool));self.assertTrue(np.array_equal(out,w))
        with self.assertRaises(ValueError):relax_weights(v,f,w,locked=np.ones(3,int))
