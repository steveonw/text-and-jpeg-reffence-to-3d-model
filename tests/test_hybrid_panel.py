import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import unittest
import numpy as np
from hybrid_panel import edge_audit, shell_faces, signed_volume, grid_normals, normal_skins, vertex_normals, taper_thickness

def fixture(r=7,c=5):
    u,v=np.meshgrid(np.linspace(0,1,r),np.linspace(0,.8,c),indexing='ij')
    return np.stack((u,v,.12*np.sin(np.pi*u)*np.sin(np.pi*v)),axis=-1)

class TestHybridPanel(unittest.TestCase):
    def test_closed_positive(self):
        p=fixture();a,b,f=normal_skins(p,.03);q=np.concatenate((a.reshape(-1,3),b.reshape(-1,3)))
        self.assertEqual(len(f),4*(7*5-1))
        self.assertFalse(any(edge_audit(f).values()))
        self.assertGreater(signed_volume(q,f),0)
    def test_translation_and_reflection(self):
        p=fixture();a,b,f=normal_skins(p,.03)
        q=np.concatenate((a.reshape(-1,3),b.reshape(-1,3)))
        expected=signed_volume(q,f)
        a,b=a*[-1,1,1]+100,b*[-1,1,1]+100
        f=shell_faces(a,b);q=np.concatenate((a.reshape(-1,3),b.reshape(-1,3)))
        self.assertAlmostEqual(expected,signed_volume(q,f),places=12)
        self.assertFalse(any(edge_audit(f).values()))
    def test_thickness_and_midpoint(self):
        p=fixture();t=np.linspace(.02,.05,len(p))[:,None]
        a,b,f=normal_skins(p,t);n=grid_normals(p)
        np.testing.assert_allclose((a+b)/2,p,atol=1e-15)
        np.testing.assert_allclose(np.linalg.norm(a-b,axis=2),np.broadcast_to(t,p.shape[:2]),atol=1e-15)
        np.testing.assert_allclose(np.cross(a-b,n),0,atol=1e-15)
    def test_stitch_regression(self):
        p=fixture();a,b,f=normal_skins(p,.03);bad=f.copy()
        wall=2*(2*(7-1)+2*(5-1))
        bad[-wall:]=bad[-wall:, [0,2,1]]
        self.assertEqual(edge_audit(bad)['winding_conflicts'],wall)
        fixed=shell_faces(a,b)
        np.testing.assert_array_equal(np.sort(bad,axis=1),np.sort(fixed,axis=1))
    def test_normals(self):
        p=fixture();a,b,f=normal_skins(p,.03);q=np.concatenate((a.reshape(-1,3),b.reshape(-1,3)));orig=f.copy()
        n=vertex_normals(q,f);np.testing.assert_allclose(np.linalg.norm(n,axis=1),1);np.testing.assert_array_equal(f,orig)
    def test_invalid(self):
        p=fixture()
        for bad in (0,-1,np.inf,np.nan):
            with self.assertRaises(ValueError):normal_skins(p,bad)
        with self.assertRaises(ValueError):normal_skins(p*0,.03)
        with self.assertRaises(ValueError):shell_faces(p,p)
        with self.assertRaises(ValueError):shell_faces(p,p[:3])
    def test_width_limit(self):
        p=fixture();p[:,:,1]*=np.linspace(.1,1,len(p))[:,None]
        t=taper_thickness(p,.5)
        w=np.linalg.norm(p[:,0]-p[:,-1],axis=1)[:,None]
        self.assertTrue(np.all(t<=.15*w+1e-14));self.assertTrue(np.all(t>0))
        self.assertLess(t[0].max(),t[-1].max())
        a,b,f=normal_skins(p,t);self.assertFalse(any(edge_audit(f).values()))
    def test_taper_rigid_invariance(self):
        p=fixture();t=taper_thickness(p,.2)
        rotate=np.array([[0,0,1],[0,1,0],[-1,0,0]])
        np.testing.assert_allclose(taper_thickness(p@rotate.T+[3,2,1],.2),t,atol=1e-13)
    def test_invalid_taper_and_indices(self):
        p=fixture()
        for kw in (dict(width_fraction=0),dict(curvature_fraction=2)):
            with self.assertRaises(ValueError):taper_thickness(p,.1,**kw)
        with self.assertRaises(ValueError):vertex_normals(np.zeros((3,3)),[[0,1,9]])
    def test_minimal_grid(self):
        p=fixture(2,2);a,b,f=normal_skins(p,.03)
        self.assertEqual(len(f),12);self.assertFalse(any(edge_audit(f).values()))

if __name__=='__main__': unittest.main()
