import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from fixture_views import N,calibration,project,write
from visual_diagnostics import (ANCHORS,registration,warp,rendered,compare_view,inspect_pair,triangle_quality,mesh_demo,load_case,world,screen)

def anchors(scale=1,shift=(0,0)):
    return [dict(canonical_xy=p.tolist(),source_xy=(scale*p+shift).tolist()) for p in ANCHORS]

class Registration(unittest.TestCase):
    def test_integer_translation(self):
        r=registration(anchors(1,(3,-4)));self.assertEqual(r['translation'],[3,-4]);self.assertEqual(r['tolerance'],0)
    def test_scale(self):
        r=registration(anchors(1.1,(-3,-3)));self.assertAlmostEqual(r['scale'],1.1);self.assertEqual(r['tolerance'],1)
    def test_missing(self):
        self.assertEqual(registration(anchors()[:2])['status'],'unregistered')
    def test_inconsistent(self):
        a=anchors();a[3]['source_xy'][0]+=4;self.assertEqual(registration(a)['status'],'unregistered')
    def test_duplicate(self):
        a=anchors();a[3]=a[2];self.assertEqual(registration(a)['status'],'unregistered')
    def test_nonfinite(self):
        a=anchors();a[1]['source_xy'][0]=float('nan');self.assertEqual(registration(a)['status'],'unregistered')
    def test_out_of_scale(self):
        self.assertEqual(registration(anchors(1.3))['status'],'unregistered')
    def test_warp_exact_unknown_crop(self):
        r=registration(anchors(1,(3,0)));m=np.zeros((N,N),np.uint8);m[:,23:33]=255
        rgb=np.stack([m]*3,-1);a,b,valid=warp(rgb,m,r)
        self.assertTrue((b[:,20:30]==255).all());self.assertTrue((b[:,-3:]==128).all());self.assertFalse(valid[:,-3:].any())
    def test_unregistered_unknown(self):
        m=np.zeros((N,N),np.uint8);rgb=np.stack([m]*3,-1)
        _,b,valid=warp(rgb,m,registration([]));self.assertTrue((b==128).all());self.assertFalse(valid.any())

class Diagnostic(unittest.TestCase):
    def setUp(self):
        self.b=np.zeros((N,)*3,bool);self.b[20:44,20:44,20:44]=True
    def views(self,truth):
        return {v:(rendered(project(truth,v)),(project(truth,v)>0).astype('u1')*255,anchors()) for v in ('z+','z-')}
    def test_clean_no_visual_hints(self):
        r,n=inspect_pair(self.b,self.views(self.b))
        self.assertEqual(n,0)
        for v,row in r.items():
            self.assertFalse(row['flags']['triage'].any());self.assertFalse(row['summary']['authorizes_edits'])
    def test_missing_geometry_outline(self):
        t=self.b.copy();t[44:47,26:29,26:29]=True
        r,n=inspect_pair(self.b,self.views(t))
        self.assertEqual(n,0);self.assertEqual(r['z+']['flags']['outline'].sum(),9)
        self.assertEqual(r['z-']['flags']['outline'].sum(),9)
    def test_conflict_suppresses_both(self):
        t=self.b.copy();views=self.views(t)
        rgb,m,a=views['z+'];m[30,10]=255
        r,n=inspect_pair(self.b,views)
        self.assertEqual(n,1);self.assertTrue(r['z+']['flags']['conflict'][30,10])
        self.assertEqual(r['z-']['flags']['conflict'].sum(),1)
        self.assertFalse(r['z+']['flags']['triage'][30,10])
    def test_unknown_is_not_negative(self):
        views=self.views(self.b);rgb,m,a=views['z+'];m[30,30]=128
        r,n=inspect_pair(self.b,views);self.assertEqual(n,0)
        self.assertTrue(r['z+']['flags']['unavailable'][30,30]);self.assertFalse(r['z+']['flags']['triage'][30,30])
    def test_one_bad_view_other_preserved(self):
        t=self.b.copy();t[44:47,26:29,26:29]=True
        views=self.views(t);rgb,m,a=views['z+'];views['z+']=(rgb,m,[])
        r,n=inspect_pair(self.b,views);self.assertFalse(r['z+']['flags']['triage'].any());self.assertEqual(r['z-']['flags']['outline'].sum(),9)
    def test_paint_is_not_outline(self):
        views=self.views(self.b);rgb,m,a=views['z+'];rgb[25:32,25:32]=[150,50,120]
        r,n=inspect_pair(self.b,views);self.assertFalse(r['z+']['flags']['outline'].any());self.assertTrue(r['z+']['flags']['chroma'].any())
    def test_hidden_cavity_same_outputs(self):
        t=self.b.copy();t[26:29,26:29,26:29]=False
        r,n=inspect_pair(self.b,self.views(t));q,_=inspect_pair(self.b,self.views(self.b))
        for v in r:
            for f in r[v]['flags']:np.testing.assert_array_equal(r[v]['flags'][f],q[v]['flags'][f])
            self.assertEqual(r[v]['requests'],q[v]['requests'])
    def test_followup_quota_and_immutable_grid(self):
        orig=self.b.copy();r,n=inspect_pair(self.b,self.views(self.b))
        np.testing.assert_array_equal(self.b,orig)
        for v,row in r.items():
            for p,qs in row['requests'].items():
                for q,xy in qs.items():self.assertEqual(len(set(map(tuple,xy))),int(q))
    def test_opposite_coordinate_roundtrip(self):
        a=np.arange(N*N).reshape(N,N)
        for v in ('x+','x-','y+','y-','z+','z-'):np.testing.assert_array_equal(screen(world(a,v),v),a)
    def test_resampled_boundary_uncertain(self):
        d=project(self.b,'z+');rgb=rendered(d);m=(d>0).astype('u1')*255
        # Translation is fractional; raw outline has a one-pixel strip.
        m[:,20]=0
        flags,r,_,_,_=compare_view(d,rgb,m,anchors(1,(.1,0)))
        self.assertFalse(flags['outline'].any());self.assertTrue(flags['edge_uncertain'].any())
    def test_case_strict_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);np.save(p/'candidate.npy',self.b);cams={}
            for v,(rgb,m,a) in self.views(self.b).items():
                Image.fromarray(rgb).save(p/f'{v}-rgb.png');Image.fromarray(m).save(p/f'{v}-mask.png')
                cams[v]=dict(calibration=calibration(v),anchors=a)
            write(p/'reference.json',dict(version=1,cameras=cams));load_case(p)
            cams['z+']['calibration']=calibration('z-');write(p/'reference.json',dict(version=1,cameras=cams))
            with self.assertRaises(ValueError):load_case(p)
    def test_reject_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);np.save(p/'candidate.npy',self.b);cams={}
            for v,(rgb,m,a) in self.views(self.b).items():
                Image.fromarray(rgb).save(p/f'{v}-rgb.png');Image.fromarray(m).save(p/f'{v}-mask.png');cams[v]=dict(calibration=calibration(v),anchors=a)
            write(p/'reference.json',dict(version=1,cameras=cams));(p/'truth.npy').touch()
            with self.assertRaises(ValueError):load_case(p)

class Mesh(unittest.TestCase):
    def test_same_surface_sliver(self):
        m=mesh_demo();self.assertEqual(m['normal']['slivers'],0);self.assertEqual(m['same_surface_sliver']['slivers'],1)
    def test_shifted_good_triangles(self):
        m=mesh_demo();self.assertEqual(m['normal']['quality'],m['shifted_surface']['quality'])
    def test_degenerate(self):
        r=triangle_quality([[0,0,0],[1,0,0],[2,0,0]],np.array([[0,1,2]]));self.assertTrue(r['degenerate'][0]);self.assertEqual(r['quality'][0],0)
    def test_bad_indices(self):
        with self.assertRaises(ValueError):triangle_quality([[0,0,0],[1,0,0],[2,0,0]],np.array([[0,1,3]]))

if __name__=='__main__':unittest.main()
