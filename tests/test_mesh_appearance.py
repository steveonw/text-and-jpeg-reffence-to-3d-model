import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import unittest
import numpy as np
from mesh_appearance import Mesh,Guide,mesh,digest,refine,paint,audit,_split


def box(offset=(0,0,0), size=(1,1,.5)):
    x,y,z=size
    v=np.array([[0,0,0],[x,0,0],[x,y,0],[0,y,0],[0,0,z],[x,0,z],[x,y,z],[0,y,z]],float)+offset
    f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return mesh(v,f,np.full_like(v,.35))


def guide(name='front', color=None, valid=None, reverse=False):
    h=w=96;y,x=np.indices((h,w));rgb=np.full((h,w,3),.35)
    if color is None:
        rgb[:,:,0]=np.where((x//8)%2,.85,.15);rgb[:,:,1]=np.where((y//12)%2,.75,.25);rgb[:,:,2]=.4
    else:rgb[:]=color
    if valid is None:valid=np.ones((h,w),bool)
    return Guide(name,rgb,valid,(0,0,0),(1,0,0),(0,1,0),(0,0,-1 if reverse else 1),64,(16,16))


def selected(m):return np.isclose(m.positions[:,2],.5)
def front_faces(m):return np.all(selected(m)[m.faces],axis=1)


class Refine(unittest.TestCase):
    def test_all_masks_preserve_area_and_winding(self):
        p=np.array([[0,0],[1,0],[0,1],[.5,0],[.5,.5],[0,.5]])
        for mask in range(8):
            with self.subTest(mask=mask):
                f=np.array(_split(0,1,2,3 if mask&1 else -1,4 if mask&2 else -1,5 if mask&4 else -1))
                a=p[f[:,1]]-p[f[:,0]];b=p[f[:,2]]-p[f[:,0]]
                area=(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2
                self.assertTrue((area>0).all());self.assertAlmostEqual(area.sum(),.5)
                self.assertEqual(len(f),1+mask.bit_count())
    def test_shared_edges_and_provenance(self):
        m=box();e=refine(m,front_faces(m),.12)
        self.assertGreater(len(e.after.faces),len(m.faces))
        self.assertTrue(np.array_equal(m.positions,e.after.positions[:8]))
        a,b=audit(m.positions,m.faces),audit(e.after.positions,e.after.faces)
        for k in ('components','euler','boundary','nonmanifold','winding','duplicate','zero_area'):self.assertEqual(a[k],b[k])
        self.assertAlmostEqual(a['area'],b['area']);self.assertAlmostEqual(a['volume'],b['volume'])
        for i,tri in enumerate(e.after.faces):
            p=m.positions[m.faces[e.parent_face[i]]];q=e.after.positions[tri];n=np.cross(p[1]-p[0],p[2]-p[0]);self.assertTrue(np.allclose((q-p[0])@n,0))
            w=np.linalg.lstsq((p[1:]-p[0]).T,(q-p[0]).T,rcond=None)[0].T
            self.assertTrue((w>=-1e-9).all());self.assertTrue((w.sum(1)<=1+1e-9).all())
        t=e.after.positions[e.after.faces[np.isin(e.parent_face,np.flatnonzero(front_faces(m)))]]
        self.assertLessEqual(np.linalg.norm(t[:,[1,2,0]]-t,axis=2).max(),.12)
    def test_budget_is_atomic(self):
        m=box();before=digest(m)
        with self.assertRaisesRegex(ValueError,'budget'):refine(m,front_faces(m),.01,face_budget=20)
        self.assertEqual(digest(m),before)
    def test_pass_limit(self):
        m=box()
        with self.assertRaisesRegex(ValueError,'pass limit'):refine(m,front_faces(m),.01,passes=0)
    def test_empty_noop(self):
        m=box();e=refine(m,np.zeros(len(m.faces),bool),.001)
        self.assertEqual(e.before_hash,e.after_hash)
    def test_replay_and_rollback(self):
        m=box();a=refine(m,front_faces(m),.15);b=refine(m,front_faces(m),.15)
        self.assertEqual(a.after_hash,b.after_hash);self.assertEqual(digest(a.rollback(a.after)),digest(m))
        wrong=mesh(a.after.positions,a.after.faces,np.ones_like(a.after.rgb))
        with self.assertRaisesRegex(ValueError,'modified'):a.rollback(wrong)
    def test_bad_inputs(self):
        m=box()
        for f in [m.faces.astype(float),m.faces[:11],np.concatenate([m.faces,m.faces[:1]]),m.faces.copy()*100]:
            with self.assertRaises(ValueError):mesh(m.positions,f,m.rgb)
        with self.assertRaises(ValueError):refine(m,np.ones(len(m.faces),int),.1)
        with self.assertRaises(ValueError):mesh(m.positions,m.faces,np.full_like(m.rgb,np.nan))


class Paint(unittest.TestCase):
    def setUp(self):
        m=box();self.m=refine(m,front_faces(m),.12).after
        self.sel=selected(self.m)
    def test_geometry_identity(self):
        m=self.m;e=paint(m,self.sel,[guide()])
        self.assertGreater(e.report['changed'],0)
        self.assertTrue(np.array_equal(m.positions,e.after.positions));self.assertTrue(np.array_equal(m.faces,e.after.faces))
        self.assertTrue(np.array_equal(m.rgb[~self.sel],e.after.rgb[~self.sel]))
        self.assertEqual(digest(e.rollback(e.after)),digest(m))
    def test_consistent(self):
        e=paint(self.m,self.sel,[guide('a',(.6,.2,.4)),guide('b',(.62,.22,.42))])
        self.assertEqual(e.report['conflicts'],0);self.assertGreater(e.report['accepted'],0)
        vals=e.after.rgb[np.any(e.after.rgb!=self.m.rgb,axis=1)]
        self.assertTrue(np.allclose(vals,[.61,.21,.41]))
    def test_conflict(self):
        e=paint(self.m,self.sel,[guide('a',(1,0,0)),guide('b',(0,1,0))])
        self.assertGreater(e.report['conflicts'],0);self.assertEqual(e.before_hash,e.after_hash)
    def test_invalid_mask(self):
        e=paint(self.m,self.sel,[guide(valid=np.zeros((96,96),bool))])
        self.assertEqual(e.report['unobserved'],self.sel.sum());self.assertEqual(e.before_hash,e.after_hash)
    def test_grazing_away(self):
        e=paint(self.m,self.sel,[guide(reverse=True)])
        self.assertEqual(e.before_hash,e.after_hash);self.assertEqual(e.report['guides']['front']['grazing'],self.sel.sum())
    def test_outside(self):
        g=guide();g=Guide(g.name,g.rgb,g.valid,g.origin,g.right,g.down,g.toward,g.scale,(-800,-800))
        e=paint(self.m,self.sel,[g]);self.assertEqual(e.before_hash,e.after_hash)
    def test_hidden_forward_surface(self):
        # Another closed box obscures a forward-facing patch. Visibility must
        # reject it even when the reference mask and normal say foreground.
        m=self.m;b=box((0,0,1),(1,1,.2));both=mesh(np.concatenate([m.positions,b.positions]),np.concatenate([m.faces,b.faces+len(m.positions)]),np.concatenate([m.rgb,b.rgb]))
        sel=np.r_[self.sel,np.zeros(len(b.positions),bool)]
        e=paint(both,sel,[guide()]);self.assertEqual(e.before_hash,e.after_hash)
        self.assertGreater(e.report['guides']['front']['occluded_or_unresolved'],0);self.assertEqual(e.report['guides']['front']['occluded_or_unresolved']+e.report['guides']['front']['grazing'],e.report['selected'])
    def test_bad_guide_and_replay(self):
        g=guide();bad=Guide('bad',g.rgb,g.valid,g.origin,(2,0,0),g.down,g.toward,g.scale,g.centre)
        with self.assertRaises(ValueError):paint(self.m,self.sel,[bad])
        with self.assertRaises(ValueError):paint(self.m,self.sel,[g,g])
        a=paint(self.m,self.sel,[g]);b=paint(self.m,self.sel,[g]);self.assertEqual(a.after_hash,b.after_hash)
        with self.assertRaises(ValueError):a.rollback(self.m)
    def test_strength_zero(self):
        e=paint(self.m,self.sel,[guide()],strength=0);self.assertEqual(e.before_hash,e.after_hash)


if __name__=='__main__': unittest.main()
