import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import numpy as np
from render_brush import FitView,brush,eligible_vertices,face_guard,score_gate,score_mesh,search,residual_handles
from hybrid_stage import view_score

def project(p):return p.copy()
def make_view(target,roi=None,name="F"):
    return FitView(name,target,np.ones_like(target) if roi is None else roi,project,np.eye(3),1.)
class TestRenderBrush(unittest.TestCase):
 def setUp(self):
    self.p=np.array([[.1,.1,0],[.2,.1,0],[.1,.2,0],[.9,.9,0]],dtype='f4')
    self.f=np.array([[0,1,2],[1,3,2]],dtype='u4')
    self.bounds=[[-.2,-.2,-.2],[.5,.5,.5]]
 def test_eligibility_protects_boundary_faces(self):
    np.testing.assert_array_equal(eligible_vertices(self.p,self.f,self.bounds),[True,False,False,False])
 def test_compact_brush(self):
    e=eligible_vertices(self.p,self.f,self.bounds)
    q=brush(self.p,self.p,e,self.bounds,self.p[0],[0,0,1],.3,.02,.03)
    np.testing.assert_array_equal(q[1:],self.p[1:]);self.assertAlmostEqual(float(q[0,2]),.02,places=6)
 def test_displacement_cap(self):
    e=eligible_vertices(self.p,self.f,self.bounds)
    self.assertIsNone(brush(self.p,self.p,e,self.bounds,self.p[0],[0,0,1],.3,.2,.03))
 def test_zero_direction(self):
    with self.assertRaises(ValueError):brush(self.p,self.p,np.ones(4,bool),self.bounds,self.p[0],[0,0,0],.3,.02,.03)
 def test_scope_fade(self):
    p=np.array([[.49,0,0]],dtype='f4')
    q=brush(p,p,np.ones(1,bool),self.bounds,p[0],[1,0,0],.2,.04,.05)
    self.assertLess(float(q[0,0]),.5)
 def test_face_flip(self):
    q=self.p.copy();q[0]=[.4,.4,0];self.assertFalse(face_guard(self.p,q,self.f))
 def test_face_collapse(self):
    q=self.p.copy();q[0]=q[1];self.assertFalse(face_guard(self.p,q,self.f))
 def test_small_face_move(self):
    q=self.p.copy();q[0,2]=.01;self.assertTrue(face_guard(self.p,q,self.f))
 def test_gap_compatibility(self):
    t=np.zeros((10,10),bool);t[2:8,2:8]=True;t[4:6,4:6]=False
    roi=np.ones_like(t);a=t.copy();a[4,4]=True
    r=make_view(t,roi).score(a);s=view_score(t,a,roi)
    self.assertEqual(r,{k:s[k] for k in r})
 def test_mask_validation(self):
    with self.assertRaises(ValueError):make_view(np.zeros((5,5),bool))
    with self.assertRaises(ValueError):make_view(np.ones((5,5),np.uint8))
 def test_invalid_camera(self):
    with self.assertRaises(ValueError):FitView('F',np.ones((5,5),bool),np.ones((5,5),bool),project,np.zeros((3,3)),1)
 def test_gate(self):
    a={'F':dict(roi_iou=.8,iou=.9,covered_gap_pixels=2)}
    b={'F':dict(roi_iou=.81,iou=.9,covered_gap_pixels=1)}
    self.assertTrue(score_gate(a,a,b,min_gain=.001,roi_tolerance=.001,whole_tolerance=.001))
 def test_gap_veto(self):
    a={'F':dict(roi_iou=.8,iou=.9,covered_gap_pixels=2)}
    b={'F':dict(roi_iou=.99,iou=.99,covered_gap_pixels=3)}
    self.assertFalse(score_gate(a,a,b,min_gain=.001,roi_tolerance=.001,whole_tolerance=.001))
 def test_previous_gap_cannot_regress(self):
    a={'F':dict(roi_iou=.8,iou=.9,covered_gap_pixels=2)}
    b={'F':dict(roi_iou=.81,iou=.9,covered_gap_pixels=1)}
    c={'F':dict(roi_iou=.9,iou=.9,covered_gap_pixels=2)}
    self.assertFalse(score_gate(a,b,c,min_gain=.001,roi_tolerance=.001,whole_tolerance=.001))
 def test_gate_no_gain(self):
    a={'F':dict(roi_iou=.8,iou=.9,covered_gap_pixels=2)}
    self.assertFalse(score_gate(a,a,a,min_gain=.001,roi_tolerance=.001,whole_tolerance=.001))
 def test_gate_per_camera(self):
    a={k:dict(roi_iou=.8,iou=.9,covered_gap_pixels=2) for k in ['F','B']}
    b={'F':dict(roi_iou=.99,iou=.99,covered_gap_pixels=2),'B':dict(roi_iou=.79,iou=.9,covered_gap_pixels=2)}
    self.assertFalse(score_gate(a,a,b,min_gain=.001,roi_tolerance=.001,whole_tolerance=.001))
 def test_render_depth_not_target(self):
    m=np.zeros((8,8),bool);m[2:5,2:5]=True;v=make_view(m)
    a,z,t=score_mesh(self.p,self.f,[v],lambda p,f,shape:np.where(m,42.,-np.inf))
    self.assertEqual(a['F']['iou'],1);self.assertEqual(z['F'][3,3],42)
 def test_occluded_handle_refused(self):
    t=np.zeros((12,12),bool);t[2:10,2:10]=True
    mask=np.zeros_like(t);mask[4:8,4:8]=True;v=make_view(t)
    p=np.array([[4.2,5.1,-1.],[4.2,5.1,1.]])
    h=residual_handles(p,np.ones(2,bool),[v],{'F':np.where(mask,1.,-np.inf)},limit=3)
    self.assertTrue(h);self.assertEqual([k['vertex'] for k in h],[1])
 def test_clean_search_stops(self):
    m=np.zeros((8,8),bool);m[2:5,2:5]=True;v=make_view(m)
    q,r=search(self.p,self.f,self.bounds,[v],lambda p,f,shape:np.where(m,0.,-np.inf),lambda p:True)
    np.testing.assert_array_equal(q,self.p);self.assertEqual(r['accepted'],0)
 def test_global_and_balanced_handle_policy(self):
    t=np.zeros((12,12),bool);t[2:10,2:10]=True
    m=np.zeros_like(t);m[4:8,4:8]=True
    p=np.array([[4.2,5.1,1.],[7.2,5.1,1.]])
    vs=[make_view(t,name=name) for name in ['F','B']]
    z={v.name:np.where(m,1.,-np.inf) for v in vs}
    for policy in ['global','balanced']:
     h=residual_handles(p,np.ones(2,bool),vs,z,limit=2,policy=policy)
     self.assertEqual(len(h),2);self.assertTrue(all(np.isfinite(x['direction']).all() for x in h))
if __name__=='__main__':unittest.main()
