import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import numpy as np
from PIL import Image,ImageDraw
from view_registration import Camera,DEFAULT_LIMITS,ZERO,fixed_regions,local_roi,masked_iou,check_gate,fit_camera,route,corners
class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.cam=Camera(25.,(0,.5,0),(256.,256.),432.,(512,512))
        self.bounds=[[[-.395,.215,-.125],[-.215,.365,.115]],[[.215,.215,-.125],[.395,.365,.115]]]
    def test_axes(self):
        a=self.cam.axes([10,3,2,.01,.02,.01]);np.testing.assert_allclose(a@a.T,np.eye(3),atol=1e-10)
    def test_center_projection(self):
        np.testing.assert_allclose(self.cam.project([[0,.5,0]])[0,:2],[256,256])
    def test_translation(self):
        a=self.cam.project([[0,.5,0]],[0,0,0,.01,-.02,0]);np.testing.assert_allclose(a[0,:2],[260.32,247.36],atol=1e-4)
    def test_scale(self):
        p=np.array([[.1,.8,0.]]);a=self.cam.project(p)[0,:2]-256;b=self.cam.project(p,[0,0,0,0,0,.04])[0,:2]-256
        np.testing.assert_allclose(b,a*np.exp(.04),atol=3e-5)
    def test_downscale(self):
        p=np.array([[.1,.8,0.]]);np.testing.assert_allclose(self.cam.scaled((256,256)).project(p)[0,:2],self.cam.project(p)[0,:2]/2)
    def test_bad_scale(self):
        with self.assertRaises(ValueError):Camera(0,(0,0,0),(10,10),0,(64,64))
    def test_bad_aspect(self):
        with self.assertRaises(ValueError):self.cam.scaled((256,128))
    def test_bad_delta(self):
        with self.assertRaises(ValueError):self.cam.axes([0,0])
    def test_exclusion_bound(self):
        regions,interval=fixed_regions(self.cam,self.bounds);rng=np.random.default_rng(9082)
        pts=np.concatenate(corners(self.bounds))
        for d in rng.uniform(-np.array(DEFAULT_LIMITS),np.array(DEFAULT_LIMITS),size=(600,6)):
            q=self.cam.project(pts,d)
            self.assertGreaterEqual(q[:,1].min(),interval[0]+2.9);self.assertLessEqual(q[:,1].max(),interval[1]-2.9)
        self.assertFalse((regions['head']&regions['excluded']).any())
        self.assertFalse((regions['feet']&regions['excluded']).any())
        self.assertFalse((regions['check']&regions['excluded']).any())
        self.assertTrue(regions['check'].any())
    def test_bad_limits(self):
        with self.assertRaises(ValueError):fixed_regions(self.cam,self.bounds,[100,6,3,.035,.035,.055])
    def test_score_empty(self):
        z=np.zeros((5,5),bool);self.assertIsNone(masked_iou(z,z,np.ones_like(z)))
    def test_score_protected(self):
        reg,_=fixed_regions(self.cam,self.bounds);a=np.ones(self.cam.shape,bool);b=a.copy();b[reg['excluded']]=False
        for k in ('head','feet','check'):self.assertEqual(masked_iou(a,b,reg[k]),1)
    def test_roi_nonempty(self):self.assertTrue(local_roi(self.cam,self.bounds,ZERO).any())
    def test_anchor_check_veto(self):
        base=dict(head=.8,feet=.85,check=.98);after=dict(head=.97,feet=.98,check=.94)
        self.assertFalse(check_gate(base,after)['qualified'])
    def test_anchor_nonregression(self):
        base=dict(head=.99,feet=.8,check=.95);after=dict(head=.97,feet=.99,check=.96)
        self.assertFalse(check_gate(base,after)['qualified'])
    def test_opt_gate(self):
        base=dict(head=.8,feet=.85,check=.94);after=dict(head=.97,feet=.98,check=.95)
        self.assertTrue(check_gate(base,after)['qualified'])
    def test_missing_support(self):
        base=dict(head=.8,feet=.8,check=None);after=dict(head=.99,feet=.99,check=1.)
        self.assertFalse(check_gate(base,after)['qualified'])
    def test_empty_target(self):
        with self.assertRaises(ValueError):fit_camera(np.zeros((3,3)),np.array([[0,1,2]]),self.cam,np.zeros(self.cam.shape,bool),self.bounds,lambda *a:None)
    def test_insufficient_anchors_hold(self):
        target=np.zeros(self.cam.shape,bool);target[320:323,255:258]=True
        r=fit_camera(np.zeros((3,3)),np.array([[0,1,2]]),self.cam,target,self.bounds,lambda p,f,s:np.full(s,-np.inf))
        self.assertEqual(r['status'],'hold_insufficient_anchors')
    def test_unchanged_anchor_objective_despite_part_mask(self):
        cam=Camera(0,(0,.5,0),(48.,48.),80.,(96,96))
        # Three protected rectangles and one local rectangle. Pillow is
        # a deterministic toy raster for the API test; real trial uses Studio.
        boxes=[(-.22,.65,.22,.94),(-.14,.45,.14,.60),(-.22,.01,.22,.11),(.25,.25,.36,.33)]
        p=[];f=[]
        for x0,y0,x1,y1 in boxes:
            k=len(p);p.extend([[x0,y0,0],[x1,y0,0],[x1,y1,0],[x0,y1,0]]);f.extend([[k,k+1,k+2],[k,k+2,k+3]])
        p=np.array(p);f=np.array(f)
        def render(q,f,shape):
            im=Image.new('1',(shape[1],shape[0]));d=ImageDraw.Draw(im)
            for t in q[f]:d.polygon([tuple(x[:2]) for x in t],fill=1)
            return np.where(np.asarray(im),0.,-np.inf)
        t=np.isfinite(render(cam.project(p),f,cam.shape));reg,_=fixed_regions(cam,self.bounds)
        u=t.copy();u[reg['excluded']]=~u[reg['excluded']]
        a=fit_camera(p,f,cam,t,self.bounds,render,refine=False)
        b=fit_camera(p,f,cam,u,self.bounds,render,refine=False)
        self.assertEqual(a['proposed'],b['proposed']);self.assertEqual(a['status'],b['status'])
    def rec(self,yaw,local=.8,status='alignment_selected'):
        return dict(status=status,selected={'local':local},camera={'azimuth_deg':yaw})
    def test_route_two_directions(self):self.assertTrue(route({'a':self.rec(0),'b':self.rec(60)})['eligible'])
    def test_route_opposites_not_independent(self):self.assertFalse(route({'a':self.rec(0),'b':self.rec(180)})['eligible'])
    def test_route_no_discrepancy(self):self.assertFalse(route({'a':self.rec(0,1),'b':self.rec(60,1)})['eligible'])
    def test_route_hold_ignored(self):self.assertFalse(route({'a':self.rec(0),'b':self.rec(60,status='hold_ambiguous')})['eligible'])
if __name__=='__main__':unittest.main()
