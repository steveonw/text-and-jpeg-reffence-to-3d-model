import copy,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns23 import *
from negative_space_ns21_trial import plates,load_bytes
from negative_space_ns23_trial import marks,evaluate,response
from negative_space_ns22_trial import Oracle,shape

class RegisterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw,cls.p,cls.a,cls.b,cls.g,cls.truth=plates('rect_through',2304026)
        cls.s=load_bytes(raw)
    def make(self,shifts=((3,-2),(-2,3)),condition='opposed_shift'):
        s,p,a,b,g=self.s,self.p,self.a,self.b,self.g
        aa=shift_image(a,*shifts[0],UNKNOWN);bb=shift_image(b,*shifts[1],UNKNOWN);gg=shift_image(g,*shifts[0],0)
        pp=packet(s,p['origin'],p['basis'],p['scale'],p['viewport'],aa,bb,gg,p['lineage'],p['protected_faces'])
        cal=marks(pp,shifts,condition,np.random.default_rng(5))
        return s,pp,aa,bb,gg,cal
    def reg(self,condition='opposed_shift',shifts=((3,-2),(-2,3))):
        x=self.make(shifts,condition);return register(*x,digest(x[-1]))
    def test_integer_shift(self):
        r,out=self.reg();self.assertEqual(r['status'],'registered')
        self.assertEqual(r['cameras']['upper']['shift_xy'],[3,-2]);self.assertEqual(r['cameras']['lower_native']['shift_xy'],[-2,3])
        p,a,b,g=out
        np.testing.assert_array_equal(a[4:-4,4:-4],self.a[4:-4,4:-4])
        np.testing.assert_array_equal(b[4:-4,4:-4],self.b[4:-4,4:-4])
        np.testing.assert_array_equal(g[4:-4,4:-4],self.g[4:-4,4:-4])
        self.assertTrue((a[:,-3:]==UNKNOWN).all());self.assertTrue((a[:2,:]==UNKNOWN).all())
        self.assertTrue((b[-3:,:]==UNKNOWN).all());self.assertTrue((b[:,:2]==UNKNOWN).all())
        self.assertEqual(r['independent_directions'],1);self.assertFalse(r['authorized'])
    def test_no_wrap(self):
        a=np.arange(25,dtype=np.uint8).reshape(5,5);b=shift_image(a,1,-1,99)
        np.testing.assert_array_equal(b[:-1,1:],a[1:,:-1]);self.assertTrue((b[:,0]==99).all());self.assertTrue((b[-1]==99).all())
    def test_zero_shift(self):
        r,out=self.reg('clean',((0,0),(0,0)));self.assertEqual(out[0],self.p);self.assertEqual(r['status'],'registered')
    def test_missing(self):
        r,out=self.reg('mark_missing');self.assertIsNone(out);self.assertIn('unavailable',r['reason'])
    def test_ambiguous(self):
        r,out=self.reg('mark_ambiguous');self.assertIsNone(out);self.assertIn('ambiguous',r['reason'])
    def test_outlier(self):
        r,out=self.reg('mark_outlier');self.assertIsNone(out);self.assertIn('no common',r['reason'])
    def test_scale(self):
        r,out=self.reg('scale_error',((0,0),(0,0)));self.assertIsNone(out)
    def test_half_pixel(self):
        r,out=self.reg('half_pixel',((0,0),(0,0)));self.assertIsNone(out)
    def test_outside_budget(self):
        r,out=self.reg('beyond_budget',((6,0),(0,0)));self.assertIsNone(out)
    def test_unsupported_model(self):
        s,p,a,b,g,c=self.make();c['model']='perspective';r,out=register(s,p,a,b,g,c,digest(c));self.assertIsNone(out);self.assertIn('unsupported',r['reason'])
    def test_external_pin(self):
        x=self.make()
        with self.assertRaisesRegex(ValueError,'external calibration pin'):register(*x,'bad')
    def test_wrong_raw_packet(self):
        s,p,a,b,g,c=self.make();c['packet_sha256']='bad'
        with self.assertRaisesRegex(ValueError,'binding'):register(s,p,a,b,g,c,digest(c))
    def test_wrong_mark_inventory(self):
        s,p,a,b,g,c=self.make();c['views']['upper'].pop()
        with self.assertRaisesRegex(ValueError,'inventory'):register(s,p,a,b,g,c,digest(c))
    def test_wrong_mark_identity(self):
        s,p,a,b,g,c=self.make();c['views']['upper'][0]['index']=True
        with self.assertRaisesRegex(ValueError,'identity'):register(s,p,a,b,g,c,digest(c))
    def test_nonfinite(self):
        s,p,a,b,g,c=self.make();c['views']['upper'][0]['observed_xy']=[True,0]
        with self.assertRaisesRegex(ValueError,'bounds'):register(s,p,a,b,g,c,digest(c))
    def test_too_wide_mark_error(self):
        s,p,a,b,g,c=self.make();c['views']['upper'][0]['uncertainty_px']=1.1
        with self.assertRaisesRegex(ValueError,'bounds'):register(s,p,a,b,g,c,digest(c))
    def test_source_image_pin(self):
        s,p,a,b,g,c=self.make();a=a.copy();a[0,0]=0 if a[0,0]!=0 else 1
        with self.assertRaisesRegex(ValueError,'image pin'):register(s,p,a,b,g,c,digest(c))
    def test_replay(self):
        x=self.make();r,_=register(*x,digest(x[-1]));out=verify_registration(*x,digest(x[-1]),r,r['sha256']);self.assertIsNotNone(out)
        r['authorized']=True
        with self.assertRaisesRegex(ValueError,'sealed record pin'):verify_registration(*x,digest(x[-1]),r,r['sha256'])
    def test_unknown_survives(self):
        s,p,a,b,g,c=self.make();a=a.copy();a[61,66]=UNKNOWN
        pp=packet(s,p['origin'],p['basis'],p['scale'],p['viewport'],a,b,g,p['lineage'],p['protected_faces']);c['packet_sha256']=digest(pp)
        r,out=register(s,pp,a,b,g,c,digest(c));self.assertEqual(out[1][63,63],UNKNOWN)
    def test_registration_recovers_candidate(self):
        s,p,a,b,g,c=self.make();truth=self.truth|dict(target='through',floor_z=-.16)
        oracle=Oracle(shape(s,p,truth)[0])
        acquire=lambda pp,q,sc:response(oracle,pp,q,'clean',sc)
        base,rb=evaluate(s,p,a,b,g,c,'raw',acquire);reg,rr=evaluate(s,p,a,b,g,c,'registered',acquire)
        self.assertFalse(any(rb));self.assertTrue(any(rr));self.assertFalse(reg['authorized'])
    def test_block_before_range(self):
        x=self.make(condition='mark_missing')
        def forbidden(*a):self.fail('range called before registration')
        reg,raws=evaluate(*x,'registered',forbidden);self.assertIsNone(reg['discovery']);self.assertEqual(raws,[])
    def test_big_range_guard(self):
        s,p,a,b,g,c=self.make();truth=self.truth|dict(target='through',floor_z=-.16)
        oracle=Oracle(shape(s,p,truth)[0])
        reg,rr=evaluate(s,p,a,b,g,c,'registered',lambda pp,q,sc:response(oracle,pp,q,'range_big',sc))
        self.assertFalse(any(rr));self.assertEqual(reg['journals'][0]['status'],'guard')
if __name__=='__main__':unittest.main()
