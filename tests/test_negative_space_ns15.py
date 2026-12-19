import sys,tempfile,unittest
from pathlib import Path
from copy import deepcopy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load
from negative_space_ns12 import digest,EPS
from negative_space_ns12_trial import oracle
from negative_space_ns13 import SceneIndex
from negative_space_ns15 import analyze,prepare,transfer,restore,fit,angle,separated_by_margin,verify_analysis
from negative_space_ns15_trial import fixture,decision,FAMILIES

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        raw,cls.truth,cls.f,cls.config=fixture('dent',1503026);cls.path=cls.root/'source.glb';cls.path.write_bytes(raw)
        cls.i=SceneIndex(load(cls.path));cls.d=decision(cls.i,cls.config);cls.r=cls.d['region'];cls.a=cls.d['analysis'];cls.p=cls.d['packet']
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def variant(self,name,seed=1503026):
        raw,v,f,c=fixture(name,seed);p=self.root/(name+'.glb');p.write_bytes(raw);i=SceneIndex(load(p));return i,decision(i,c),v,f,raw,c
    def response(self,d=None,v=None,f=None,mode='honest'):
        d=self.d if d is None else d;v=self.truth if v is None else v;f=self.f if f is None else f;q=d['packet']['request'];rows=[]
        for j,a in enumerate(q['rows']):
            x=oracle(v,f,np.array(a['point']),np.array(a['direction']))
            val=None if x is None else x/q['scale']
            if mode=='missing' and j==0:val=None
            if mode=='shared_false':val=a['prediction']
            rows.append(dict(index=j,family=a['family'],range=val,uncertainty=EPS))
        return dict(schema='ns13-response-v1',request_sha256=digest(q),rows=rows)
    def args(self,res,d=None,i=None):
        d=self.d if d is None else d;i=self.i if i is None else i;r,a,p=d['region'],d['analysis'],d['packet']
        return (i,r,a,p,res,digest(r),digest(a),digest(p),digest(res))
    def test_dent(self):
        self.assertEqual(self.a['status'],'hypothesis');self.assertGreater(self.a['proposal']['delta'][0],0);self.assertFalse(self.a['authorized'])
    def test_bump(self):
        _,r,*_=self.variant('bump');self.assertLess(r['analysis']['proposal']['delta'][0],0)
    def test_curved_and_tilted(self):
        for name in ('curved_dent','tilted_dent','jitter_dent'):
            i,d,v,f,_,_=self.variant(name);self.assertEqual(d['status'],'request');res=self.response(d,v,f);rec,b=transfer(*self.args(res,d,i));self.assertEqual(rec['status'],'unapproved_preview')
    def test_clean_plane(self):
        _,r,*_=self.variant('clean_plane');self.assertEqual(r['analysis']['status'],'no_change')
    def test_clean_curve(self):
        _,r,*_=self.variant('clean_curve');self.assertEqual(r['analysis']['status'],'no_change');self.assertTrue(r['analysis']['ordinary']['suggested'])
    def test_crease_detail(self):
        for name in ('ridge','groove','sole_edge'):
            _,d,*_=self.variant(name);self.assertEqual(d['analysis']['reason'],'sharp neighboring edge')
    def test_wave(self):
        _,d,*_=self.variant('wave_detail');self.assertEqual(d['analysis']['reason'],'rough or disagreeing two-scale support')
    def test_gap_and_thickness(self):
        for name in ('near_sheet','thin_wall'):
            _,d,*_=self.variant(name);self.assertEqual(d['analysis']['reason'],'nearby surface inside preservation band');self.assertTrue(d['analysis']['diagnostics']['clearance_band_hit_faces'])
    def test_authored_and_protected(self):
        for name in ('custom_normal','protected'):
            _,d,*_=self.variant(name);self.assertEqual(d['region']['status'],'guard');self.assertEqual(d['analysis']['status'],'guard')
    def test_occluder(self):
        _,d,*_=self.variant('occluder');self.assertEqual(d['analysis']['status'],'hypothesis');self.assertEqual(d['status'],'downstream_guard');self.assertIn('not visible',d['reason'])
    def test_identical_input_ambiguity(self):
        for a,b in [('dent','intended_pit'),('bump','intended_nub')]:
            i,d,v,f,raw,c=self.variant(a);j,e,w,g,rr,cc=self.variant(b)
            self.assertEqual(raw,rr);self.assertEqual(c,cc);self.assertEqual(d,e);self.assertFalse(np.array_equal(v,w))
            res=self.response(e,w,g);rec,bb=transfer(*self.args(res,e,j));self.assertEqual(rec['status'],'overlay_only');self.assertIsNone(bb)
    def test_shared_false(self):
        i,d,v,f,*_=self.variant('intended_nub');rec,b=transfer(*self.args(self.response(d,v,f,'shared_false'),d,i));self.assertEqual(rec['status'],'unapproved_preview');self.assertFalse(rec['authorized'])
    def test_wrong_direction(self):
        i,d,v,f,*_=self.variant('wrong_direction');rec,b=transfer(*self.args(self.response(d,v,f),d,i));self.assertEqual(rec['status'],'overlay_only');self.assertIsNone(b)
    def test_missing(self):
        rec,b=transfer(*self.args(self.response(mode='missing')));self.assertEqual(rec['status'],'overlay_only');self.assertIsNone(b)
    def test_rollback(self):
        args=self.args(self.response());rec,b=transfer(*args);self.assertEqual(restore(*args,rec,b),self.i.s.raw);self.assertEqual(self.path.read_bytes(),self.i.s.raw)
    def test_tampered_rollback(self):
        args=self.args(self.response());rec,b=transfer(*args);rec['authorized']=True
        with self.assertRaises(ValueError):restore(*args,rec,b)
    def test_region_hash(self):
        with self.assertRaisesRegex(ValueError,'digest'):analyze(self.i,self.r,'0'*64)
    def test_analysis_hash(self):
        with self.assertRaisesRegex(ValueError,'digest'):verify_analysis(self.i,self.r,self.a,digest(self.r),'0'*64)
    def test_analysis_replay(self):
        a=deepcopy(self.a);a['proposal']['delta'][0]*=-1
        with self.assertRaisesRegex(ValueError,'replay'):verify_analysis(self.i,self.r,a,digest(self.r),digest(a))
    def test_packet_replay(self):
        args=list(self.args(self.response()));args[3]=deepcopy(args[3]);args[3]['proposal']['delta'][0]*=-1;args[7]=digest(args[3])
        with self.assertRaisesRegex(ValueError,'replay'):transfer(*args)
    def test_response_hash(self):
        args=list(self.args(self.response()));args[8]='0'*64
        with self.assertRaisesRegex(ValueError,'digest'):transfer(*args)
    def test_one_family(self):
        with self.assertRaises(ValueError):prepare(self.i,self.r,self.a,digest(self.r),digest(self.a),self.config['directions'],['a','a'])
    def test_exact_quadratic(self):
        x,y=np.meshgrid(np.linspace(-1,1,5),np.linspace(-1,1,5));z=.13+.1*x-.05*y+.08*x*x-.07*x*y+.02*y*y
        r=fit(np.c_[x.ravel(),y.ravel(),z.ravel()]);self.assertAlmostEqual(r['height'],.13,12);np.testing.assert_allclose(r['slope'],[.1,-.05],atol=1e-12);self.assertLess(r['max_residual'],1e-12)
    def test_fit_outside_support(self):
        x,y=np.meshgrid(np.linspace(1,2,4),np.linspace(1,2,4));p=np.c_[x.ravel(),y.ravel(),x.ravel()*0]
        with self.assertRaisesRegex(ValueError,'outside'):fit(p)
    def test_rank_deficiency(self):
        # Circle is a rank-deficient quadratic design even with enclosing hull.
        a=np.linspace(0,2*np.pi,12,endpoint=False);p=np.c_[np.cos(a),np.sin(a),np.zeros(12)]
        with self.assertRaisesRegex(ValueError,'ill-conditioned'):fit(p)
    def test_gap_margin_sat(self):
        old=np.array([[0,0,0],[1,0,0],[0,1,0]],float);new=old.copy();new[0,2]=.1;sweep=np.r_[old,new]
        far=np.array([[0,0,.3],[1,0,.3],[0,1,.3]]);near=far.copy();near[:,2]=.12
        self.assertTrue(separated_by_margin(sweep,far,.05));self.assertFalse(separated_by_margin(sweep,near,.05))
    def test_gap_diagonal(self):
        old=np.array([[0,0,0],[1,0,0],[0,1,0]],float);new=old.copy();new[0,2]=.1
        other=np.array([[1,1,0],[1,.7,0],[.7,1,0]],float)
        self.assertTrue(separated_by_margin(np.r_[old,new],other,.05))
    def test_replay_exact(self):
        self.assertEqual(analyze(self.i,self.r,digest(self.r)),self.a);self.assertEqual(self.d,decision(self.i,self.config))
    def test_no_calibration_for_guard(self):
        i,d,*_=self.variant('ridge');r,a=d['region'],d['analysis']
        with self.assertRaisesRegex(ValueError,'no smoothing hypothesis'):prepare(i,r,a,digest(r),digest(a),self.config['directions'],['a','b'])
if __name__=='__main__':unittest.main()
