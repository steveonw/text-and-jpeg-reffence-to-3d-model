import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns31 import *
import negative_space_ns31_trial as t

class CurvatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads((Path(__file__).resolve().parents[1]/'results/round2/ns31-protocol.json').read_text())
    def setUp(self):
        self.n=9;self.spacing=.12;self.l=unit(self.cfg['light_directions'])
        self.rho=.6;self.v=np.ones((8,self.n,self.n),bool)
        self.d=dict(lights=self.l,radiance=np.broadcast_to((self.rho*(.12+.83*self.l[:,2]))[:,None,None],self.v.shape).copy(),valid=self.v,spacing=self.spacing,
                    range_z=np.full((self.n,self.n),np.nan),range_valid=np.zeros((self.n,self.n),bool),certified=True)
    def solve(self,**kw):return infer(**{**self.d,**kw})
    def fixture(self,k,arm=1):
        s=t.setup(self.cfg,55,0,k);d=t.observations(self.cfg,s,55,0,self.cfg['arms'][arm])
        return s,infer(**{**d,'certified':bool(d['certified']),'spacing':float(d['spacing'])})
    def test_flat(self):
        p=self.solve();self.assertEqual(p['shape'],FLAT);self.assertTrue((p['point_state']==NORMAL_OK).all());self.assertFalse(p['authorized'])
        np.testing.assert_allclose(p['normal'][...,2],1,atol=1e-9);np.testing.assert_allclose(p['albedo'],self.rho,atol=1e-9)
    def test_paint_only(self):
        s,p=self.fixture('paint_only');self.assertEqual(p['shape'],FLAT);self.assertLess(np.max(np.abs(p['albedo']-s['albedo'])),.003)
    def test_raised(self):
        s,p=self.fixture('raised_bump');self.assertEqual(p['shape'],BUMP);self.assertLess(np.sqrt(np.mean((p['height']-s['z'])**2)),.002)
    def test_recessed(self):self.assertEqual(self.fixture('recessed_dent')[1]['shape'],DENT)
    def test_bump_paint(self):self.assertEqual(self.fixture('bump_paint')[1]['shape'],BUMP)
    def test_dent_paint(self):self.assertEqual(self.fixture('dent_paint')[1]['shape'],DENT)
    def test_mixed(self):self.assertEqual(self.fixture('mixed_relief')[1]['shape'],MIXED)
    def test_tilt_not_relief(self):self.assertEqual(self.fixture('tilted_plane')[1]['shape'],FLAT)
    def test_thin_relief(self):self.assertEqual(self.fixture('thin_relief')[1]['shape'],BUMP)
    def test_no_full_depth_if_missing(self):
        p=self.fixture('missing_center')[1];self.assertEqual(p['shape'],NO_DEPTH);self.assertTrue(np.isnan(p['height']).all())
        self.assertGreater((p['point_state']==NORMAL_OK).sum(),0)
    def test_cast_shadow(self):self.assertEqual(self.fixture('cast_shadow')[1]['shape'],NO_DEPTH)
    def test_glossy(self):self.assertEqual(self.fixture('glossy')[1]['shape'],NO_DEPTH)
    def test_nonintegrable(self):
        p=self.fixture('nonintegrable')[1];self.assertTrue((p['point_state']==NORMAL_OK).all());self.assertEqual(p['shape'],NONINTEGRABLE)
        self.assertTrue(np.isfinite(p['raw_height']).all());self.assertTrue(np.isnan(p['height']).all())
    def test_rotated_lights(self):self.assertEqual(self.fixture('rotated_light_error')[1]['shape'],NONINTEGRABLE)
    def test_equal_elevation(self):self.assertTrue((self.fixture('equal_elevation')[1]['point_state']==ILL_CONDITIONED).all())
    def test_repeated_lights(self):self.assertTrue((self.fixture('raised_bump',0)[1]['point_state']==ILL_CONDITIONED).all())
    def test_uncertified(self):self.assertTrue((self.solve(certified=False)['point_state']==UNCERTIFIED).all())
    def test_range_correct(self):self.assertEqual(self.fixture('raised_bump')[1]['range_state'],RANGE_AGREES)
    def test_normal_map_conflict(self):
        p=self.fixture('normal_map_twin')[1];self.assertEqual(p['shape'],BUMP);self.assertEqual(p['range_state'],RANGE_CONFLICT);self.assertFalse(p['authorized'])
    def test_false_range_not_authority(self):
        p=self.fixture('false_range_twin')[1];self.assertEqual(p['shape'],BUMP);self.assertEqual(p['range_state'],RANGE_AGREES);self.assertFalse(p['authorized'])
    def test_offset_ambiguity(self):
        _,a=self.fixture('raised_bump');_,b=self.fixture('depth_offset_twin')
        np.testing.assert_array_equal(a['height'],b['height']);self.assertEqual(b['range_state'],RANGE_AGREES)
    def test_sparse_range_no_support(self):
        rz=np.zeros((self.n,self.n));m=np.zeros_like(rz,bool);m[3:5,3:5]=True
        self.assertEqual(self.solve(range_z=rz,range_valid=m)['range_state'],RANGE_NONE)
    def test_integrate_plane(self):
        y,x=np.indices((self.n,self.n));z,c,r=integrate(np.full(x.shape,.12),np.full(x.shape,-.08),self.spacing)
        truth=(x*.12-y*.08)*self.spacing;truth-=truth[rim_mask(self.n)].mean()
        np.testing.assert_allclose(z,truth,atol=1e-9);self.assertLess(c,1e-9);self.assertLess(r,1e-9)
    def test_missing_sample(self):
        v=self.v.copy();v[:,3,3]=False;p=self.solve(valid=v)
        self.assertEqual(p['point_state'][3,3],MISSING);self.assertEqual(p['shape'],NO_DEPTH)
    def test_mask_type(self):
        with self.assertRaises(ValueError):self.solve(valid=self.v.astype(int))
    def test_invalid_valid_nan(self):
        y=self.d['radiance'].copy();y[0,0,0]=np.nan
        with self.assertRaises(ValueError):self.solve(radiance=y)
    def test_unknown_nan_ignored(self):
        y=self.d['radiance'].copy();v=self.v.copy();y[0,0,0]=np.nan;v[0,0,0]=False
        self.assertEqual(self.solve(radiance=y,valid=v)['point_state'][0,0],NORMAL_OK)
    def test_invalid_range(self):
        with self.assertRaises(ValueError):self.solve(range_valid=np.ones((self.n,self.n),bool))
    def test_invalid_spacing(self):
        with self.assertRaises(ValueError):self.solve(spacing=0)
    def test_invalid_gate(self):
        with self.assertRaises(ValueError):self.solve(gates=Gates(min_singular=-1))
    def test_nonmutation(self):
        d={k:v.copy() for k,v in self.d.items() if isinstance(v,np.ndarray)};self.solve()
        for k,v in d.items():np.testing.assert_array_equal(v,self.d[k])
    def test_packet_no_truth_fields(self):
        s=t.setup(self.cfg,55,0,'raised_bump');d=t.observations(self.cfg,s,55,0,self.cfg['arms'][1])
        self.assertEqual(set(d),{'lights','radiance','valid','spacing','range_z','range_valid','certified'})
    def test_seals_and_twins(self):
        cfg={**self.cfg,'grid_size':13,'cases':['raised_bump','normal_map_twin','false_range_twin','depth_offset_twin']}
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)/'trial';t.build(cfg,r,44,1)
            f=next((r/'inputs').glob('*.npz'));raw=f.read_bytes();f.write_bytes(raw+b'x')
            with self.assertRaises(ValueError):t.predict(cfg,r)
            f.write_bytes(raw)
            with self.assertRaises(ValueError):t.predict({**cfg,'ambient':.2},r)
            t.predict(cfg,r);f=next((r/'predictions').glob('*.npz'));raw=f.read_bytes();f.write_bytes(raw+b'x')
            with self.assertRaises(ValueError):t.score(cfg,r)
            f.write_bytes(raw);f=r/'answer-key.json';raw=f.read_bytes();f.write_bytes(raw+b' ')
            with self.assertRaises(ValueError):t.score(cfg,r)
            f.write_bytes(raw);t.score(cfg,r);s=t.load(r/'measurements.json')
            self.assertTrue(all(x['identical_optical_inputs'] and x['identical_optical_predictions'] for x in s['twins']))

if __name__=='__main__':unittest.main()
