import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns30 import *
import negative_space_ns30_trial as trial

class IlluminationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((Path(__file__).resolve().parents[1]/'results/round2/ns30-protocol.json').read_text())
        self.l=unit(self.cfg['light_directions'])
        self.q=.12+.83*self.l[:,2]
        self.d=dict(normals=np.array([[0.,0,1.]]),source_albedo=np.array([.6]),lights=self.l,
                    radiance=(.6*self.q)[:,None],valid=np.ones((6,1),bool),witness=np.array([np.nan]),
                    witness_valid=np.array([False]),certified=True)
    def run_case(self,**kwargs):return classify(**{**self.d,**kwargs})
    def state(self,**kwargs):return int(self.run_case(**kwargs)['state'][0])
    def test_clean(self):self.assertEqual(self.state(),STABLE)
    def test_dark(self):
        p=self.run_case(radiance=(.25*self.q)[:,None])
        self.assertEqual(p['state'][0],DIFFUSE_CANDIDATE);self.assertAlmostEqual(p['effective_albedo'][0],.25)
    def test_bright(self):self.assertEqual(self.state(radiance=(.89*self.q)[:,None]),DIFFUSE_CANDIDATE)
    def test_small_delta(self):self.assertEqual(self.state(radiance=(.53*self.q)[:,None]),STABLE)
    def test_no_witness_not_corroborated(self):
        p=self.run_case(radiance=(.25*self.q)[:,None]);self.assertEqual(p['witness_state'][0],NONE);self.assertEqual(p['corroborated_albedo'][0],.6)
    def test_witness(self):
        p=self.run_case(radiance=(.25*self.q)[:,None],witness=np.array([.25]),witness_valid=np.array([True]))
        self.assertEqual(p['witness_state'][0],CORROBORATED);self.assertAlmostEqual(p['corroborated_albedo'][0],.25)
    def test_witness_contradiction(self):
        p=self.run_case(radiance=(.25*self.q)[:,None],witness=np.array([.6]),witness_valid=np.array([True]))
        self.assertEqual(p['witness_state'][0],CONTRADICTED);self.assertEqual(p['preview_albedo'][0],.6)
    def test_witness_cannot_override_bad_fit(self):
        v=(.6*self.q)[:,None];v[0]=.1
        p=self.run_case(radiance=v,witness=np.array([.25]),witness_valid=np.array([True]))
        self.assertEqual(p['witness_state'][0],NONE);self.assertNotEqual(p['state'][0],DIFFUSE_CANDIDATE)
    def test_low_response(self):
        v=(.6*self.q)[:,None];v[0]=.1;self.assertEqual(self.state(radiance=v),LOW_RESPONSE)
    def test_high_response(self):
        v=(.6*self.q)[:,None];v[0]+=.25;self.assertEqual(self.state(radiance=v),HIGH_RESPONSE)
    def test_mixed_response(self):
        v=(.6*self.q)[:,None];v[0]+=.25;v[1]-=.2;self.assertEqual(self.state(radiance=v),MIXED_RESPONSE)
    def test_all_missing(self):self.assertEqual(self.state(valid=np.zeros((6,1),bool)),UNAVAILABLE)
    def test_three_samples(self):
        v=np.zeros((6,1),bool);v[:3]=True;self.assertEqual(self.state(valid=v),UNAVAILABLE)
    def test_repeated_light(self):
        ls=np.repeat(self.l[:1],6,axis=0)
        self.assertEqual(self.state(lights=ls,radiance=np.full((6,1),.25*self.q[0])),INSUFFICIENT_LIGHT)
    def test_equal_incidence(self):
        az=np.arange(6)*np.pi/3;ls=unit(np.column_stack((.65*np.cos(az),.65*np.sin(az),np.ones(6))))
        self.assertEqual(self.state(lights=ls,radiance=(.25*(.12+.83*ls[:,2]))[:,None]),INSUFFICIENT_LIGHT)
    def test_uncertified(self):self.assertEqual(self.state(certified=False),UNCERTIFIED)
    def test_nonfinite_masked_sample(self):
        v=self.d['radiance'].copy();v[0]=np.nan;m=self.d['valid'].copy();m[0]=False
        self.assertEqual(self.state(radiance=v,valid=m),STABLE)
    def test_nonfinite_valid_sample(self):
        v=self.d['radiance'].copy();v[0]=np.nan
        with self.assertRaises(ValueError):self.run_case(radiance=v)
    def test_negative_valid_sample(self):
        v=self.d['radiance'].copy();v[0]=-.1
        with self.assertRaises(ValueError):self.run_case(radiance=v)
    def test_invalid_witness(self):
        with self.assertRaises(ValueError):self.run_case(witness_valid=np.array([True]))
    def test_mask_dtype(self):
        with self.assertRaises(ValueError):self.run_case(valid=np.ones((6,1),int))
    def test_shape(self):
        with self.assertRaises(ValueError):self.run_case(radiance=np.ones((5,1)))
    def test_zero_light(self):
        l=self.l.copy();l[0]=0
        with self.assertRaises(ValueError):self.run_case(lights=l)
    def test_invalid_gate(self):
        with self.assertRaises(ValueError):self.run_case(gates=Gates(min_irradiance_span=-1))
    def test_nonmutation(self):
        copies={k:v.copy() for k,v in self.d.items() if isinstance(v,np.ndarray)};self.run_case()
        for k,v in copies.items():np.testing.assert_array_equal(self.d[k],v)
    def test_sphere_shadow_forward(self):
        p=np.array([[0.,0.,0.],[1,0,0]])
        np.testing.assert_array_equal(trial.sphere_hit(p,np.array([0.,0.,1.]),[0,0,1],.25),[True,False])
        self.assertFalse(trial.sphere_hit(p,np.array([0.,0.,-1.]),[0,0,1],.25).any())
    def test_curved_unit_normals(self):
        _,n=trial.shape(np.array([0.,.3]),np.array([0.,.5]),.2,.1,[0,0])
        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1);self.assertNotEqual(n[0,0],n[1,0])
    def test_identical_optical_twin(self):
        a=trial.setup(self.cfg,99,0,'dark_paint');b=trial.setup(self.cfg,99,0,'attenuation_twin')
        self.assertFalse(np.array_equal(a['albedo'],b['albedo']))
        x=trial.observations(self.cfg,a,99,0,self.cfg['arms'][1]);y=trial.observations(self.cfg,b,99,0,self.cfg['arms'][1])
        np.testing.assert_array_equal(x['radiance'],y['radiance']);self.assertFalse(np.array_equal(x['witness'][x['witness_valid']],y['witness'][y['witness_valid']]))
    def test_frozen_trials(self):
        cfg={**self.cfg,'grid_size':9,'cases':['dark_paint','attenuation_twin']}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';trial.build(cfg,root,77,1)
            f=next((root/'inputs').glob('*.npz'));raw=f.read_bytes();f.write_bytes(raw+b'changed')
            with self.assertRaises(AssertionError):trial.predict(cfg,root)
            f.write_bytes(raw)
            with self.assertRaises(AssertionError):trial.predict({**cfg,'ambient':.2},root)
            trial.predict(cfg,root);f=next((root/'predictions').glob('*.npz'));raw=f.read_bytes();f.write_bytes(raw+b'changed')
            with self.assertRaises(AssertionError):trial.score(cfg,root)
            f.write_bytes(raw);key=root/'answer-key.json';raw=key.read_bytes();key.write_bytes(raw+b' ')
            with self.assertRaises(AssertionError):trial.score(cfg,root)
            key.write_bytes(raw);trial.score(cfg,root)
            self.assertTrue(all(t['identical_optical_inputs'] for t in trial.load(root/'measurements.json')['twins']))

if __name__=='__main__':unittest.main()
