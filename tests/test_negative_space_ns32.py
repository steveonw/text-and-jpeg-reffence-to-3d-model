import json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load
from negative_space_ns13 import SceneIndex
from negative_space_ns32 import prepare,registry,holdout_request,stage
import negative_space_ns32_trial as t

class BrushIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads((Path(__file__).resolve().parents[1]/'results/round2/ns32-protocol.json').read_text())
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def fixture(self,kind):
        raw,meta,d,truth=t.fixture(self.cfg,3219,0,kind);p=self.root/'source.glb';p.write_bytes(raw)
        return SceneIndex(load(p)),meta,d,truth
    def plan(self,kind):
        idx,m,d,_=self.fixture(kind);return prepare(idx,m,d,self.cfg)
    def test_add(self):
        p=self.plan('add_bump');self.assertEqual(p['status'],'requested');self.assertTrue(all(x>0 for x in p['proposal']['delta']));self.assertFalse(p['authorized'])
    def test_cut(self):
        p=self.plan('cut_dent');self.assertEqual(p['status'],'requested');self.assertTrue(all(x<0 for x in p['proposal']['delta']))
    def test_flatten_existing(self):
        p=self.plan('flatten_bump');self.assertEqual(p['status'],'requested');self.assertEqual(p['diagnostics']['optical_shape'],'flat');self.assertTrue(all(x<0 for x in p['proposal']['delta']))
    def test_fill_existing(self):
        p=self.plan('fill_dent');self.assertEqual(p['status'],'requested');self.assertTrue(all(x>0 for x in p['proposal']['delta']))
    def test_mixed(self):
        p=self.plan('mixed_relief');self.assertEqual(p['status'],'requested');self.assertTrue(min(p['proposal']['delta'])<0<max(p['proposal']['delta']))
    def test_painted_bump(self):
        p=self.plan('painted_bump');self.assertEqual(p['status'],'requested');self.assertGreater(p['diagnostics']['material_candidates'],0)
    def test_paint_no_geometry(self):
        p=self.plan('paint_only');self.assertEqual(p['status'],'no_geometry_change');self.assertGreater(p['diagnostics']['material_corroborated'],0)
    def test_honest_normal_map(self):self.assertEqual(self.plan('normal_map_honest')['reason'],'relative_range_conflict_or_unavailable')
    def test_false_metric_requires_new_rays(self):self.assertEqual(self.plan('normal_map_one_false')['status'],'requested')
    def test_missing_metric(self):self.assertEqual(self.plan('missing_metric')['reason'],'registered_range_incomplete')
    def test_uncertified(self):self.assertEqual(self.plan('uncertified_light')['reason'],'optical_relief_unresolved')
    def test_registration_shift(self):self.assertEqual(self.plan('registration_shift')['reason'],'optical_relief_unresolved')
    def test_protected(self):self.assertIn('protected face',self.plan('protected_halo')['reason'])
    def test_same_lineage(self):self.assertIn('shared declared lineage',self.plan('same_lineage')['reason'])
    def test_generated_range(self):self.assertIn('range modality not eligible',self.plan('generated_range')['reason'])
    def test_absolute_registration(self):self.assertIn('absolute_rim_registration_conflict',self.plan('metric_offset')['reason'])
    def test_outside_scope(self):self.assertEqual(self.plan('outside_scope')['status'],'overlay_only')
    def test_source_hash(self):
        idx,m,d,_=self.fixture('add_bump');m['source_sha256']='wrong';self.assertIn('source digest',prepare(idx,m,d,self.cfg)['reason'])
    def test_bad_grid(self):
        idx,m,d,_=self.fixture('add_bump');m['grid_ids'][0],m['grid_ids'][1]=m['grid_ids'][1],m['grid_ids'][0]
        self.assertIn('registration mismatch',prepare(idx,m,d,self.cfg)['reason'])
    def test_unverified_registry(self):
        _,m,_,_=self.fixture('add_bump');m['registry']['holdout']['verified']=False
        with self.assertRaises(ValueError):registry(m)
    def test_rim_range_conflict(self):
        idx,m,d,_=self.fixture('add_bump');d['metric_z'][0,0]+=.003
        self.assertIn('rim_registration',prepare(idx,m,d,self.cfg)['reason'])
    def test_invalid_metric_valid_mask(self):
        idx,m,d,_=self.fixture('add_bump');d['metric_valid']=d['metric_valid'].astype(int)
        self.assertEqual(prepare(idx,m,d,self.cfg)['status'],'overlay_only')
    def test_holdout_is_predeclared(self):
        idx,m,d,_=self.fixture('add_bump');h=holdout_request(m,self.cfg);p=prepare(idx,m,d,self.cfg)
        self.assertEqual(h,p['holdout_request']);self.assertEqual(len(h['rows']),118);self.assertEqual(sum(r['protected'] for r in h['rows']),20)
    def test_ranges_not_optical_displacement(self):
        idx,m,d,_=self.fixture('add_bump');p=prepare(idx,m,d,self.cfg);g=np.array(m['grid_ids']);z=((idx.v-np.array(m['origin']))@np.array(m['basis'])/m['scale'])[g,2]
        r=d['metric_z'].ravel()-z;ix=[np.where(g==i)[0][0] for i in p['proposal']['vertices']]
        np.testing.assert_array_equal(r[ix],p['proposal']['delta'])
    def test_optical_twins(self):
        _,_,a,_=self.fixture('add_bump');_,_,b,_=self.fixture('normal_map_honest')
        np.testing.assert_array_equal(a['radiance'],b['radiance']);self.assertFalse(np.array_equal(a['metric_z'],b['metric_z']))
    def test_no_truth_keys(self):
        _,m,d,_=self.fixture('add_bump')
        self.assertNotIn('kind',m);self.assertNotIn('target_positions',d);self.assertNotIn('target_normals',d)
    def test_no_mutation(self):
        idx,m,d,_=self.fixture('add_bump');v=idx.v.copy();data={k:a.copy() for k,a in d.items()};prepare(idx,m,d,self.cfg)
        np.testing.assert_array_equal(v,idx.v)
        for k,a in data.items():np.testing.assert_array_equal(a,d[k])
    def test_tampered_plan(self):
        idx,m,d,_=self.fixture('paint_only');p=prepare(idx,m,d,self.cfg);p['reason']='fake'
        with self.assertRaises(ValueError):stage(idx,m,d,self.cfg,p,None,None)
    def test_frozen_trial_failures_and_rollback(self):
        cfg={**self.cfg,'cases':['add_bump','normal_map_one_false','normal_map_shared_false','normal_map_all_false','missing_response','missing_holdout','paint_only']}
        root=self.root/'trial';t.build(cfg,root,3219,1)
        f=next((root/'public').glob('*.npz'));raw=f.read_bytes();f.write_bytes(raw+b'x')
        with self.assertRaises(ValueError):t.propose(cfg,root)
        f.write_bytes(raw);t.propose(cfg,root)
        f=next((root/'plans').glob('*.json'));raw=f.read_bytes();f.write_bytes(raw+b' ')
        with self.assertRaises(ValueError):t.responses(cfg,root)
        f.write_bytes(raw);t.responses(cfg,root)
        f=next((root/'responses').glob('*.json'));raw=f.read_bytes();f.write_bytes(raw+b' ')
        with self.assertRaises(ValueError):t.previews(cfg,root)
        f.write_bytes(raw);t.previews(cfg,root)
        f=next((root/'previews').glob('*.json'));raw=f.read_bytes();f.write_bytes(raw+b' ')
        with self.assertRaises(ValueError):t.score(cfg,root)
        f.write_bytes(raw);t.score(cfg,root)
        d={r['kind']:r for r in t.read(root/'measurements.json')['rows']}
        self.assertTrue(d['add_bump']['correct']);self.assertEqual(d['normal_map_one_false']['status'],'overlay_only')
        self.assertEqual(d['normal_map_shared_false']['status'],'holdout_rejected');self.assertEqual(d['normal_map_all_false']['status'],'unapproved_preview')
        self.assertFalse(d['normal_map_all_false']['correct']);self.assertFalse(d['normal_map_all_false']['authorized']);self.assertEqual(d['missing_holdout']['status'],'holdout_rejected')
        self.assertTrue(all(r['rollback_exact'] for r in d.values()))
if __name__=='__main__':unittest.main()
