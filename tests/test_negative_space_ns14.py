import sys,tempfile,unittest,json
from pathlib import Path
from copy import deepcopy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load
from negative_space_ns12 import digest
from negative_space_ns13 import SceneIndex,request,preview,rollback
from negative_space_ns12_trial import oracle
from negative_space_ns14 import construct,verify,baseline,seed_vertex,close_concavity,rim,basis,evaluate
from negative_space_ns14_trial import surface,decision
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        raw,cls.truth,cls.f,cls.config=surface('jitter_add',1403027)
        cls.path=cls.root/'source.glb';cls.path.write_bytes(raw);cls.i=SceneIndex(load(cls.path))
        cls.face=cls.config['seed_face'];cls.d=decision(cls.i,cls.config);cls.r=cls.d['region']
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def run_variant(self,family,seed=1403026):
        raw,v,f,c=surface(family,seed);path=self.root/(family+'.glb');path.write_bytes(raw);i=SceneIndex(load(path));return i,c,decision(i,c),v,f
    def test_eligible_jitter(self):
        self.assertEqual(self.r['status'],'eligible');self.assertGreater(self.r['added_faces'],0);self.assertFalse(self.r['authorized'])
    def test_baseline_refused(self):
        self.assertFalse(any(x['status']=='eligible' for x in self.d['baseline']))
    def test_original_ids(self):
        p=self.r['patch'];self.assertEqual(p['patch_faces'],sorted(set(p['patch_faces'])));self.assertTrue(set(self.r['required_halo_faces'])<=set(p['patch_faces']));self.assertTrue(all(0<=f<len(self.i.f) for f in p['patch_faces']))
    def test_fixed_boundary(self):
        self.assertTrue(set(self.r['certificate']['normal_vertices']).isdisjoint(self.r['certificate']['fixed_boundary']))
    def test_budgets(self):
        self.assertLessEqual(self.r['patch_faces_count'],512);self.assertLessEqual(self.r['max_vertex_radius'],3.0);self.assertTrue(all(x['states']<=96 for x in self.r['frames']))
    def test_read_only(self):
        self.assertIsNone(self.r['displacement']);self.assertEqual(self.r['physical_ranges'],0);self.assertEqual(self.path.read_bytes(),self.i.s.raw)
    def test_no_proposal_fields(self):
        self.assertTrue(set(['delta','directions','families']).isdisjoint(self.r['patch']))
    def test_replay(self):self.assertTrue(verify(self.i,self.r));self.assertEqual(construct(self.i,self.face),self.r)
    def test_tamper_region(self):
        r=deepcopy(self.r);r['patch']['patch_faces'].pop()
        with self.assertRaisesRegex(ValueError,'replay mismatch'):verify(self.i,r)
    def test_tamper_receipt(self):
        r=deepcopy(self.r);r['authorized']=True
        with self.assertRaises(ValueError):verify(self.i,r)
    def test_tamper_digest(self):
        r=deepcopy(self.r);r['source_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'binding'):verify(self.i,r)
    def test_seed_ids(self):
        for f in (-1,len(self.i.f),True):
            with self.assertRaises(ValueError):construct(self.i,f)
    def test_face_cap(self):
        self.assertEqual(construct(self.i,self.face,max_faces=1)['reason'],'required halo exceeds patch face budget')
        with self.assertRaises(ValueError):construct(self.i,self.face,max_faces=513)
    def test_state_cap(self):
        r=construct(self.i,self.face,max_states=1);self.assertEqual(r['status'],'guard');self.assertTrue(all(x['states']==1 for x in r['frames']))
        for n in (0,97):
            with self.assertRaises(ValueError):construct(self.i,self.face,max_states=n)
    def test_radius_cap(self):
        self.assertEqual(construct(self.i,self.face,max_radius=1)['status'],'guard')
        for radius in (.9,3.01,float('nan')):
            with self.assertRaises(ValueError):construct(self.i,self.face,max_radius=radius)
    def test_protection(self):
        r=construct(self.i,self.face,[self.r['required_halo_faces'][0]])
        self.assertEqual(r['reason'],'protected face in normal support')
    def test_protected_invalid(self):
        for p in ([-1],[1,1],[len(self.i.f)]):
            with self.assertRaises(ValueError):construct(self.i,self.face,p)
    def test_uniform_control(self):
        _,_,r,_,_=self.run_variant('regular');self.assertEqual(r['region']['status'],'eligible');self.assertTrue(any(x['status']=='eligible' for x in r['baseline']))
    def test_delaunay(self):
        _,_,r,_,_=self.run_variant('delaunay_add',1403029);self.assertEqual(r['region']['status'],'eligible');self.assertGreater(r['region']['added_faces'],0)
    def test_authored_seam(self):
        for family,reason in [('custom_normal','authored/non-area-weighted normal'),('seam','coincident or near-coincident seam')]:
            _,_,r,_,_=self.run_variant(family);self.assertEqual(r['region']['reason'],reason)
    def test_fold(self):
        _,_,r,_,_=self.run_variant('fold',1403037);self.assertEqual(r['region']['status'],'guard')
    def test_outside_obstacle(self):
        _,_,r,_,_=self.run_variant('obstacle');self.assertEqual(r['region']['status'],'guard');self.assertTrue(any('outside surface intersects or approaches swept prism' in a['failures'] for a in r['region']['frames']))
    def test_occluder(self):
        _,_,r,_,_=self.run_variant('occluder');self.assertEqual(r['region']['status'],'eligible');self.assertEqual(r['status'],'downstream_guard');self.assertIn('not visible',r['reason'])
    def test_preview_transfer(self):
        p,q=self.d['proposal'],self.d['request'];rows=[]
        for i,a in enumerate(q['rows']):rows.append(dict(index=i,family=a['family'],range=oracle(self.truth,self.f,np.array(a['point']),np.array(a['direction']))/q['scale'],uncertainty=2e-6))
        r=dict(schema='ns13-response-v1',request_sha256=digest(q),rows=rows);rec,b=preview(self.i,p,q,r,digest(q),digest(r))
        self.assertEqual(rec['status'],'unapproved_preview');self.assertEqual(rollback(self.i,p,q,r,digest(q),digest(r),rec,b),self.i.s.raw)
        r['rows'][0]['range']=None;rec,b=preview(self.i,p,q,r,digest(q),digest(r));self.assertEqual(rec['status'],'overlay_only');self.assertIsNone(b)
    def test_basis(self):
        b=basis([1,2,3]);np.testing.assert_allclose(b.T@b,np.eye(3),atol=1e-12);self.assertGreater(np.linalg.det(b),0)
    def test_monotone_closure(self):
        i=self.i;p=self.r;u=tuple(p['required_halo_faces']);b=np.array(p['patch']['basis']);q=(i.v-i.v[p['seed_vertex']])@b/p['scale'];loop,reflex,depth,total,bad=evaluate(i,q,u,set(),512,3)
        v=close_concavity(i,u,loop,bad);self.assertTrue(set(u)<=set(v));self.assertGreater(len(v),len(u))
if __name__=='__main__':unittest.main()
