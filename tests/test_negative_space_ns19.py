import copy,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest
from negative_space_ns19 import build,request,preview,verify,contract,local_geometric
from negative_space_ns19_trial import fixture,acquisition,normal_score,independent_normals
from negative_space_ns19_cli import main
import negative_space_ns18 as old

class NS19(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.cache={}
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def case(self,name):
        if name not in self.cache:
            raw,p,t=fixture(name,1903026,dense_n=175);path=self.root/(name+'.glb');path.write_bytes(raw)
            self.cache[name]=(path,load(path),p,t)
        return self.cache[name]
    def model(self,name='add_round'):
        _,s,p,t=self.case(name);m=build(s,p);dest=self.root/'candidate.glb';dest.write_bytes(m['raw']);return s,p,t,m,load(dest)
    def trial(self,name='add_round',mode='honest'):
        _,s,p,t=self.case(name);q=request(s,p);res=acquisition(s,p,q,t,mode);r,raw=preview(s,p,q,res,digest(q),digest(res));return s,p,q,res,r,raw
    def guard(self,name,msg):
        _,s,p,_=self.case(name)
        with self.assertRaisesRegex(ValueError,msg):request(s,p)
    def test_01_normal_refresh(self):
        s,p,t,m,a=self.model();z=normal_score(s,a,p,m['cert'])
        self.assertGreater(z['refreshed_original_normals'],0);self.assertLess(z['max_normal_error_deg'],.001)
        self.assertGreater(z['stale_max_normal_error_deg'],1);self.assertLess(z['shade_mae'],z['stale_shade_mae']);self.assertLess(z['max_interface_shade_jump'],1e-12)
    def test_02_cut_refresh(self):
        s,p,t,m,a=self.model('cut_round');self.assertLess(normal_score(s,a,p,m['cert'])['max_normal_error_deg'],.001)
    def test_03_slanted(self):
        s,p,t,m,a=self.model('slanted_add');self.assertLess(normal_score(s,a,p,m['cert'])['max_normal_error_deg'],.001)
    def test_04_exact_zero(self):
        s,p,t,m,a=self.model('square_exact');self.assertGreater(m['cert']['exact_original_zero_edges'],0);normal_score(s,a,p,m['cert'])
    def test_05_zero_face(self):
        s,p,t,m,a=self.model('square_zero_face');self.assertTrue(m['cert']['zero_faces_stationary']);normal_score(s,a,p,m['cert'])
    def test_06_prefix(self):
        s,p,t,m,a=self.model();self.assertEqual(a.binary[:len(s.binary)],s.binary)
        for k,x in s.parts[0].attrs.items():
            if k!='NORMAL':self.assertTrue(np.array_equal(a.parts[0].attrs[k][:len(x)],x))
        for k in ('images','textures','materials'):self.assertEqual(a.document[k],s.document[k])
        self.assertEqual(a.document['accessors'][:len(s.document['accessors'])],s.document['accessors'])
    def test_07_dense(self):
        s,p,t,m,a=self.model('dense');self.assertGreater(len(s.faces),100000);z=normal_score(s,a,p,m['cert']);self.assertGreater(z['refreshed_original_normals'],0)
        with self.assertRaisesRegex(ValueError,'source cap'):old.build(s,p)
    def test_08_authored_touched(self):self.guard('authored_normal','authored or non-area-weighted')
    def test_09_authored_far(self):
        s,p,t,m,a=self.model('authored_far');normal_score(s,a,p,m['cert'])
        self.assertGreater(m['cert']['normal_audit']['unchanged_original_normals'],0)
    def test_10_halo_guard(self):self.guard('halo_boundary','normal incident halo outside patch')
    def test_11_normal_map(self):self.guard('normal_map','normal map transfer unsupported')
    def test_12_no_normal(self):self.guard('no_normal','packed float32 NORMAL required')
    def test_13_protected(self):self.guard('protected','protected face')
    def test_14_split(self):self.guard('split_seam','invalid source')
    def test_15_occluded(self):self.guard('occluder','occluded or grazing')
    def test_16_missing(self):
        for mode in ('missing_B','missing_C'):
            *_,r,raw=self.trial(mode=mode);self.assertEqual(r['status'],'overlay_only');self.assertIsNone(raw)
    def test_17_unapproved(self):
        s,p,q,res,r,raw=self.trial();self.assertTrue(raw);self.assertFalse(r['authorized']);self.assertFalse(r['physical_evidence'])
        self.assertEqual(verify(s,p,q,res,digest(q),digest(res),r,raw,r['sha256']),s.raw)
    def test_18_shared_false(self):
        *_,r,raw=self.trial('intended_add','shared_false');self.assertTrue(raw);self.assertFalse(r['authorized'])
    def test_19_candidate_tamper(self):
        s,p,q,res,r,raw=self.trial()
        with self.assertRaisesRegex(ValueError,'preview replay mismatch'):verify(s,p,q,res,digest(q),digest(res),r,raw+b'x',r['sha256'])
    def test_20_receipt_tamper(self):
        s,p,q,res,r,raw=self.trial();bad=copy.deepcopy(r);bad['certificate']['normal_audit']['refreshed_original_vertices']=[]
        with self.assertRaisesRegex(ValueError,'preview replay mismatch'):verify(s,p,q,res,digest(q),digest(res),bad,raw,r['sha256'])
    def test_21_range_pin(self):
        s,p,q,res,r,raw=self.trial();res['rows'][0]['range']=None
        with self.assertRaisesRegex(ValueError,'external range pins'):preview(s,p,q,res,digest(q),r['response_sha256'])
    def test_22_no_preview_source(self):
        s,p,t,m,a=self.model()
        with self.assertRaisesRegex(ValueError,'unapproved candidate source refused'):contract(a,p|dict(source_sha256=a.source_sha256))
    def test_23_cli(self):
        path,s,p,t=self.case('add_round');spec=self.root/'proposal.json';qpath=self.root/'req.json';respath=self.root/'res.json';out=self.root/'preview';copy_path=self.root/'rollback.glb'
        spec.write_bytes(canonical(p));base=['--mesh',str(path),'--proposal',str(spec),'--expected-source',s.source_sha256]
        main(['plan',*base,'--out',str(qpath)]);q=json.loads(qpath.read_bytes());res=acquisition(s,p,q,t,'honest');respath.write_bytes(canonical(res))
        args=base+['--request',str(qpath),'--response',str(respath),'--expected-request',digest(q),'--expected-response',digest(res)]
        main(['preview',*args,'--out',str(out)]);r=json.loads((out/'receipt.json').read_bytes());check=args+['--preview-dir',str(out),'--expected-receipt',r['sha256']]
        main(['verify',*check]);main(['rollback',*check,'--out',str(copy_path)]);self.assertEqual(copy_path.read_bytes(),s.raw)
        with self.assertRaises((FileExistsError,ValueError)):main(['preview',*args,'--out',str(out)])
    def test_24_normal_math(self):
        v=np.array([[0,0,0],[2,0,0],[0,1,0],[0,0,1]],float)
        f=np.array([[0,1,2],[0,3,1],[0,2,3],[1,3,2]])
        n,ids=local_geometric(v,f,np.array([0,1]))
        self.assertEqual(ids.tolist(),[0,1,2,3]);self.assertTrue(np.allclose(n,independent_normals(v,f,[0,1]),atol=1e-12))
    def test_25_old_schema_separate(self):
        _,s,p,_=self.case('add_round')
        with self.assertRaisesRegex(ValueError,'normal/tangent/custom'):old.request(s,p)
    def test_26_immutable_source(self):
        path,s,p,t=self.case('add_round');self.trial()
        self.assertEqual(sha(path.read_bytes()),s.source_sha256)
