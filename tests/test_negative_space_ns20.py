import copy,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load,sha
from negative_space_ns12 import canonical,digest
from negative_space_ns20 import build,request,preview,verify,contract,TriRay
from negative_space_ns20_trial import fixture,acquisition,audit_candidate,holdout,Oracle
from negative_space_ns20_cli import main

class NS20(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.cache={}
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def case(self,f):
        if f not in self.cache:
            raw,p,t=fixture(f,20201219,dense_n=175);path=self.root/(f+'.glb');path.write_bytes(raw);self.cache[f]=(path,load(path),p,t)
        return self.cache[f]
    def run_case(self,f='through',mode='honest'):
        _,s,p,t=self.case(f);q=request(s,p);res=acquisition(s,p,q,t,mode);r,raw=preview(s,p,q,res,digest(q),digest(res));return s,p,t,q,res,r,raw
    def guard(self,f,msg):
        _,s,p,_=self.case(f)
        with self.assertRaisesRegex(ValueError,msg):request(s,p)
    def audit(self,f):
        s,p,t,q,res,r,raw=self.run_case(f);self.assertTrue(raw)
        path=self.root/'candidate.glb';path.write_bytes(raw);a=load(path)
        z=audit_candidate(s,a,p,r['certificate'],t);h=holdout(s,a,p,t,Oracle(s,p,t))
        self.assertTrue(h['correct']);self.assertLess(z['max_normal_error_deg'],.001)
        self.assertEqual(verify(s,p,q,res,digest(q),digest(res),r,raw,r['sha256']),s.raw)
        return r,z
    def test_01_through(self):
        r,z=self.audit('through');self.assertEqual(r['selected'],'through');self.assertEqual(z['euler_delta'],-2);self.assertEqual(r['certificate']['floor_count'],0)
    def test_02_pocket(self):
        r,z=self.audit('pocket');self.assertEqual(r['selected'],'pocket');self.assertEqual(z['euler_delta'],0);self.assertGreater(r['certificate']['floor_count'],0)
    def test_03_oval_through(self):self.audit('oval_through')
    def test_04_oval_pocket(self):self.audit('oval_pocket')
    def test_05_dense(self):
        _,s,p,t=self.case('dense_through');self.assertGreater(len(s.faces),100000);m=build(s,p);q=request(s,p,m);self.assertTrue(q['coverage'])
    def test_06_unchanged(self):
        *_,r,raw=self.run_case('solid');self.assertEqual(r['status'],'no_edit_supported');self.assertIsNone(raw)
    def test_07_hidden_indistinguishable(self):
        _,s,p,t=self.case('solid');_,h,hp,ht=self.case('hidden_cavity');self.assertEqual(s.raw,h.raw);self.assertEqual(p,hp)
        q=request(s,p);self.assertEqual(acquisition(s,p,q,t,'honest'),acquisition(h,hp,q,ht,'honest'))
    def test_08_wrong_floor(self):
        *_,r,raw=self.run_case('wrong_depth');self.assertIsNone(raw);self.assertEqual(r['status'],'overlay_only')
    def test_09_double_pocket(self):
        *_,r,raw=self.run_case('double_pocket');self.assertIsNone(raw);self.assertEqual(r['status'],'overlay_only')
    def test_10_missing(self):
        *_,r,raw=self.run_case(mode='missing');self.assertIsNone(raw);self.assertTrue(r['missing'])
    def test_11_mask_only(self):
        *_,r,raw=self.run_case(mode='mask_only');self.assertIsNone(raw);self.assertTrue(r['missing'])
    def test_12_one_false(self):
        *_,r,raw=self.run_case(mode='one_false');self.assertIsNone(raw);self.assertNotEqual(r['family_winners']['B'],r['family_winners']['C'])
    def test_13_shared_false(self):
        *_,r,raw=self.run_case(mode='shared_false');self.assertTrue(raw);self.assertEqual(r['selected'],'pocket');self.assertFalse(r['authorized'])
    def test_14_protected(self):self.guard('protected','protected or unscoped')
    def test_15_protected_halo(self):self.guard('protected_halo','protected normal incident halo')
    def test_16_scope(self):self.guard('scope','normal incident halo outside patch')
    def test_17_mismatch(self):self.guard('mismatch','unmatched projected interface')
    def test_18_obstacle(self):self.guard('obstacle','swept prism')
    def test_19_blocked_background(self):self.guard('blocked_background','insufficient clear/floor/wall')
    def test_20_floor(self):self.guard('thin','floor not strictly')
    def test_21_split(self):self.guard('split','invalid source')
    def test_22_open(self):self.guard('open','invalid source')
    def test_23_authored(self):self.guard('authored','authored or non-area-weighted')
    def test_24_alias(self):self.guard('alias','distinct declared')
    def test_25_parallel(self):self.guard('parallel','independent nonopposite')
    def test_26_normal_map(self):self.guard('normal_map','normal map')
    def test_27_no_normal(self):self.guard('no_normal','packed float32 NORMAL')
    def test_28_tri_state(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]);f=np.array([[0,1,2]])
        a=TriRay(v,f,np.array([0.,0.,1.]))
        self.assertEqual(a.cast(np.array([.2,.2,.4]))[0][0]['state'],'hit')
        self.assertEqual(a.cast(np.array([2.,2.,.4]))[0][0]['state'],'clear')
        self.assertEqual(a.cast(np.array([.5,.5,.4]))[0][0]['state'],'unavailable')
        b=TriRay(v,f,np.array([1.,0.,0.]));self.assertEqual(b.cast(np.array([0.,.2,0.]))[0][0]['state'],'unavailable')
    def test_29_clear_not_missing(self):
        s,p,t,q,res,r,raw=self.run_case()
        i=next(i for i,r in enumerate(res['rows']) if r['state']=='clear');res=copy.deepcopy(res);res['rows'][i]['state']='unavailable'
        r,raw=preview(s,p,q,res,digest(q),digest(res));self.assertIsNone(raw);self.assertIn(i,r['missing'])
    def test_30_range_pin(self):
        s,p,t,q,res,r,raw=self.run_case();res['rows'][0]['state']='unavailable'
        with self.assertRaisesRegex(ValueError,'external range pins'):preview(s,p,q,res,digest(q),r['response_sha256'])
    def test_31_tampered_receipt(self):
        s,p,t,q,res,r,raw=self.run_case();bad=copy.deepcopy(r);bad['certificate']['euler_delta']=0
        with self.assertRaisesRegex(ValueError,'preview replay mismatch'):verify(s,p,q,res,digest(q),digest(res),bad,raw,r['sha256'])
    def test_32_tampered_candidate(self):
        s,p,t,q,res,r,raw=self.run_case()
        with self.assertRaisesRegex(ValueError,'preview replay mismatch'):verify(s,p,q,res,digest(q),digest(res),r,raw+b'0',r['sha256'])
    def test_33_response_schema(self):
        s,p,t,q,res,r,raw=self.run_case();res['rows'][0]['state']='clear';res['rows'][0]['value']=1.
        with self.assertRaisesRegex(ValueError,'null range'):preview(s,p,q,res,digest(q),digest(res))
    def test_34_same_packet(self):
        _,s,p,t=self.case('through');_,a,ap,at=self.case('pocket');self.assertEqual(s.raw,a.raw);self.assertEqual(p,ap);self.assertEqual(request(s,p),request(a,ap))
    def test_35_no_unapproved_source(self):
        s,p,t,q,res,r,raw=self.run_case();path=self.root/'unapproved.glb';path.write_bytes(raw);a=load(path)
        with self.assertRaisesRegex(ValueError,'unapproved candidate'):contract(a,p|dict(source_sha256=a.source_sha256))
    def test_36_cli(self):
        path,s,p,t=self.case('pocket');spec=self.root/'proposal.json';req=self.root/'req.json';resp=self.root/'resp.json';out=self.root/'preview';rb=self.root/'rollback.glb'
        spec.write_bytes(canonical(p));base=['--mesh',str(path),'--proposal',str(spec),'--expected-source',s.source_sha256]
        main(['plan',*base,'--out',str(req)]);q=json.loads(req.read_bytes());res=acquisition(s,p,q,t,'honest');resp.write_bytes(canonical(res))
        args=base+['--request',str(req),'--response',str(resp),'--expected-request',digest(q),'--expected-response',digest(res)]
        main(['preview',*args,'--out',str(out)]);r=json.loads((out/'receipt.json').read_bytes());check=args+['--preview-dir',str(out),'--expected-receipt',r['sha256']]
        main(['verify',*check]);main(['rollback',*check,'--out',str(rb)]);self.assertEqual(rb.read_bytes(),s.raw)
        with self.assertRaises((FileExistsError,ValueError)):main(['preview',*args,'--out',str(out)])
    def test_37_source_unchanged(self):
        path,s,p,t=self.case('pocket');self.run_case('pocket');self.assertEqual(sha(path.read_bytes()),s.source_sha256)
