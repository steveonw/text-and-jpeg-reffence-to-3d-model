import copy,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load,sha,topology
from negative_space_ns12 import canonical,digest,EPS
from negative_space_ns18 import build,request,preview,verify,contract,split_poly,fan,directed_edges,cycle,sign_field
from negative_space_ns18_trial import fixture,acquisition,Oracle,signed_volume
from negative_space_ns18_cli import main

class NS18(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.cache={}
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def case(self,name):
        if name not in self.cache:
            seed=1801 if name in ('add_round','intended_add','hidden_cavity') else 1818
            raw,p,t=fixture(name,seed);path=self.root/(name+'.glb');path.write_bytes(raw);s=load(path)
            self.cache[name]=(path,s,p,t)
        return self.cache[name]
    def run_case(self,name,mode='honest'):
        path,s,p,t=self.case(name);q=request(s,p);res=acquisition(s,p,q,t,mode);rec,raw=preview(s,p,q,res,digest(q),digest(res));return path,s,p,t,q,res,rec,raw
    def guard(self,name,msg):
        _,s,p,_=self.case(name)
        with self.assertRaisesRegex(ValueError,msg):request(s,p)
    def test_01_add(self):
        path,s,p,t,q,res,r,raw=self.run_case('add_round');self.assertEqual(r['status'],'unapproved_preview');self.assertFalse(r['authorized']);self.assertFalse(r['physical_evidence']);self.assertTrue(raw)
        self.assertEqual(sha(path.read_bytes()),s.source_sha256)
    def test_02_cut(self):
        _,s,p,t,q,res,r,raw=self.run_case('cut_round');m=build(s,p);self.assertLess(signed_volume(m['v'],m['f'])-signed_volume(s.positions,s.faces),0)
    def test_03_add_volume(self):
        _,s,p,t=self.case('add_round');m=build(s,p);dv=signed_volume(m['v'],m['f'])-signed_volume(s.positions,s.faces)
        self.assertGreater(dv,0);self.assertAlmostEqual(dv,Oracle(s,p,t).volume(),places=6)
    def test_04_closed(self):
        _,s,p,_=self.case('add_round');c=build(s,p)['cert'];a=c['audit_after']
        self.assertEqual([a[k] for k in ('boundary','nonmanifold','winding','degenerate','duplicate')],[0]*5)
        self.assertEqual(a['euler'],c['audit_before']['euler'])
    def test_05_original_binary(self):
        _,s,p,_=self.case('add_round');m=build(s,p);path=self.root/'candidate.glb';path.write_bytes(m['raw']);a=load(path)
        self.assertEqual(a.binary[:len(s.binary)],s.binary)
        for k,v in s.parts[0].attrs.items():self.assertTrue(np.array_equal(a.parts[0].attrs[k][:len(v)],v))
        self.assertEqual(a.document['images'],s.document['images']);self.assertEqual(a.document['materials'],s.document['materials'])
    def test_06_outside_faces(self):
        _,s,p,_=self.case('add_round');m=build(s,p);c=m['cert'];n=len(c['retained_faces'])
        self.assertTrue(np.array_equal(m['f'][:n],s.faces[c['retained_faces']]))
        self.assertEqual(len(c['touched_faces'])+n,len(s.faces))
    def test_07_shared_edge(self):
        _,s,p,_=self.case('add_round');m=build(s,p);c=m['cert'];rows=[r for r in c['new_vertices'] if r['kind']=='edge_cut'];edges=[tuple(r['source_vertices']) for r in rows]
        self.assertEqual(len(edges),len(set(edges)));self.assertTrue(rows);self.assertEqual(len(c['interface_loop']),c['interface_edges'])
    def test_08_ownership(self):
        _,s,p,_=self.case('add_round');m=build(s,p);a=directed_edges(m['f'][:m['cap_start']]);b=directed_edges(m['inside'])
        for k,es in b.items():
            if len(es)==1:self.assertEqual(a[k],[es[0][::-1]])
    def test_09_exact_zero_edge(self):
        _,s,p,_=self.case('square_exact');c=build(s,p)['cert'];self.assertGreater(c['exact_original_zero_edges'],0)
    def test_10_zero_face_stationary(self):
        _,s,p,_=self.case('square_zero_face');c=build(s,p)['cert'];self.assertTrue(c['zero_faces_stationary']);self.assertTrue(set(c['zero_faces_stationary']).issubset(c['retained_faces']))
    def test_11_near_zero(self):self.guard('near_threshold','near cut threshold')
    def test_12_protected(self):self.guard('protected','protected face')
    def test_13_scope(self):self.guard('scope_boundary','patch boundary')
    def test_14_thin(self):self.guard('thin_wall','swept prism')
    def test_15_obstacle(self):self.guard('obstacle','swept prism')
    def test_16_occluder(self):self.guard('occluder','occluded or grazing')
    def test_17_split(self):self.guard('split_seam','invalid source')
    def test_18_open(self):self.guard('open_mesh','invalid source')
    def test_19_authored_normal(self):self.guard('authored_normal','normal/tangent/custom')
    def test_20_alias(self):self.guard('alias','distinct declared')
    def test_21_parallel(self):self.guard('parallel','independent nonopposite')
    def test_22_fold(self):self.guard('folded','folded or degenerate')
    def test_23_far(self):
        _,s,p,_=self.case('far_component');c=build(s,p)['cert'];self.assertEqual(c['audit_after']['components'],2)
    def test_24_missing(self):
        for mode in ('missing_B','missing_C'):
            *_,rec,raw=self.run_case('add_round',mode);self.assertEqual(rec['status'],'overlay_only');self.assertIsNone(raw)
    def test_25_intended(self):
        *_,rec,raw=self.run_case('intended_add');self.assertIsNone(raw)
    def test_26_one_false(self):
        *_,rec,raw=self.run_case('intended_add','one_false');self.assertIsNone(raw)
    def test_27_shared_false(self):
        *_,rec,raw=self.run_case('intended_add','shared_false');self.assertIsNotNone(raw);self.assertFalse(rec['authorized'])
    def test_28_identical_pair(self):
        _,s,p,t=self.case('add_round');_,s2,p2,t2=self.case('intended_add')
        self.assertEqual(s.raw,s2.raw);self.assertEqual(p,p2);self.assertEqual(request(s,p),request(s2,p2))
    def test_29_hidden(self):
        _,s,p,t=self.case('intended_add');_,s2,p2,t2=self.case('hidden_cavity');q=request(s,p)
        self.assertEqual(acquisition(s,p,q,t,'honest'),acquisition(s2,p2,q,t2,'honest'))
    def test_30_response_pin(self):
        _,s,p,t,q,res,rec,raw=self.run_case('add_round');bad=copy.deepcopy(res);bad['rows'][0]['range']=None
        with self.assertRaisesRegex(ValueError,'external range pins'):preview(s,p,q,bad,digest(q),digest(res))
    def test_31_request_pin(self):
        _,s,p,t,q,res,rec,raw=self.run_case('add_round')
        with self.assertRaisesRegex(ValueError,'external range pins'):preview(s,p,q,res,'0'*64,digest(res))
    def test_32_response_inventory(self):
        _,s,p,t,q,res,rec,raw=self.run_case('add_round');res['rows'].pop()
        with self.assertRaisesRegex(ValueError,'range inventory'):preview(s,p,q,res,digest(q),digest(res))
    def test_33_tampered_receipt(self):
        _,s,p,t,q,res,rec,raw=self.run_case('add_round');bad=copy.deepcopy(rec);bad['authorized']=True
        with self.assertRaisesRegex(ValueError,'preview replay mismatch'):verify(s,p,q,res,digest(q),digest(res),bad,raw,rec['sha256'])
    def test_34_tampered_candidate(self):
        _,s,p,t,q,res,rec,raw=self.run_case('add_round')
        with self.assertRaisesRegex(ValueError,'preview replay mismatch'):verify(s,p,q,res,digest(q),digest(res),rec,raw+b'\0',rec['sha256'])
    def test_35_rollback(self):
        _,s,p,t,q,res,rec,raw=self.run_case('add_round');self.assertEqual(verify(s,p,q,res,digest(q),digest(res),rec,raw,rec['sha256']),s.raw)
    def test_36_src_hash(self):
        _,s,p,_=self.case('add_round')
        with self.assertRaisesRegex(ValueError,'source pin'):contract(s,p|dict(source_sha256='0'*64))
    def test_37_delta(self):
        _,s,p,_=self.case('add_round')
        with self.assertRaisesRegex(ValueError,'signed delta bounds'):contract(s,p|dict(delta=.5))
    def test_38_cli(self):
        path,s,p,t=self.case('add_round');spec=self.root/'proposal.json';qpath=self.root/'req.json';respath=self.root/'res.json';out=self.root/'preview';copy_path=self.root/'rollback.glb'
        spec.write_bytes(canonical(p));base=['--mesh',str(path),'--proposal',str(spec),'--expected-source',s.source_sha256]
        main(['plan',*base,'--out',str(qpath)]);q=json.loads(qpath.read_bytes());res=acquisition(s,p,q,t,'honest');respath.write_bytes(canonical(res))
        args=base+['--request',str(qpath),'--response',str(respath),'--expected-request',digest(q),'--expected-response',digest(res)]
        main(['preview',*args,'--out',str(out)]);r=json.loads((out/'receipt.json').read_bytes())
        check=args+['--preview-dir',str(out),'--expected-receipt',r['sha256']]
        main(['verify',*check]);main(['rollback',*check,'--out',str(copy_path)]);self.assertEqual(copy_path.read_bytes(),s.raw)
        with self.assertRaises((FileExistsError,ValueError)):main(['preview',*args,'--out',str(out)])
    def test_39_split_math(self):
        val=np.array([-1.,1.,2.]);tri=np.array([0,1,2]);edge=lambda i,j:3+min(i,j)+max(i,j)
        self.assertEqual(len(split_poly(tri,val,True,edge)),4);self.assertEqual(len(split_poly(tri,val,False,edge)),3)
    def test_40_cycle(self):
        self.assertEqual(cycle([(2,1),(1,3),(3,2)]),[1,3,2])
        with self.assertRaisesRegex(ValueError,'branches'):cycle([(1,2),(1,3),(3,1)])
