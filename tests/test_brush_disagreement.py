import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest
from pathlib import Path
import numpy as np
from fixture_views import N,AXES,project,save_views,write
from fixture_edits import hash_grid,rollback
from comparative_brush import KIND
from brush_disagreement import (POLICIES,PREFIX,BUDGET,heldout,hypotheses,allowed_views,sample_key,
    visible_disagreement,rank,plan,review,verify_prefix,consistency)
from test_comparative_brush import simple,stroke

def case(root,t,b,s=None,axis='x'):
    root.mkdir();save_views(root/'packet',t,axis);np.save(root/'packet/candidate.npy',b);write(root/'stroke.json',s or stroke());return root
def reply(t,req):
    return [dict(**r,code=int(project(t,r['camera'])[r['pixel_xy'][1],r['pixel_xy'][0]])) for r in req]
def doc(z=()):return dict(version=1,kind=KIND,samples=list(z))
class Core(unittest.TestCase):
    def test_disagreement_exact_not_variance(self):
        a=np.zeros((2,3,3),np.uint8);a[1,1,1]=1;a[1,2,2]=63
        d=visible_disagreement(a,[1,1]);self.assertEqual(d[1,1],.5);self.assertEqual(d[2,2],.5);self.assertEqual(d[0,0],0)
    def test_weighted_votes(self):
        a=np.array([[[1]],[[2]]]);self.assertAlmostEqual(visible_disagreement(a,[1,3])[0,0],.375)
    def test_single_variant(self):
        np.testing.assert_array_equal(visible_disagreement(np.ones((1,3,3)),[1]),np.zeros((3,3)))
    def test_rank_deterministic(self):
        a={'z+':np.ones((N,N)),'z-':np.ones((N,N))};m={v:np.ones((N,N),bool) for v in a}
        self.assertEqual(rank(a,m,16),rank(a,m,16));self.assertEqual(len({sample_key(r) for r in rank(a,m,16)}),16)
    def test_rank_previous_excluded(self):
        a={'z+':np.ones((N,N))};m={'z+':np.ones((N,N),bool)};p=rank(a,m,4)
        self.assertFalse(set(map(sample_key,p))&set(map(sample_key,rank(a,m,12,p))))
    def test_rank_no_cameras(self):self.assertEqual(rank({}, {}, 16),[])
    def test_illegal_views(self):
        for v in (['z+','z+'],['z?'],['front']):
            with self.assertRaises(ValueError):allowed_views(v)
    def test_heldout_correct_uniform_donors(self):
        f=heldout(simple(),stroke())
        for v in f.values():self.assertGreater(v['sections'],0);self.assertEqual(v['wrong'],0)
    def test_heldout_missing_bracket(self):
        s=stroke(start=45,stop=50);self.assertEqual(heldout(simple(),s)['caliper']['sections'],0)
    def test_deduplicate_and_consensus(self):
        t=simple();b=t.copy();b[26:39,30:35,30:33]=True
        vs,i=hypotheses(b,stroke());self.assertEqual(len(vs),2);self.assertIn('consensus',i['aliases'][hash_grid(t)]);np.testing.assert_array_equal(vs[hash_grid(b)],b)
    def test_not_mutating(self):
        b=simple();orig=b.copy();hypotheses(b,stroke());np.testing.assert_array_equal(b,orig)
class Cases(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.t=simple();self.b=self.t.copy();self.b[26:39,30:35,30:33]=True
        self.p=case(self.root/'case',self.t,self.b);self.v,self.i=hypotheses(self.b,stroke())
    def tearDown(self):self.tmp.cleanup()
    def request(self,m,views=tuple(AXES),**kw):return plan(self.p,views,m,self.v,self.i,**kw)
    def test_equal_actual_budget(self):
        for m in POLICIES:
            r=self.request(m);self.assertEqual(len(r['rays']),16);self.assertEqual(len(set(map(sample_key,r['rays']))),16)
    def test_weighted_staged_start_same(self):self.assertEqual(self.request('weighted')['rays'],self.request('staged')['rays'])
    def test_stage_retains_prefix(self):
        p=self.request('staged')['rays'][:4];z=reply(self.t,p);r=self.request('staged',prefix=p,replies=z)
        self.assertEqual(r['rays'][:4],p);self.assertEqual(len(r['rays']),16)
    def test_stage_reject_changed_coordinates(self):
        p=self.request('staged')['rays'][:4];z=reply(self.t,p);z[0]['pixel_xy']=[(p[0]['pixel_xy'][0]+1)%N,p[0]['pixel_xy'][1]]
        with self.assertRaises(ValueError):self.request('staged',prefix=p,replies=z)
    def test_stage_reject_bad_code(self):
        p=self.request('staged')['rays'][:4];z=reply(self.t,p);z[0]['code']=65
        with self.assertRaises(ValueError):self.request('staged',prefix=p,replies=z)
    def test_stage_reject_nonadaptive(self):
        p=self.request('staged')['rays'][:4]
        with self.assertRaises(ValueError):self.request('candidate',prefix=p,replies=reply(self.t,p))
    def test_stage_reject_duplicate(self):
        p=self.request('staged')['rays'][:4];p[1]=p[0]
        with self.assertRaises(ValueError):self.request('staged',prefix=p,replies=reply(self.t,p))
    def test_only_available_cameras(self):
        for m in POLICIES:self.assertTrue(all(r['camera']=='y-' for r in self.request(m,['y-'])['rays']))
    def test_no_camera(self):
        for m in POLICIES:
            r=self.request(m,[]);self.assertEqual(r['rays'],[]);self.assertEqual(r['status'],'no_camera')
    def test_exact_range_can_remove(self):
        r=self.request('disagreement');a,reviewrec=review(self.p,doc(reply(self.t,r['rays'])),self.v)
        self.assertFalse(np.any((self.b==self.t)&(a!=self.t)));self.assertGreater((self.b!=a).sum(),0)
        np.testing.assert_array_equal(rollback(a,reviewrec['verified']['journal']),self.b)
    def test_intentional_control_not_changed(self):
        p=case(self.root/'control',self.b,self.b);r=plan(p,list(AXES),'disagreement',self.v,self.i)
        a,reviewrec=review(p,doc(reply(self.b,r['rays'])),self.v);np.testing.assert_array_equal(a,self.b)
    def test_sealed_cavity_indistinguishable(self):
        a=np.zeros((N,)*3,bool);a[20:44,15:50,24:40]=True;b=a.copy();b[29:35,30:35,29:35]=False
        s=stroke('add',parts=1);p=case(self.root/'cavity',a,b,s);vs,i=hypotheses(b,s)
        r=plan(p,list(AXES),'disagreement',vs,i);self.assertEqual(r['predicted_disagreement_rays'],0);self.assertEqual(r['status'],'indistinguishable_tested_first_hits')
        result,rec=review(p,doc(reply(a,r['rays'])),vs);np.testing.assert_array_equal(result,b);self.assertGreaterEqual(len(rec['compatible']),2)
    def test_changed_hypothesis_rejected(self):
        h=next(iter(self.v));self.v[h][0,0,0]=True
        with self.assertRaises(ValueError):self.request('disagreement')
    def test_range_never_certifies_hidden_material(self):
        p=self.request('staged')['rays'][:4];z=reply(self.t,p);r=self.request('staged',prefix=p,replies=z)
        a,rec=review(self.p,doc(reply(self.t,r['rays'])),self.v)
        self.assertTrue(np.array_equal(np.load(self.p/'packet/candidate.npy'),self.b))
        self.assertTrue(all(k in self.v for k in rec['compatible']))
if __name__=='__main__':unittest.main()
