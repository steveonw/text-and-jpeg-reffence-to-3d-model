import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest
from pathlib import Path
import numpy as np
from fixture_views import N,AXES,project
from fixture_edits import hash_grid,rollback
from comparative_brush import context
from brush_certification import *
from test_brush_disagreement import case,reply,doc
from test_comparative_brush import simple,stroke,ev

class Certification(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.t=simple();self.b=self.t.copy();self.b[26:39,30:35,30:33]=True
        self.p=case(Path(self.tmp.name)/'case',self.t,self.b)
        self.v,self.i=hypotheses(self.b,stroke())
        self.prefix=plan(self.p,list(AXES),'weighted',self.v,self.i)['rays'][:4]
        self.z=reply(self.t,self.prefix)
    def tearDown(self):self.tmp.cleanup()
    def follow(self,policy='certify',z=None,views=list(AXES)):
        return plan(self.p,views,policy,self.v,self.i,self.prefix,self.z if z is None else z)
    def test_same_initial(self):
        for m in ('weighted','staged',*NEW):
            self.assertEqual(plan(self.p,list(AXES),m,self.v,self.i)['rays'][:4],self.prefix)
    def test_matched_budget(self):
        for m in NEW:
            r=self.follow(m);self.assertEqual(r['rays'][:4],self.prefix);self.assertEqual(len({sample_key(q) for q in r['rays']}),16)
    def test_deterministic(self):self.assertEqual(self.follow(),self.follow())
    def test_changed_prefix(self):
        z=[dict(q) for q in self.z];z[0]['pixel_xy']=[0,0]
        with self.assertRaises(ValueError):self.follow(z=z)
    def test_bad_depth(self):
        z=[dict(q) for q in self.z];z[0]['code']=65
        with self.assertRaises(ValueError):self.follow(z=z)
    def test_unavailable_camera(self):
        with self.assertRaises(ValueError):self.follow(views=[])
    def test_no_camera(self):self.assertEqual(plan(self.p,[],'certify',self.v,self.i)['rays'],[])
    def test_partition(self):
        e=ev(self.t,self.b,'x',self.z);g=ghost_arrays(self.b,e,stroke(),self.v)
        self.assertEqual(sum(a.sum() for a in g.values()),np.logical_or.reduce([self.b!=a for a in self.v.values()]).sum())
        self.assertTrue(np.all(np.sum(list(g.values()),axis=0)<=1))
    def test_blocked_occupied(self):
        e=ev(self.t,self.b,'x');e.occupied[28,31,31]=True
        g=ghost_arrays(self.b,e,stroke(),self.v);self.assertTrue(g['remove_blocked'][28,31,31])
    def test_direct_free(self):
        e=ev(self.t,self.b,'x');e.free[28,31,31]=True
        self.assertTrue(ghost_arrays(self.b,e,stroke(),self.v)['remove_supported'][28,31,31])
    def test_ghost_mutation(self):
        self.v[next(iter(self.v))][0,0,0]=True
        with self.assertRaises(ValueError):self.follow()
    def test_outside_roi(self):
        a=self.b.copy();a[20,24,30]=False
        with self.assertRaises(ValueError):ghost_arrays(self.b,ev(self.t,self.b),stroke(),{hash_grid(a):a})
    def test_known_front(self):
        e=ev(self.t,self.b,'x');v='z+';e.occupied[20,31,30]=True
        c=np.zeros((N,N),np.int16);self.assertFalse(feasible_codes(e,v,c)[N-1-31,20])
        c[N-1-31,20]=31;self.assertTrue(feasible_codes(e,v,c)[N-1-31,20])
    def test_gain_exact(self):
        r=np.zeros_like(self.b,dtype=np.float32);a=r.copy();r[20,31,31:35]=1;a[20,31,30]=1
        codes=np.full((1,N,N),31,np.int16);w=np.ones_like(codes,float)
        self.assertEqual(support_gain(r,a,'z+',codes,w)[N-1-31,20],5)
    def test_hypothetical_not_evidence(self):
        b,e,s=context(self.p,doc(self.z));f=e.free.copy();o=e.occupied.copy()
        scen,_=scenario_maps(b,e,list(AXES),self.v,self.i,load_case(self.p)[2],self.z)
        for c,w in scen.values():self.assertTrue(np.allclose(w.sum(0)[w.sum(0)>0],1))
        r=b.astype(float);a=(~b).astype(float);schedule_discount(r,a,*scen['z+'],'z+',20,32)
        np.testing.assert_array_equal(f,e.free);np.testing.assert_array_equal(o,e.occupied)
    def test_unknown_retained(self):self.assertTrue(self.follow()['unknown_alternative'])
    def test_gate_and_rollback(self):
        req=self.follow()['rays'];a,r=review(self.p,doc(reply(self.t,req)),self.v)
        self.assertFalse(np.any((self.b==self.t)&(a!=self.t)));self.assertTrue(r['ghost_is_not_committed'])
        if r['verified']['journal']:np.testing.assert_array_equal(rollback(a,r['verified']['journal']),self.b)
    def test_planning_no_mutation(self):
        before=self.b.copy();self.follow();np.testing.assert_array_equal(np.load(self.p/'packet/candidate.npy'),before)
    def test_no_ray_no_new_authority(self):
        a,r=review(self.p,doc(),self.v);self.assertTrue(r['ghost_ledger']['unknown_alternative']);self.assertTrue(r['ghost_is_not_committed'])
    def test_conflict_ledger(self):
        e=ev(self.t,self.b);e.conflicts=1;self.assertTrue(ledger(self.b,e,stroke(),self.v)['global_conflict'])
if __name__=='__main__':unittest.main()
