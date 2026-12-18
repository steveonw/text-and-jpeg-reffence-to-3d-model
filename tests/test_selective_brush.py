import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import copy,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from fixture_views import N
from fixture_edits import hash_grid,rollback,replay,LIMIT
from comparative_brush import verified,stroke_mask
from selective_brush import CAP,POLICIES,connected,bisect,search,review
from test_comparative_brush import simple,stroke,ev
from test_brush_disagreement import case,doc,reply

def ids(coords):return tuple(sorted(np.ravel_multi_index(np.asarray(coords).T,(N,)*3).tolist()))
def selective_case():
    # Connected strip with a directly supported extra spur and a supported
    # but currently topology-blocked isolated addition.
    t=np.zeros((N,)*3,bool);t[20:32,18:50,28:34]=True
    b=t.copy();b[32:37,30:35,28:33]=True
    # Remove detached true section of a thin extension, with a known hit but
    # no observed bridge leading to it; do not hallucinate connecting cells.
    t[31:40,30:35,32]=True
    s=stroke('both',parts=1);e=ev(t,b,'x')
    e.free[32:37,30:35,28:31]=True;e.occupied[39,32,32]=True
    return t,b,e,s
class Geometry(unittest.TestCase):
    def test_connected_sign_agnostic(self):
        x=ids([(1,1,1),(1,1,2),(2,1,2),(5,5,5)])
        self.assertEqual([len(g) for g in connected(x)],[3,1])
    def test_corner_not_connected(self):
        self.assertEqual(len(connected(ids([(1,1,1),(2,2,2)]))),2)
    def test_empty(self):self.assertEqual(connected([]),[])
    def test_bisect(self):
        a=ids([(x,2,3) for x in range(10,18)])
        b=bisect(a);self.assertEqual(sorted(i for c in b for i in c),list(a));self.assertEqual(len(b),2)
    def test_bisect_single(self):self.assertEqual(bisect(ids([(1,2,3)])),[])
    def test_split_preserves_connected_children(self):
        q=ids([(1,i,1) for i in range(9)]+[(i,0,1) for i in range(2,9)]+[(i,8,1) for i in range(2,9)])
        for g in bisect(q):self.assertEqual(connected(g),[g])
    def test_group_order(self):
        a=ids([(5,5,5),(8,8,8),(1,1,1)]);self.assertEqual(connected(a),[(x,) for x in a])
class Safety(unittest.TestCase):
    def setUp(self):self.t,self.b,self.e,self.s=selective_case()
    def test_batch_same(self):
        a,r=search(self.b,self.e,self.s,'batch');g,_=verified(self.b,self.e,self.s);np.testing.assert_array_equal(a,g);self.assertEqual(r['attempts'],0)
    def test_never_loses_baseline(self):
        batch,_=search(self.b,self.e,self.s,'batch')
        for p in ('connected','split'):
            a,r=search(self.b,self.e,self.s,p);self.assertFalse(np.any((batch!=self.b)&(batch!=a)))
    def test_no_unsupported_bridge(self):
        a,r=search(self.b,self.e,self.s);self.assertFalse(a[39,32,32]);self.assertFalse(np.any((~self.b&a)&~self.e.occupied))
    def test_direct_support_only(self):
        a,r=search(self.b,self.e,self.s);self.assertFalse(np.any((self.b&~a)&~self.e.free));self.assertFalse(np.any((~self.b&a)&~self.e.occupied))
    def test_connected_result_gate(self):
        a,r=search(self.b,self.e,self.s);self.assertLessEqual(ndi.label(a)[1],ndi.label(self.b)[1]);self.assertLessEqual(r['attempts'],CAP)
    def test_aggregate_rollback(self):
        a,r=search(self.b,self.e,self.s);self.assertIsNotNone(r['journal']);np.testing.assert_array_equal(rollback(a,r['journal']),self.b);np.testing.assert_array_equal(replay(self.b,r['journal'],self.e),a)
    def test_no_input_mutation(self):
        b=self.b.copy();f=self.e.free.copy();o=self.e.occupied.copy();search(self.b,self.e,self.s);np.testing.assert_array_equal(b,self.b);np.testing.assert_array_equal(f,self.e.free);np.testing.assert_array_equal(o,self.e.occupied)
    def test_repeat_exact(self):
        a,r=search(self.b,self.e,self.s);a2,r2=search(self.b,self.e,self.s);np.testing.assert_array_equal(a,a2);self.assertEqual(r,r2)
    def test_conflict_deferred(self):
        self.e.conflicts=1;a,r=search(self.b,self.e,self.s);np.testing.assert_array_equal(a,self.b);self.assertEqual(r['attempts'],0);self.assertIsNone(r['journal'])
    def test_clean_control(self):
        e=ev(self.b,self.b,'x');a,r=search(self.b,e,self.s);np.testing.assert_array_equal(a,self.b);self.assertEqual(r['committed_cells'],0)
    def test_cap(self):
        a,r=search(self.b,self.e,self.s,cap=0);np.testing.assert_array_equal(a,verified(self.b,self.e,self.s)[0]);self.assertEqual(r['attempts'],0)
    def test_invalid_cap(self):
        for q in (-1,49,True):
            with self.assertRaises(ValueError):search(self.b,self.e,self.s,cap=q)
    def test_bad_policy(self):
        with self.assertRaises(ValueError):search(self.b,self.e,self.s,'imaginary')
    def test_stroke_sign(self):
        for op in ('add','subtract'):
            s=stroke(op,parts=1);a,r=search(self.b,self.e,s)
            self.assertFalse(np.any((self.b!=a)&~stroke_mask(s)));self.assertFalse(np.any((self.b&~a) if op=='add' else (~self.b&a)))
    def test_protected(self):
        self.e.protected[35,32,29]=True;a,r=search(self.b,self.e,self.s);self.assertTrue(a[35,32,29])
    def test_journal_tamper(self):
        a,r=search(self.b,self.e,self.s);j=copy.deepcopy(r['journal']);j['proposal']['id']='changed'
        with self.assertRaises(ValueError):rollback(a,j)
    def test_partition_unresolved(self):
        a,r=search(self.b,self.e,self.s);self.assertEqual(r['available_cells'],r['committed_cells']+r['unresolved_supported'])
    def test_group_split_recovers_partial_all(self):
        # True shape has a side connector hidden from the limited evidence;
        # supported removal deletes the false central bridge and a harmless
        # spur. The full batch disconnects; splitting can remove the spur.
        b=np.zeros((N,)*3,bool);b[20:27,18:50,29:34]=True;b[34:41,18:50,29:34]=True;b[26:35,30:35,30:33]=True;b[41:45,30:35,30:33]=True
        t=b.copy();t[27:34,30:35,30:33]=False;t[41:45,30:35,30:33]=False;t[26:35,40:43,30:33]=True
        e=ev(t,b,'x');e.free[27:34,30:35,30:33]=True;e.free[41:45,30:35,30:33]=True
        s=stroke('subtract',parts=2);old,_=search(b,e,s,'batch');new,r=search(b,e,s,'split')
        self.assertGreater((b!=new).sum(),(b!=old).sum());self.assertFalse(np.any((b==t)&(new!=t)));self.assertEqual(ndi.label(new)[1],1)
if __name__=='__main__':unittest.main()
