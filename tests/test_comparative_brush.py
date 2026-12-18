import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import unittest,copy,tempfile
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from fixture_views import N,save_views,write,project
from fixture_edits import constraints,json_hash,rollback,hash_grid
from comparative_brush import (METHODS,KIND,validate_stroke,stroke_mask,suggest,donors,verified,preview,undo_preview,
                               validate_target,context,range_plan,load_case)

def stroke(op='subtract',start=30,stop=35,parts=2):
    return dict(version=1,axis=1,across=0,start=start,stop=stop,cross_lo=[8,16],cross_hi=[56,48],parts=parts,operation=op)

def simple():
    a=np.zeros((N,)*3,bool);a[20:27,18:50,28:35]=True;a[38:46,18:50,27:36]=True;a[17:49,12:23,27:36]=True
    return a

def ev(t,b,axis='z',samples=()):
    obs={}
    for v in (axis+'+',axis+'-'):
        m=(project(t,v)>0).astype('u1')*255
        obs[v]={'mask':m,'clay':m}
    return constraints(axis,b,obs,dict(version=1,kind=KIND,samples=list(samples)),json_hash([axis,list(samples)]))

class Geometry(unittest.TestCase):
    def test_fixed_bridge(self):
        t=simple();b=t.copy();b[26:39,30:35,30:33]=True
        for method in METHODS:
            a,info=suggest(b,stroke(),method);np.testing.assert_array_equal(a,t);self.assertEqual(info['state'],'hypothesis_only')
    def test_add_segment(self):
        t=simple();b=t.copy();b[20:27,30:35,28:35]=False
        for method in METHODS:
            a,info=suggest(b,stroke('add'),method);np.testing.assert_array_equal(a,t);self.assertGreater(info['changed_cells'],0)
    def test_mixed(self):
        t=simple();b=t.copy();b[20:27,30:35,28:35]=False;b[22:29,30:35,30:37]=True
        a,_=suggest(b,stroke('both'),'fitted');np.testing.assert_array_equal(a,t)
    def test_adaptive_taper(self):
        t=np.zeros((N,)*3,bool)
        for y in range(18,50):
            w=4+(y-18)//5;t[18:18+w,y,26:30+(y-18)//6]=True;t[40:46,y,27:36]=True
        t[17:47,12:21,26:36]=True
        b=t.copy();b[24:41,30:35,28:31]=True
        a,_=suggest(b,stroke(),'fixed');c,_=suggest(b,stroke(),'caliper')
        self.assertLess(int((c!=t).sum()),int((a!=t).sum()))
    def test_thickness_independent(self):
        t=simple();b=t.copy();b[20:27,30:35,32:35]=False
        a,i=suggest(b,stroke('add'),'caliper');self.assertEqual(i['sections'][0]['parts'][0]['width'],7)
        self.assertEqual(i['sections'][0]['parts'][0]['thickness'],7);np.testing.assert_array_equal(a,t)
    def test_no_extrapolation(self):
        b=simple();b[20:27,45:50,28:35]=False
        for m in METHODS:
            a,i=suggest(b,stroke('add',45,50),m);self.assertEqual(i['reason'],'missing_bracketing_donors');np.testing.assert_array_equal(a,b)
    def test_contiguous_only(self):
        b=simple();b[26:39,29,30:33]=True
        self.assertEqual(donors(b,stroke())[1],'missing_bracketing_donors')
    def test_clipped_donor(self):
        b=simple();s=stroke();s['cross_lo'][0]=20
        self.assertEqual(donors(b,s)[1],'missing_bracketing_donors')
    def test_wrong_parts(self):
        b=simple();self.assertEqual(donors(b,stroke(parts=1))[1],'missing_bracketing_donors')
    def test_axis_permutation(self):
        t=simple();b=t.copy();b[26:39,30:35,30:33]=True
        p=(1,2,0);s=stroke();s['axis']=p.index(1);s['across']=p.index(0)
        a,_=suggest(b.transpose(p).copy(),s,'caliper');np.testing.assert_array_equal(a,t.transpose(p))
    def test_original_immutable(self):
        b=simple();orig=b.copy();suggest(b,stroke(),'fitted');np.testing.assert_array_equal(b,orig)
    def test_invalid_stroke_axis(self):
        s=stroke();s['across']=s['axis']
        with self.assertRaises(ValueError):validate_stroke(s)
    def test_invalid_stroke_length(self):
        with self.assertRaises(ValueError):validate_stroke(stroke(start=1,stop=50))
    def test_invalid_stroke_bounds(self):
        s=stroke();s['cross_hi']=[65,48]
        with self.assertRaises(ValueError):validate_stroke(s)
    def test_outside_roi(self):
        b=simple();a=b.copy();a[20,24,30]=False
        with self.assertRaises(ValueError):validate_target(b,a,stroke())
    def test_wrong_sign(self):
        b=simple();a=b.copy();a[30,30,30]=True
        with self.assertRaises(ValueError):validate_target(b,a,stroke('subtract'))

class Gate(unittest.TestCase):
    def test_verified_true_bridge(self):
        t=simple();b=t.copy();b[26:39,30:35,30:33]=True;e=ev(t,b)
        a,r=verified(b,e,stroke());np.testing.assert_array_equal(a,t);np.testing.assert_array_equal(rollback(a,r['journal']),b)
    def test_no_supported_addition_from_silhouette_only(self):
        t=simple();b=t.copy();b[20:27,30:35,28:35]=False;e=ev(t,b)
        a,r=verified(b,e,stroke('add'));np.testing.assert_array_equal(a,b);self.assertIsNone(r['journal'])
    def test_measured_hit_only(self):
        t=simple();b=t.copy();b[20:27,30:35,34]=False;sample=dict(camera='z+',pixel_xy=[21,63-31],code=35);e=ev(t,b,samples=[sample])
        a,r=verified(b,e,stroke('add'));self.assertEqual(int((a!=b).sum()),1);self.assertTrue(a[21,31,34])
    def test_hidden_preview_not_commit(self):
        t=simple();b=t.copy();b[26:39,30:35,30:33]=True;e=ev(t,b,'x')
        raw,_=suggest(b,stroke(),'caliper');a,r=preview(b,raw,e,stroke())
        self.assertEqual(r['status'],'inferred_preview_not_commit');self.assertGreater(r['journal']['payload']['unsupported_removals'],0)
        np.testing.assert_array_equal(a,t);np.testing.assert_array_equal(undo_preview(a,r['journal']),b)
        v,_=verified(b,e,stroke(),raw);np.testing.assert_array_equal(v,b)
    def test_intentional_visible_web_blocks_preview(self):
        b=simple();b[26:39,30:35,30:33]=True;e=ev(b,b,'z')
        raw,_=suggest(b,stroke(),'caliper');a,r=preview(b,raw,e,stroke());np.testing.assert_array_equal(a,b)
        self.assertIn('new_observation_regression',r['reasons'])
    def test_intentional_hidden_web_ambiguous(self):
        b=simple();b[26:39,30:35,30:33]=True;e=ev(b,b,'x');raw,_=suggest(b,stroke(),'caliper')
        a,r=preview(b,raw,e,stroke());self.assertEqual(r['status'],'inferred_preview_not_commit');self.assertTrue((a!=b).any())
        # Intended web is unobservably different — cannot certify this preview.
        v,_=verified(b,e,stroke(),raw);np.testing.assert_array_equal(v,b)
    def test_preview_tamper(self):
        b=simple();b[26:39,30:35,30:33]=True;t=simple();a,r=preview(b,t,ev(t,b,'x'),stroke())
        j=copy.deepcopy(r['journal']);j['payload']['removed'].pop()
        with self.assertRaises(ValueError):undo_preview(a,j)
    def test_preview_stale(self):
        b=simple();b[26:39,30:35,30:33]=True;t=simple();a,r=preview(b,t,ev(t,b,'x'),stroke())
        with self.assertRaises(ValueError):undo_preview(b,r['journal'])
    def test_known_empty_blocks_add(self):
        t=simple();e=ev(t,t,'z');a=t.copy();a[29,31,31]=True
        result,r=preview(t,a,e,stroke('add'));np.testing.assert_array_equal(result,t);self.assertIn('addition_in_certified_empty_space',r['reasons'])
    def test_conflict_blocks_both(self):
        t=simple();b=t.copy();b[26:39,30:35,30:33]=True;e=ev(t,b);e.conflicts=1
        a,r=verified(b,e,stroke());p,j=preview(b,t,e,stroke());np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(p,b)
        self.assertIn('conflicting_source_evidence',j['reasons'])
    def test_range_quota_and_input_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);t=simple();b=t.copy();b[26:39,30:35,30:33]=True
            save_views(p/'packet',t,'z');np.save(p/'packet/candidate.npy',b);write(p/'stroke.json',stroke())
            raws={m:suggest(b,stroke(),m)[0] for m in METHODS};r=range_plan(p,raws)
            self.assertEqual(r['camera'],'z+');self.assertEqual(len(set(map(tuple,r['pixels']))),16)
            self.assertEqual(r,range_plan(p,raws));(p/'truth.npy').touch()
            with self.assertRaises(ValueError):load_case(p)

if __name__=='__main__':unittest.main()
