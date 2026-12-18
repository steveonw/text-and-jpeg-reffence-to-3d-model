import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest
from pathlib import Path
import numpy as np
from fixture_views import N,save_views,write,calibration,project
from fixture_edits import json_hash
from spot_range import request,context,edit,empty_reply,validate_request,rank_pixels,KIND,actionable,plan
from measurement_calipers import profile,estimate,development_demo

class SpotRange(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
        self.truth=np.zeros((N,)*3,bool);self.truth[20:40,20:40,20:40]=True
        self.b=self.truth.copy();self.b[25,25,40:44]=True
        save_views(self.p/'packet',self.truth,'z');np.save(self.p/'packet/candidate.npy',self.b)
        write(self.p/'range.json',dict(version=1,kind=KIND,samples=[]))
        write(self.p/'availability.json',dict(options=['range:z+','range:z-','range:x+'],semantic_note=''))
    def tearDown(self):self.tmp.cleanup()
    def reading(self,r):
        d=project(self.truth,r['camera'])
        return dict(request_sha256=json_hash(r),kind=KIND,calibration=calibration(r['camera']),codes=[int(d[y,x]) for x,y in r['pixels']])
    def test_one_ray(self):
        r=request(self.p,'z+',[[25,38]],1);reply=self.reading(r);b,e=context(self.p,r,reply)
        self.assertTrue(e.free[25,25,43]);self.assertFalse(e.free[26,25,43]);self.assertTrue(e.occupied[25,25,39])
        self.assertFalse(e.occupied[25,25,38])
        a,j=edit(self.p,r,reply);np.testing.assert_array_equal(a,self.truth);self.assertIsNotNone(j['journal'])
    def test_no_reading(self):
        r=request(self.p,'none',[],0);a,j=edit(self.p,r,empty_reply(r));np.testing.assert_array_equal(a,self.b)
    def test_signed_camera(self):
        r=request(self.p,'z-',[[38,38]],1);_,e=context(self.p,r,self.reading(r))
        self.assertTrue(e.occupied[25,25,20]);self.assertFalse(e.free[25,25,43])
    def test_duplicate(self):
        with self.assertRaises(ValueError):request(self.p,'z+',[[1,1]]*4,4)
    def test_partial_quota(self):
        with self.assertRaises(ValueError):request(self.p,'z+',[[1,1]],4)
    def test_unavailable(self):
        with self.assertRaises(ValueError):request(self.p,'y+',[[1,1]],1)
        with self.assertRaises(ValueError):request(self.p,'none',[],1)
    def test_calibration(self):
        r=request(self.p,'z+',[[25,38]],1);reply=self.reading(r);reply['calibration']=calibration('z-')
        with self.assertRaises(ValueError):context(self.p,r,reply)
    def test_short_reply(self):
        r=request(self.p,'z+',[[25,38]],1);reply=self.reading(r);reply['codes']=[]
        with self.assertRaises(ValueError):context(self.p,r,reply)
    def test_invalid_code(self):
        r=request(self.p,'z+',[[25,38]],1);reply=self.reading(r);reply['codes']=[True]
        with self.assertRaises(ValueError):context(self.p,r,reply)
    def test_stale_request(self):
        r=request(self.p,'z+',[[25,38]],1);write(self.p/'availability.json',dict(options=['range:z+'],semantic_note='changed'))
        with self.assertRaises(ValueError):validate_request(self.p,r)
    def test_actionable(self):
        a=actionable(self.b,project(self.truth,'z+'),'z+');self.assertEqual(int(a.sum()),4)
        self.assertEqual(int(actionable(self.b,project(self.truth,'z-'),'z-').sum()),0)
    def test_priority_quota(self):
        s=np.zeros((N,N));s[5,5]=100;s[20,20]=80
        xy,q=rank_pixels(s,np.ones_like(s,bool),4);self.assertEqual(xy[0],[5,5]);self.assertEqual(len(set(map(tuple,xy))),4)
    def test_no_source(self):
        write(self.p/'availability.json',dict(options=[],semantic_note=''))
        plans=plan(self.p,{},[self.b]);self.assertTrue(all(r['camera']=='none' and not r['pixels'] for r in plans.values()))

class Calipers(unittest.TestCase):
    def test_dev_profile(self):
        d=development_demo();self.assertLess(d['interpolation_mae'],d['constant_left_mae']);self.assertEqual(d['edits'],0)
        self.assertEqual(d['palm_boundary']['state'],'unresolved')
    def test_different_thickness(self):
        a=np.zeros((20,8,12),bool);a[2:5,:,2:5]=True;a[12:16,:,2:9]=True
        p=profile(a);self.assertEqual(p[0]['widths'],[3,4]);self.assertEqual(p[0]['thicknesses'],[3,7]);self.assertEqual(p[0]['gap'],7)
    def test_contact_is_not_verified_gap(self):
        a=np.zeros((20,8,12),bool);a[2:5,:,2:5]=True;a[12:16,:,2:9]=True;a[4:13,:3,2:5]=True
        p=profile(a);self.assertEqual(p[1]['state'],'unresolved');self.assertEqual(estimate(p,1)['state'],'unresolved')
    def test_interior_fused_not_source_claim(self):
        a=np.zeros((20,8,12),bool);a[2:5,:,2:5]=True;a[12:16,:,2:9]=True;a[4:13,3,2:5]=True
        p=profile(a);e=estimate(p,3);self.assertEqual(e['gap'],7);self.assertEqual(e['state'],'hypothesis_only')
        self.assertEqual(estimate(p,3,max_span=2)['donors'],[2,4])
    def test_long_span(self):
        a=np.zeros((20,20,12),bool);a[2:5,:,2:5]=True;a[12:16,:,2:9]=True;a[4:13,2:17,2:5]=True
        self.assertEqual(estimate(profile(a),8)['state'],'unresolved')

if __name__=='__main__':unittest.main()
