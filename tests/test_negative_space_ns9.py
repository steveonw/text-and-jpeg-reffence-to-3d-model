import sys,unittest,tempfile,json
from pathlib import Path
from copy import deepcopy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
from negative_space_ns8 import propose,digest
from negative_space_ns8_trial import fixture
from negative_space_ns8_operator import choose
from negative_space_ns8_cli import write_packet,write_json
from negative_space_ns9 import *
from negative_space_ns9_trial import acquisition,source_registry
from negative_space_ns9_cli import main

def rehash(z):
    z=dict(z);z.pop("sha256",None);return sealed(z)
class RangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,_,cls.truth,_=fixture("misleading_material",np.random.default_rng(42))
        _,_,cls.j=propose(cls.p,choose(cls.p));cls.q=plan(cls.p,cls.j,96,"occlusion_two")
    def runscenario(self,s,q=None):
        q=self.q if q is None else q;r,t=acquisition(self.p,self.j,q,self.truth,s)
        return review(self.p,self.j,q,r,t)
    def test_axes_and_near(self):
        self.assertEqual(ray((3,4,5),[0,-1,1,2]).tolist(),[7,27,47]);self.assertEqual(ray((3,4,5),[0,1,1,2]).tolist(),[47,27,7])
    def test_malformed_ray(self):
        for r in [[1,0,0,0],[0,1,4,0],[True,1,0,0],[0,1,0],(0,1,0,0)]:
            with self.assertRaises(ValueError):ray((3,4,5),r)
    def anchor(self,delta=0,width=0):
        return [dict(anchor=i,lo=a+delta-width,hi=a+delta+width,available=True) for i,a in enumerate(ANCHORS)]
    def test_calibration_exact_shift(self):
        self.assertEqual(calibration(self.anchor(2)),([2],"exact",3))
    def test_calibration_bounded(self):
        self.assertEqual(calibration(self.anchor(0,1)),([-1,0,1],"bounded",3))
    def test_missing_anchors(self):
        a=self.anchor();a[0].update(available=False,lo=0,hi=0);a[1].update(available=False,lo=0,hi=0)
        self.assertEqual(calibration(a),([],"insufficient",1))
    def test_conflicting_anchors(self):
        a=self.anchor();a[-1]["lo"]+=1;a[-1]["hi"]+=1;self.assertEqual(calibration(a),([],"conflict",3))
    def test_reply_prefix_not_behind(self):
        r=[0,-1,0,0];ids=ray((6,2,2),r)
        e,h,m,ok=decode((6,2,2),r,dict(ray=r,state="hit",lo=3,hi=3),[0],"range")
        self.assertTrue(ok);self.assertEqual(e,set(ids[:3]));self.assertEqual(h,{ids[3]});self.assertFalse(m);self.assertNotIn(ids[4],e|h)
    def test_uncertain_hit_no_positive(self):
        r=[0,-1,0,0];ids=ray((6,2,2),r)
        e,h,m,ok=decode((6,2,2),r,dict(ray=r,state="hit",lo=3,hi=3),[-1,0,1],"range")
        self.assertEqual(e,set(ids[:2]));self.assertFalse(h);self.assertEqual(m,set(ids[2:5]))
    def test_empty_ray(self):
        r=[1,1,0,0];e,h,m,ok=decode((3,4,5),r,dict(ray=r,state="empty",lo=0,hi=0),[1],"range")
        self.assertEqual(e,set(ray((3,4,5),r)));self.assertFalse(h|m)
    def test_missing_no_evidence(self):
        r=[1,1,0,0];self.assertEqual(decode((3,4,5),r,dict(ray=r,state="missing",lo=0,hi=0),[0],"range"),(set(),set(),set(),False))
    def test_out_of_range_not_clamped(self):
        r=[1,1,0,0];self.assertEqual(decode((3,4,5),r,dict(ray=r,state="hit",lo=0,hi=0),[0,1],"range"),(set(),set(),set(),False))
    def test_mask_never_hit(self):
        r=[1,1,0,0]
        with self.assertRaises(ValueError):decode((3,4,5),r,dict(ray=r,state="hit",lo=1,hi=1),[0],"mask")
    def test_plan_budget_and_repeat(self):
        self.assertEqual(self.q,plan(self.p,self.j,96,"occlusion_two"))
        for b in [48,96]:
            for policy in POLICIES:
                q=plan(self.p,self.j,b,policy);self.assertLessEqual(q["attempts"],b);self.assertFalse(q["authorized"])
                self.assertEqual(q["attempts"],sum(len(z["anchors"])+len(z["rays"]) for z in q["blocks"]))
                for z in q["blocks"]:self.assertEqual(len(z["rays"]),len(set(map(tuple,z["rays"]))))
    def test_no_add_no_attempt(self):
        p,_,_,_=fixture("hidden",np.random.default_rng(1));_,_,j=propose(p,"reconcile");self.assertEqual(plan(p,j,96,"target_one")["attempts"],0)
    def test_review_partition(self):
        r=self.runscenario("honest");allids=[i for k in ("supported","veto","conflict","unresolved") for i in r[k]]
        self.assertEqual(sorted(allids),self.j["add"]);self.assertFalse(r["authorized"])
        t=self.truth.ravel();self.assertTrue(t[r["supported"]].all());self.assertFalse(t[r["veto"]].any())
    def test_exact_shift_same_partition(self):
        a=self.runscenario("honest");b=self.runscenario("shifted")
        for k in ("supported","veto","conflict","unresolved"):self.assertEqual(a[k],b[k])
    def test_no_authorized_with_wrong_sources(self):
        a=self.runscenario("both_wrong");self.assertFalse(a["authorized"])
    def test_single_bad_two_review_blocks_false_support(self):
        a=self.runscenario("B_wrong");self.assertFalse((~self.truth.ravel()[a["supported"]]).any())
    def test_distinct_external_sources_required(self):
        a=self.runscenario("same_external");self.assertFalse(a["supported"])
    def test_known_source_alias(self):
        a=self.runscenario("same_acquisition");self.assertEqual(a["unresolved"],self.j["add"])
    def test_unverified_provenance(self):
        a=self.runscenario("unverified");self.assertEqual(a["unresolved"],self.j["add"])
    def test_bad_calibration(self):
        a=self.runscenario("inconsistent_anchors");self.assertEqual(a["unresolved"],self.j["add"])
    def test_missing_reply(self):
        a=self.runscenario("unavailable");self.assertEqual(a["unresolved"],self.j["add"])
    def test_mask_only_abstains(self):
        a=self.runscenario("mask_only");self.assertEqual(a["unresolved"],self.j["add"])
    def test_interval_cannot_support_depth(self):
        a=self.runscenario("interval");self.assertFalse(a["supported"])
    def test_tampered_plan(self):
        q=deepcopy(self.q);q["blocks"][0]["rays"].pop();q=rehash(q)
        with self.assertRaises(ValueError):verify_plan(self.p,self.j,q)
    def test_tampered_response(self):
        r,t=acquisition(self.p,self.j,self.q,self.truth,"honest");r["blocks"][0]["geometry"][0]["state"]="missing"
        with self.assertRaises(ValueError):review(self.p,self.j,self.q,r,t)
    def test_rehashed_wrong_ray(self):
        r,t=acquisition(self.p,self.j,self.q,self.truth,"honest");r["blocks"][0]["geometry"][0]["ray"]=[0,1,0,0];r=rehash(r)
        with self.assertRaises(ValueError):review(self.p,self.j,self.q,r,t)
    def test_rehashed_wrong_modality(self):
        r,t=acquisition(self.p,self.j,self.q,self.truth,"honest");t["B"]["modality"]="mask"
        with self.assertRaises(ValueError):review(self.p,self.j,self.q,r,t)
    def test_cli_pinned_registry(self):
        r,t=acquisition(self.p,self.j,self.q,self.truth,"honest")
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);write_packet(d/"p.npz",self.p);write_json(d/"j.json",self.j);write_json(d/"q.json",self.q);write_json(d/"r.json",r);write_json(d/"t.json",t)
            args=["review","--packet",str(d/"p.npz"),"--journal",str(d/"j.json"),"--request",str(d/"q.json"),"--response",str(d/"r.json"),"--registry",str(d/"t.json"),"--out",str(d/"out.json"),"--expected-registry"]
            with self.assertRaises(ValueError):main(args+["bad"])
            main(args+[digest(t)]);self.assertFalse(json.loads((d/"out.json").read_text())["authorized"])
            with self.assertRaises(FileExistsError):main(args+[digest(t)])
if __name__=="__main__":unittest.main()
