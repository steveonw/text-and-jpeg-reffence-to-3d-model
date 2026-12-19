"""NS6 independent review, bounded calibration and selective journal tests."""
import copy,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import negative_space_ns2 as m
import negative_space_ns3 as b
import negative_space_ns5 as a
import negative_space_ns6 as s
import negative_space_ns6_trial as trial

class Base(unittest.TestCase):
    def setUp(self):self.ctx=a.registered();self.ctx.__enter__()
    def tearDown(self):self.ctx.__exit__(None,None,None)
    def fixture(self,kind="pocket"):
        g,inner=a.geometry(12,(kind,"yp",3.6,6,0.,.8))
        v=("ns5_initial_a",);f=m.render_geometry(g,inner,"light_a",v)
        o=m.Observation(m.rgb_image(f,[[.67,.5,.4],[.25,.2,.15]],[211,215,222]),f.mask,np.ones_like(f.mask),v,"light_a",False)
        return g,o
    def reading(self,g,v,p,offset=0,margin=0,available=True):
        actual=p+1 if offset and p%m.W<m.W-1 else p-1 if offset else p
        code=int(a.code_grid(g,v)[actual]);n=len(s.rays(v,p,0)[0])
        if not available or code>=n:lo=hi=-2;av=False
        elif code<0:lo=hi=-1;av=True
        else:lo=max(0,code-margin);hi=min(n-1,code+margin);av=True
        return dict(view=v,pixel=int(p),lo=lo,hi=hi,available=av,offset=offset)
    def custom_tx(self,ids):
        base=a.prior(12);after=base.copy();ids=sorted(set(map(int,ids)));after.ravel()[ids]=False
        z=dict(schema="ns5-transaction-v1",prior_size=12,base=b.grid_digest(base),result=b.grid_digest(after),ids=ids,strokes=[dict(ids=ids,before=b.grid_digest(base),after=b.grid_digest(after),reasons=[])])
        z["sha256"]=b.obj_digest(z);return z
    def proposal(self):
        g,o=self.fixture();base=a.prior(12);ids=np.flatnonzero(base&~g)[::5][:60];tx=self.custom_tx(ids)
        return g,o,tx
    def review(self,g,tx,plan="legacy",q=24,offset=0,available=True):
        x=a.review_plan(12,tx,q,list(a.REVIEW)) if plan=="legacy" else s.coverage_plan(12,tx,q,list(a.REVIEW),offset)
        return [self.reading(g,z["view"],i,offset,available=available) for z in x for i in z["pixels"]]

class Decode(Base):
    def test_exact_prefix_truth(self):
        g,_=self.fixture()
        for v in list(a.REVIEW)[::3]:
            for p in a.legal_pixels(12,v)[::11]:
                r=self.reading(g,v,int(p));e,h=s.decode(12,r);self.assertFalse(g.ravel()[list(e)].any())
    def test_shift_guaranteed_empty_and_possible_hit(self):
        g,_=self.fixture()
        for v in list(a.REVIEW)[::2]:
            for p in a.legal_pixels(12,v)[::5]:
                r=self.reading(g,v,int(p),1,1);e,h=s.decode(12,r)
                self.assertFalse(g.ravel()[list(e)].any())
                if r["available"] and r["lo"]>=0:
                    target=int(p)+1 if p%m.W<m.W-1 else int(p)-1
                    k=int(a.code_grid(g,v)[target]);ray=s.rays(v,target,0)[0]
                    self.assertIn(int(ray[k]),h)
    def test_robust_subset_nominal(self):
        g,_=self.fixture();v="ns5_review_yp_a"
        for p in a.legal_pixels(12,v)[::6]:
            r=self.reading(g,v,int(p),1);e,h=s.decode(12,r);x,y=s.decode(12,r,False)
            self.assertTrue(e<=x);self.assertTrue(y<=h)
    def test_missing_is_unknown(self):
        g,_=self.fixture();v="ns5_review_yp_a";p=int(a.legal_pixels(12,v)[0]);self.assertEqual(s.decode(12,self.reading(g,v,p,available=False)),(set(),set()))
    def test_offset_type_rejected(self):
        g,_=self.fixture();v="ns5_review_yp_a";p=int(a.legal_pixels(12,v)[0]);r=self.reading(g,v,p);r["offset"]=True
        with self.assertRaises(ValueError):s.decode(12,r)
    def test_offset_out_of_bound_rejected(self):
        g,_=self.fixture();v="ns5_review_yp_a";p=int(a.legal_pixels(12,v)[0]);r=self.reading(g,v,p);r["offset"]=2
        with self.assertRaises(ValueError):s.decode(12,r)
    def test_acquisition_rejected_as_review(self):
        g,_=self.fixture();v="ns5_yp_a";p=int(a.legal_pixels(12,v)[0])
        with self.assertRaises(ValueError):s.decode(12,self.reading(g,v,p))
    def test_missing_range_invalid(self):
        g,_=self.fixture();v="ns5_review_yp_a";r=self.reading(g,v,int(a.legal_pixels(12,v)[0]),available=False);r["lo"]=0
        with self.assertRaises(ValueError):s.decode(12,r)
    def test_raster_bound_does_not_wrap_rows(self):
        v="ns5_review_yp_a";p=m.W-1;self.assertEqual(len(s.rays(v,p,1)),2)

class Review(Base):
    def test_partition_complete_disjoint(self):
        g,o,tx=self.proposal();r=self.review(g,tx)
        p=s.partition(12,tx,r,24);sets=[set(p[k]) for k in ("confirmed","protected","unknown")]
        self.assertEqual(set.union(*sets),set(tx["ids"]));self.assertEqual(sum(map(len,sets)),len(tx["ids"]))
    def test_missing_whole_and_selective(self):
        g,o,tx=self.proposal();r=self.review(g,tx,available=False)
        for pol in s.POLICIES:
            current,j=s.apply(12,o,[],tx,r,24,pol)
            self.assertEqual(j["ids"],[]);self.assertEqual(j["partition"]["unknown"],tx["ids"])
    def test_selective_never_extends_proposal(self):
        g,o,tx=self.proposal();r=self.review(g,tx)
        for pol in s.POLICIES[1:]:
            current,j=s.apply(12,o,[],tx,r,24,pol);self.assertTrue(set(j["ids"])<=set(tx["ids"]));self.assertTrue(set(j["ids"])<=set(j["partition"]["confirmed"]));self.assertTrue(np.array_equal(s.rollback(current,j),a.prior(12)))
    def test_review_protects_possible_surface(self):
        base=a.prior(12);v="ns5_review_yp_a";p=int(a.legal_pixels(12,v)[50]);r=self.reading(base,v,p);_,h=s.decode(12,r)
        ids=list(h);self.assertTrue(ids);tx=self.custom_tx(ids);g,o=self.fixture()
        reads=self.review(base,tx);first=reads[0]["view"];pp=next((p for p in a.legal_pixels(12,first) if set(s.decode(12,self.reading(base,first,int(p)))[1])&set(ids)),None)
        if pp is not None and int(pp) not in [x["pixel"] for x in reads if x["view"]==first]:reads[0]=self.reading(base,first,int(pp))
        part=s.partition(12,tx,reads,24)
        self.assertFalse(part["confirmed"])
    def test_duplicate_reviews_stop(self):
        g,o,tx=self.proposal();r=self.review(g,tx);r[1]=r[0]
        with self.assertRaises(ValueError):s.partition(12,tx,r,24)
    def test_bad_budget(self):
        g,o,tx=self.proposal();r=self.review(g,tx)
        with self.assertRaises(ValueError):s.partition(12,tx,r[:-1],24)
    def test_modified_prior_tx_stop(self):
        g,o,tx=self.proposal();tx["ids"]=tx["ids"][1:]
        with self.assertRaises(ValueError):s.check_tx(12,tx)
    def test_modified_final_journal_stop(self):
        g,o,tx=self.proposal();r=self.review(g,tx);out,j=s.apply(12,o,[],tx,r,24,"select_robust");j["verdict"]="forged"
        with self.assertRaises(ValueError):s.rollback(out,j)
    def test_fresh_coverage_budget_and_determinism(self):
        g,o,tx=self.proposal();p=s.coverage_plan(12,tx,24,list(a.REVIEW),0);self.assertEqual(p,s.coverage_plan(12,tx,24,list(a.REVIEW),0))
        self.assertEqual(len(p),2);self.assertNotEqual(p[0]["view"],p[1]["view"])
        for z in p:self.assertEqual(len(set(z["pixels"])),12)
    def test_coverage_respects_blocked_views(self):
        g,o,tx=self.proposal();allowed=list(a.REVIEW)[2:];p=s.coverage_plan(12,tx,24,allowed,1);self.assertTrue(all(x["view"] in allowed for x in p))
    def test_no_edit_coverage_still_costs(self):
        p=s.coverage_plan(12,self.custom_tx([]),48,list(a.REVIEW),0);self.assertEqual(sum(len(z["pixels"]) for z in p),48)
    def test_coverage_robust_never_false_with_accurate_review(self):
        g,o,tx=self.proposal();base=a.prior(12);tx=self.custom_tx(tx["ids"]+np.flatnonzero(base&g)[::70][:12].tolist())
        r=self.review(g,tx,"coverage",offset=1);after,j=s.apply(12,o,[],tx,r,24,"cover_robust");self.assertFalse(g.ravel()[j["ids"]].any())
    def test_unchanged_stale_grid_rejected(self):
        g,o,tx=self.proposal();r=self.review(g,tx);out,j=s.apply(12,o,[],tx,r,24,"select_robust");out=out.copy();out.ravel()[0]=True
        with self.assertRaises(ValueError):s.rollback(out,j)

class Protocol(Base):
    def test_anonymous_packet_calibration_only(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"b";trial.generate(p,56,3);pub,arr=trial.old.load_public(p/"public");cal=trial.calibration(p/"public",pub)
            self.assertEqual(set(cal),{c["id"] for c in pub["cases"]})
            self.assertTrue(all(set(c)=={"id","size","views","rig","legal","review_legal"} for c in pub["cases"]))
    def test_review_bound_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"b";trial.generate(p,56,3);pub,arr=trial.old.load_public(p/"public");z=trial.t.read_json(p/"public/review-calibration.json");z["offsets"][next(iter(z["offsets"]))]=2;trial.t.write_json(p/"public/review-calibration.json",z)
            with self.assertRaises(ValueError):trial.calibration(p/"public",pub)
if __name__=="__main__":unittest.main()
