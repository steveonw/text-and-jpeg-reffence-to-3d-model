"""NS7 source provenance, calibration, mixed modality and journal controls."""
import sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import negative_space_ns2 as m
import negative_space_ns3 as b
import negative_space_ns5 as a
import negative_space_ns7 as s
import negative_space_ns7_trial as trial

class Base(unittest.TestCase):
    def setUp(self):self.ctx=a.registered();self.ctx.__enter__()
    def tearDown(self):self.ctx.__exit__(None,None,None)
    def channels(self,alias=False,mask=False):
        return {c:dict(lineage="A" if c=="B" and alias else c,modality="mask_rgb" if c=="C" and mask else "range") for c in s.CHANNELS}
    def cfg(self,u=0,d=0,anchor="exact",missing=False):
        return dict(h=("pocket","yp",3.6,6,0.,.85),u=u,d=d,anchor=anchor,range_margin=0,missing=missing)
    def data(self,mode="pocket"):
        shape=(mode,"yp",3.6,6 if mode=="pocket" else 12 if mode=="through" else 0,0.,.85)
        g,inner=a.geometry(12,shape);v=("ns5_initial_a",);f=m.render_geometry(g,inner,"light_a",v)
        o=m.Observation(m.rgb_image(f,[[.68,.51,.38],[.27,.22,.18]],[211,219,222]),f.mask,np.ones_like(f.mask),v,"light_a",False)
        return g,o
    def tx(self,ids):
        base=a.prior(12);after=base.copy();ids=sorted(set(map(int,ids)));after.ravel()[ids]=False
        z=dict(schema="ns5-transaction-v1",prior_size=12,base=b.grid_digest(base),result=b.grid_digest(after),ids=ids,strokes=[dict(ids=ids,before=b.grid_digest(base),after=b.grid_digest(after),reasons=[])])
        z["sha256"]=b.obj_digest(z);return z
    def fixture(self):
        g,o=self.data();tx=self.tx(np.flatnonzero(a.prior(12)&~g)[::3][:64]);return g,o,tx
    def block(self,tx,schedule="BC",channels=None,configs=None,q=24):
        meta=channels or self.channels();cfg=configs or {k:self.cfg() for k in s.CHANNELS}
        p=s.plans(12,tx,q,list(a.REVIEW));c=dict(id="test",size=12,rig="light_a");key=dict(review_sources=cfg);cache={}
        return [dict(channel=ch,view=z["view"],anchors=[trial.anchor(cfg[ch],i) for i in (0,1)],geometry=[trial.geometry_read(c,key,ch,meta[ch]["modality"],z["view"],px,cache) for px in z["pixels"]]) for z,ch in zip(p,s.SCHEDULES[schedule])]
class Calibration(Base):
    def test_exact_shift_bias_solved(self):
        for u,d in s.BOUNDS:
            cfg=self.cfg(u,d);states,status,n=s.calibration([trial.anchor(cfg,i) for i in (0,1)]);self.assertEqual(states,[(u,d)]);self.assertEqual(status,"exact")
    def test_partial_keeps_truth(self):
        cfg=self.cfg(1,0,"partial");states,status,n=s.calibration([trial.anchor(cfg,i) for i in (0,1)]);self.assertIn((1,0),states);self.assertGreater(len(states),1);self.assertEqual(status,"bounded")
    def test_missing_calibration_no_permission(self):
        cfg=self.cfg(missing=True);self.assertEqual(s.calibration([trial.anchor(cfg,i) for i in (0,1)]),([],"missing",0))
    def test_conflicting_anchors_quarantined(self):
        cfg=self.cfg(1,1,"conflict");self.assertEqual(s.calibration([trial.anchor(cfg,i) for i in (0,1)]),([],"conflict",2))
    def test_nominal_control_ignores_anchor(self):
        cfg=self.cfg(1,1);self.assertEqual(s.calibration([trial.anchor(cfg,i) for i in (0,1)],False),([(0,0)],"nominal",2))
    def test_falsified_anchor_is_limit_not_authenticated(self):
        cfg=self.cfg(1,1,"lie");self.assertEqual(s.calibration([trial.anchor(cfg,i) for i in (0,1)])[0],[(0,0)])
    def test_anchor_duplicate_rejected(self):
        cfg=self.cfg();r=trial.anchor(cfg,0)
        with self.assertRaises(ValueError):s.calibration([r,r])
    def test_anchor_noninteger_rejected(self):
        cfg=self.cfg();r=trial.anchor(cfg,0);r["lo"]=True
        with self.assertRaises(ValueError):s.calibration([r,trial.anchor(cfg,1)])
    def test_shifted_range_prefix_truth(self):
        g,_=self.data();cfg=self.cfg(1,1);c=dict(id="test",size=12,rig="light_a");key=dict(review_sources={"B":cfg});cache={}
        v="ns5_review_yp_a"
        for p in a.legal_pixels(12,v)[::5]:
            p=int(p);r=trial.geometry_read(c,key,"B","range",v,p,cache);e,h,fg,ok=s.decode(12,v,r,"range",[(1,1)])
            self.assertFalse(g.ravel()[list(e)].any())
            if ok and r["state"]=="hit":
                actual=s.ray(v,p,1);code=int(a.code_grid(g,v)[p+1]);self.assertIn(int(actual[code]),h)
    def test_possible_calibration_prefix_truth(self):
        g,_=self.data();cfg=self.cfg(1,0,"partial");states=s.calibration([trial.anchor(cfg,i) for i in (0,1)])[0]
        c=dict(id="test",size=12,rig="light_a");key=dict(review_sources={"B":cfg});cache={};v="ns5_review_yp_a"
        for p in a.legal_pixels(12,v)[::5]:
            r=trial.geometry_read(c,key,"B","range",v,int(p),cache);e,h,fg,ok=s.decode(12,v,r,"range",states);self.assertFalse(g.ravel()[list(e)].any())
    def test_mask_foreground_is_not_depth(self):
        v="ns5_review_yp_a";p=int(a.legal_pixels(12,v)[50]);r=dict(pixel=p,available=True,state="foreground",lo=0,hi=0,rgb=[0,0,0])
        empty,hit,fg,ok=s.decode(12,v,r,"mask_rgb",[(0,0)])
        self.assertTrue(ok);self.assertEqual(empty,set());self.assertEqual(hit,set());self.assertTrue(fg)
    def test_mask_background_has_prefix(self):
        v="ns5_review_yp_a";p=int(a.legal_pixels(12,v)[50]);r=dict(pixel=p,available=True,state="empty",lo=0,hi=0,rgb=[211,219,222])
        self.assertEqual(s.decode(12,v,r,"mask_rgb",[(0,0)])[0],set(map(int,s.ray(v,p,0))))
    def test_no_row_wrap(self):
        self.assertIsNone(s.ray("ns5_review_yp_a",m.W-1,1))
    def test_reported_impossible_hit_has_no_authority(self):
        v="ns5_review_yp_a";p=int(a.legal_pixels(12,v)[0]);n=m.camera(v).idx.shape[1];r=dict(pixel=p,available=True,state="hit",lo=n+1,hi=n+1,rgb=None)
        self.assertFalse(s.decode(12,v,r,"range",[(0,0)])[3])
class Provenance(Base):
    def test_matching_review_budget(self):
        g,o,tx=self.fixture()
        for q in a.QUOTAS:
            z=s.plans(12,tx,q,list(a.REVIEW));self.assertEqual(sum(len(x["pixels"])+len(x["anchors"]) for x in z),q)
            self.assertEqual(len({x["view"] for x in z}),2)
    def test_known_alias_does_not_grant_external_authority(self):
        g,o,tx=self.fixture();meta=self.channels(True);bs=self.block(tx,"BB",meta);p,_=s.partition(12,tx,24,bs,meta,"external_range");self.assertEqual(p["confirmed"],[])
    def test_two_external_families_is_strict_subset(self):
        g,o,tx=self.fixture();meta=self.channels();bs=self.block(tx,"BC",meta);x,_=s.partition(12,tx,24,bs,meta,"diverse_external");y,_=s.partition(12,tx,24,bs,meta,"diverse_two");self.assertTrue(set(y["confirmed"])<=set(x["confirmed"]));self.assertTrue(x["confirmed"])
    def test_same_lineage_cannot_count_twice(self):
        g,o,tx=self.fixture();meta=self.channels();meta["C"]["lineage"]="B";bs=self.block(tx,"BC",meta);x,_=s.partition(12,tx,24,bs,meta,"diverse_two");self.assertFalse(x["confirmed"])
    def test_split_external_excludes_A(self):
        g,o,tx=self.fixture();meta=self.channels();cfg={c:self.cfg() for c in s.CHANNELS};cfg["B"]["missing"]=True;bs=self.block(tx,"AB",meta,cfg)
        p,_=s.partition(12,tx,24,bs,meta,"split_external");self.assertFalse(p["confirmed"])
    def test_independent_bad_calibration_blocks(self):
        g,o,tx=self.fixture();meta=self.channels();cfg={c:self.cfg() for c in s.CHANNELS};cfg["B"]["anchor"]="conflict";bs=self.block(tx,"BB",meta,cfg)
        p,_=s.partition(12,tx,24,bs,meta,"external_range");self.assertFalse(p["confirmed"]);self.assertTrue(all(x["status"]=="conflict" for x in p["calibration"]))
    def test_partition_is_disjoint_complete(self):
        g,o,tx=self.fixture();meta=self.channels();bs=self.block(tx,"BC",meta);p,_=s.partition(12,tx,24,bs,meta,"diverse_external");items=[set(p[k]) for k in ("confirmed","protected","unknown")];self.assertEqual(set.union(*items),set(tx["ids"]));self.assertEqual(sum(map(len,items)),len(tx["ids"]))
    def test_review_rollback_and_subset(self):
        g,o,tx=self.fixture();meta=self.channels()
        for policy,(sched,_,_) in s.POLICIES.items():
            bs=self.block(tx,sched,meta);after,j=s.apply(12,o,[],tx,24,bs,meta,policy);self.assertTrue(set(j["ids"])<=set(tx["ids"]));self.assertTrue(np.array_equal(s.rollback(after,j),a.prior(12)))
    def test_changed_journal_rejected(self):
        g,o,tx=self.fixture();meta=self.channels();out,j=s.apply(12,o,[],tx,24,self.block(tx,"BC",meta),meta,"diverse_external");j["policy"]="same_nominal"
        with self.assertRaises(ValueError):s.rollback(out,j)
    def test_wrong_schedule_rejected(self):
        g,o,tx=self.fixture();meta=self.channels()
        with self.assertRaises(ValueError):s.partition(12,tx,24,self.block(tx,"AA",meta),meta,"diverse_external")
    def test_duplicate_pixel_rejected(self):
        g,o,tx=self.fixture();meta=self.channels();bs=self.block(tx,"BC",meta);bs[0]["geometry"][1]=bs[0]["geometry"][0]
        with self.assertRaises(ValueError):s.partition(12,tx,24,bs,meta,"diverse_external")
    def test_mask_rgb_not_sufficient_for_blind_floor(self):
        g,o,tx=self.fixture();meta=self.channels(mask=True);bs=self.block(tx,"BC",meta);p,_=s.partition(12,tx,24,bs,meta,"diverse_two")
        self.assertEqual(p["confirmed"],[])
    def test_lineage_packet_contains_no_hidden_error_mode(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"b";trial.generate(p,123,3);pub,_=trial.old.load_public(p/"public");src=trial.sources(p/"public",pub)
            self.assertEqual(set(src),{c["id"] for c in pub["cases"]})
            for x in src.values():
                for z in x.values():self.assertEqual(set(z),{"lineage","modality"})
    def test_invalid_lineage_metadata_rejected(self):
        meta=self.channels();meta["B"]["lineage"]=""
        with self.assertRaises(ValueError):s.channel_map(meta)
if __name__=="__main__":unittest.main()
