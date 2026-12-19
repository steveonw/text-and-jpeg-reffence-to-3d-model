"""NS.4 observation priority and transaction evidence contracts."""
import copy,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns4 as a
import negative_space_ns4_trial as trial

def truth(kind="pocket"):
    return m.geometry(m.Hypothesis("flat") if kind=="flat" else m.Hypothesis(kind,6.,0.,0,{"paint":0,"pocket":7,"through":10,"groove":2}[kind]))[0]

def observation(kind="pocket",views=("top","side_z"),available=True):
    h=m.Hypothesis("flat") if kind=="flat" else m.Hypothesis(kind,6.,0.,0,{"paint":0,"pocket":7,"through":10,"groove":2}[kind])
    f=m.render_features(h,False,"light_a",views)
    return m.Observation(m.rgb_image(f,[[.7,.5,.4],[.3,.2,.15]],[200,210,215]),f.mask,np.full_like(f.mask,available),views,"light_a",False)

class Base(unittest.TestCase):
    def setUp(self):
        self.ctx=a.registered_views();self.ctx.__enter__()
    def tearDown(self):self.ctx.__exit__(None,None,None)

class Evidence(Base):
    def test_registered_views_dont_change_old_protocol(self):
        self.assertFalse(set(a.ACQUIRE)&set(a.HOLDOUT))
        self.assertFalse(set(a.ACQUIRE)&set(m.PROTOCOL["views"]))
    def test_exact_depth_only_prefix(self):
        g=truth();r=a.predicted_reading(g,"ns4_top_a","range")
        e,p=a.cell_evidence(r)
        self.assertFalse((e&g).any());self.assertFalse((p&~g).any())
        self.assertGreater(int((e&m.BODY).sum()),0)
        self.assertGreater(int((g&m.BODY&~p).sum()),0)
    def test_mask_not_depth_for_blind_cavity(self):
        g=truth();r=a.predicted_reading(g,"ns4_top_a","mask")
        e,p=a.cell_evidence(r);self.assertFalse((e&m.BODY).any());self.assertFalse(p.any())
    def test_interval_more_conservative(self):
        g=truth();x=a.predicted_reading(g,"ns4_top_a","range");y=a.predicted_reading(g,"ns4_top_a","range",uncertainty=1)
        ex,px=a.cell_evidence(x);ey,py=a.cell_evidence(y)
        self.assertFalse((ey&~ex).any());self.assertFalse((px&~py).any());self.assertGreater(int(py.sum()),int(px.sum()))
    def test_unavailable_ray_never_support(self):
        r=a.predicted_reading(truth(),"ns4_top_a","range",available=np.zeros((m.H,m.W),bool))
        e,p=a.cell_evidence(r);self.assertFalse(e.any());self.assertFalse(p.any())
    def test_missing_range_does_not_clear_foreground(self):
        r=a.predicted_reading(truth(),"ns4_top_a","range");lo=np.full_like(r.lo,a.UNKNOWN);hi=lo.copy()
        x=a.Reading(r.view,r.modality,r.mask,r.available,lo,hi)
        e,p=a.cell_evidence(x);self.assertFalse((e&m.BODY).any());self.assertFalse(p.any())
    def test_range_mask_conflict_refused(self):
        r=a.predicted_reading(truth(),"ns4_top_a","range");lo=r.lo.copy();hi=r.hi.copy();i=np.argwhere(r.mask)[0];lo[tuple(i)]=hi[tuple(i)]=-1
        with self.assertRaises(ValueError):a.Reading(r.view,r.modality,r.mask,r.available,lo,hi)
    def test_range_index_outside_ray_refused(self):
        r=a.predicted_reading(truth(),"ns4_top_a","range");lo=r.lo.copy();hi=r.hi.copy();i=np.argwhere(r.mask)[0];lo[tuple(i)]=hi[tuple(i)]=300
        with self.assertRaises(ValueError):a.Reading(r.view,r.modality,r.mask,r.available,lo,hi)
    def test_range_not_permitted_in_mask_only(self):
        r=a.predicted_reading(truth(),"ns4_top_a","range")
        with self.assertRaises(ValueError):a.Reading(r.view,"mask",r.mask,r.available,r.lo,r.hi)
    def test_duplicate_view_refused(self):
        r=a.predicted_reading(truth(),"ns4_top_a","range")
        with self.assertRaises(ValueError):a.evidence([r],[r])
    def test_direction_sign_dedup(self):
        self.assertEqual(a.direction("top"),(0.,1.,0.))
        self.assertNotEqual(a.direction("ns4_top_a"),a.direction("ns4_bottom_a"))
    def test_protected_surface_blocks_coherent_false_empty(self):
        solid=truth("flat");hole=truth("through")
        r=a.predicted_reading(hole,"ns4_top_a","range")
        s=a.predicted_reading(solid,"ns4_top_b","range")
        counts,_,pro=a.evidence([r],[s]);self.assertTrue((m.BODY&(counts>0)&pro).any())

class Plan(Base):
    def test_fixed_budget(self):
        o=observation();v,_=a.choose(o,[],"fixed-range");self.assertEqual(v,"ns4_top_a")
        r=a.predicted_reading(truth(),v,"range");v2,_=a.choose(o,[r],"fixed-range");self.assertEqual(v2,"ns4_top_b")
    def test_adaptive_reproducible(self):
        o=observation();self.assertEqual(a.choose(o,[],"adaptive-range"),a.choose(o,[],"adaptive-range"))
    def test_second_view_not_repeat(self):
        o=observation();v,_=a.choose(o,[],"adaptive-mask")
        r=a.predicted_reading(truth(),v,"mask");v2,_=a.choose(o,[r],"adaptive-mask");self.assertNotEqual(v,v2)
    def test_no_third_request(self):
        o=observation();rr=[a.predicted_reading(truth(),v,"range") for v in a.FIXED["fixed-range"]]
        with self.assertRaises(ValueError):a.choose(o,rr,"adaptive-range")
    def test_wrong_modality_refused(self):
        o=observation();r=a.predicted_reading(truth(),"ns4_top_a","mask")
        with self.assertRaises(ValueError):a.choose(o,[r],"adaptive-range")
    def test_no_holdout_choice(self):
        o=observation();v,rank=a.choose(o,[],"adaptive-range")
        self.assertIn(v,a.ACQUIRE);self.assertFalse(set(rank)&set(a.HOLDOUT))

class Brush(Base):
    def test_two_top_range_recover_blind_recess(self):
        o=observation();g=truth();rr=[a.predicted_reading(g,v,"range") for v in a.FIXED["fixed-range"]]
        after,tx=a.propose(o,rr,"fixed-range");base=b.base_grid()
        self.assertGreater(int((base&~after).sum()),0);self.assertFalse((base&~after&g).any())
        self.assertEqual(a.rollback(after,tx).tobytes(),base.tobytes())
    def test_two_masks_cannot_clear_blind_recess(self):
        o=observation();rr=[a.predicted_reading(truth(),v,"mask") for v in a.FIXED["fixed-mask"]]
        after,tx=a.propose(o,rr,"fixed-mask");self.assertFalse(tx["ids"])
    def test_fresh_evidence_required(self):
        o=observation("through",("top","bottom"));rr=[a.predicted_reading(truth("through"),v,"mask",available=np.zeros((m.H,m.W),bool)) for v in a.FIXED["fixed-mask"]]
        _,tx=a.propose(o,rr,"fixed-mask");self.assertFalse(tx["ids"])
    def test_only_corroborated_unprotected_cells(self):
        o=observation();rr=[a.predicted_reading(truth(),v,"range") for v in a.FIXED["fixed-range"]]
        after,tx=a.propose(o,rr,"fixed-range");count,fresh,protected=a.evidence(a.from_obs(o),rr);removed=b.base_grid()&~after
        self.assertFalse((removed&((count<2)|~fresh|protected)).any())
    def test_budget_and_scope(self):
        o=observation("through");rr=[a.predicted_reading(truth("through"),v,"range") for v in a.FIXED["fixed-range"]]
        _,tx=a.propose(o,rr,"fixed-range");self.assertLessEqual(len(tx["strokes"]),a.CAP);self.assertLessEqual(len(tx["ids"]),a.LIMIT)
        self.assertTrue(all(len(s["ids"])<=a.STROKE for s in tx["strokes"]));self.assertTrue(m.LOCAL.ravel()[tx["ids"]].all())
    def test_tampered_rollback_rejected(self):
        o=observation();rr=[a.predicted_reading(truth(),v,"range") for v in a.FIXED["fixed-range"]]
        after,tx=a.propose(o,rr,"fixed-range");tx=copy.deepcopy(tx);tx["ids"].pop()
        with self.assertRaisesRegex(ValueError,"altered"):a.rollback(after,tx)
    def test_stale_rollback_rejected(self):
        o=observation();rr=[a.predicted_reading(truth(),v,"range") for v in a.FIXED["fixed-range"]]
        after,tx=a.propose(o,rr,"fixed-range");after[0,0,0]=True
        with self.assertRaisesRegex(ValueError,"stale"):a.rollback(after,tx)
    def test_no_edit_control(self):
        o=observation("through");x,tx=a.propose(o,[],"no-edit");self.assertFalse(tx["ids"])
    def test_holdout_does_not_promote(self):
        base=b.base_grid();hh=[a.predicted_reading(truth(),v,"range") for v in a.HOLDOUT]
        self.assertEqual(a.holdout(base,base,hh,"light_a",False),"no-edit")
    def test_holdout_range_vetoes_shallow_cut_hidden_in_silhouette(self):
        base=b.base_grid();cut=truth("groove");hh=[a.predicted_reading(base,v,"range") for v in a.HOLDOUT]
        self.assertEqual(a.holdout(base,cut,hh,"light_a",False),"holdout_surface_conflict")
    def test_holdout_unavailable_veto(self):
        base=b.base_grid();cut=truth();hh=[a.predicted_reading(cut,v,"range",available=np.zeros((m.H,m.W),bool)) for v in a.HOLDOUT]
        self.assertEqual(a.holdout(base,cut,hh,"light_a",False),"holdout_unavailable")
    def test_receipt_before_private(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);x=p/"req.json";x.write_text("test")
            with self.assertRaisesRegex(ValueError,"receipt"):trial.validate_request(p,x,"bad",{})
class Exchange(Base):
    def test_end_to_end_one_case_frozen_roundtrip(self):
        # Test full protocol cheaply without exposing the final fixture seeds.
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp);pub=d/"public";priv=d/"private";pub.mkdir();priv.mkdir()
            o=observation();meta={"id":"anonymous","views":o.views,"rig":o.rig,"handle":o.handle}
            q=dict(id="anonymous",hypothesis=b.asdict(m.Hypothesis("pocket",6.,0.,0,7)),variant="straight",group="test",hidden=False,
                   initial_corrupt=None,new_corrupt=None,missing=None,range_uncertain=0,initial_unavailable=False,holdout_unavailable=False)
            np.savez_compressed(pub/"observations.npz",anonymous_rgb=o.rgb,anonymous_mask=o.mask,anonymous_available=o.available)
            t.write_json(pub/"packet.json",dict(schema="ns4-public-v1",protocol=b.obj_digest(trial.protocol()),cases=[meta],observations=m.digest(pub/"observations.npz")))
            arrays={}
            for v in a.HOLDOUT:trial.write_read(arrays,"anonymous_"+v,trial.make_read(q,meta,v,"range",held=True))
            np.savez_compressed(priv/"holdout.npz",**arrays)
            t.write_json(priv/"truth.json",dict(schema="ns4-private-v1",seed=0,cases=[q],packet=m.digest(pub/"packet.json"),holdout=m.digest(priv/"holdout.npz")))
            pairs=[];receipts=[]
            for wave in (1,2):
                req=d/f"req{wave}.json";rep=d/f"rep{wave}"
                trial.plan(pub,pairs,receipts,req);h=m.digest(req);trial.reply(pub,priv,req,h,rep);pairs.append((req,rep));receipts.append(h)
                inventory=t.read_json(req)["requests"]
                self.assertEqual(len(inventory),4)
                self.assertFalse(set(x["view"] for x in inventory)&set(a.HOLDOUT))
            trial.freeze(pub,pairs,receipts,d/"pred");hf=m.digest(d/"pred/freeze.json")
            trial.score(pub,priv,pairs,receipts,d/"pred",hf,d/"score")
            rows=t.read_json(d/"score/private-rows.json");self.assertEqual(len(rows),1);self.assertEqual(len(rows[0]["arms"]),6)
            self.assertTrue(all(z["rollback"] for z in rows[0]["arms"].values()))
            self.assertGreater(rows[0]["arms"]["fixed-range"]["final"]["correct"],0)
            # Predictions may not be modified after freeze; score must refuse
            # before trying to read the nonexistent private path.
            (d/"pred/predictions.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed source or results"):
                trial.score(pub,d/"nonexistent-private",pairs,receipts,d/"pred",hf,d/"bad-score")
    def test_changed_request_receipt_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"req.json";p.write_text("{}");h=m.digest(p);p.write_text("altered")
            with self.assertRaisesRegex(ValueError,"receipt"):trial.validate_request(Path(temp),p,h,{})
    def test_overlapping_request_view_cannot_be_reused(self):
        o=observation();g=truth();r=a.predicted_reading(g,"ns4_top_a","range")
        with self.assertRaises(ValueError):a.propose(o,[r,r],"adaptive-range")

if __name__=="__main__":unittest.main()
