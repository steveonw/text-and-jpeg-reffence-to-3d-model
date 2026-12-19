"""NS.3 brush contracts: no inferred geometry authority, rollback and adversarial masks."""
from pathlib import Path
import copy,sys,tempfile,unittest
from unittest import mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns3_trial as trial

def obs(kind="through",views=("top","bottom","east","side_z"),handle=False,available=True,variant="straight"):
    h=m.Hypothesis(kind) if kind=="flat" else m.Hypothesis(kind,6.,0.,0,{"paint":0,"groove":2,"pocket":6,"through":10}[kind])
    occ,inner=b.variant_geometry(h,handle,variant)
    f=m.render_geometry(occ,inner,"light_a",views)
    return m.Observation(m.rgb_image(f,[[.67,.52,.45],[.3,.25,.2]],[190,200,210]),f.mask,np.full_like(f.mask,available),views,"light_a",handle)

def shape(kind="through",variant="straight"):
    return dict(hypothesis=dict(kind=kind,radius=6.,stretch=0.,angle=0,depth={"through":10,"pocket":6,"groove":2,"paint":0}[kind]),variant=variant)

def signed(tx):
    q=copy.deepcopy(tx);q.pop("sha256");q["sha256"]=b.obj_digest(q);return q

class Rays(unittest.TestCase):
    def test_background_union_matches_ns2(self):
        o=obs();np.testing.assert_array_equal(b.support_counts(o)>0,m.observed_empty(o))
    def test_unavailable_is_not_empty(self):
        o=obs(available=False);self.assertFalse(b.support_counts(o).any())
    def test_near_background_color_not_empty(self):
        o=obs("paint");o.rgb[:]=[200,200,200]
        self.assertFalse((m.BODY&(b.support_counts(o)>0)).any())
    def test_independent_two_is_subset(self):
        o=obs();c=b.support_counts(o);self.assertTrue((c>=2).any())
        self.assertFalse(((c>=2)&~m.observed_empty(o)).any())
    def test_opposite_views_count_once(self):
        # Use the exact same ray index table with reversed declared direction.
        camera=m.camera("top")
        o=obs("through",("top",))
        views=dict(m.VIEWS);views["opposite"]=(0.,-1.,0.)
        with mock.patch.object(m,"VIEWS",views),mock.patch.object(m,"camera",return_value=camera):
            duplicate=m.Observation(np.repeat(o.rgb,2,0),np.repeat(o.mask,2,0),np.repeat(o.available,2,0),("top","opposite"),o.rig,False)
            self.assertEqual(int(b.support_counts(duplicate).max()),1)
    def test_handle_not_top_path(self):
        o=obs("pocket",("side_z","east"),True)
        self.assertFalse(m.connected_path(b.support_counts(o)>0))

class Brush(unittest.TestCase):
    def test_no_edit_control(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"no-edit",shape())
        np.testing.assert_array_equal(a,base);self.assertEqual(tx["ids"],[])
    def test_one_view_remove_only_observed(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"direct-one")
        self.assertGreater(len(tx["ids"]),0);self.assertFalse(((base&~a)&~m.observed_empty(o)).any())
        self.assertEqual(b.new_loss(base,a,o),0)
    def test_two_view_remove_only_corroborated(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"direct-two")
        self.assertGreater(len(tx["ids"]),0);self.assertFalse(((base&~a)&(b.support_counts(o)<2)).any())
    def test_unknown_class_direct_still_works(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"direct-one",None)
        self.assertTrue(tx["ids"])
    def test_unsupported_pocket_is_preview_only(self):
        o=obs("pocket");base=b.base_grid();a,tx=b.propose(base,o,"guided-one",shape("pocket"))
        self.assertFalse(tx["ids"]);self.assertGreater(len(tx["hypothesis_only_preview"]),0)
    def test_hypothesis_arm_can_be_inferred(self):
        o=obs("pocket");base=b.base_grid();a,tx=b.propose(base,o,"hypothesis",shape("pocket"))
        self.assertGreater(len(tx["ids"]),0)
        self.assertTrue(((base&~a)&~m.observed_empty(o)).any())
    def test_scope_and_stroke_budget(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"hypothesis",shape())
        self.assertLessEqual(len(tx["ids"]),b.EDIT_LIMIT)
        self.assertLessEqual(len(tx["strokes"]),b.ATTEMPT_LIMIT)
        self.assertTrue(all(len(s["ids"])<=b.STROKE_LIMIT for s in tx["strokes"]))
        self.assertTrue(all(m.LOCAL.ravel()[tx["ids"]]))
        self.assertEqual(sorted(s["scale"] for s in tx["strokes"]),[s["scale"] for s in tx["strokes"]])
    def test_input_unchanged_and_exact_rollback(self):
        o=obs();base=b.base_grid();old=base.tobytes();a,tx=b.propose(base,o,"direct-one")
        self.assertEqual(old,base.tobytes());self.assertEqual(b.rollback(a,tx).tobytes(),old)
        self.assertEqual(b.replay(base,o,tx).tobytes(),a.tobytes())
    def test_flip_transaction_rejected(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"direct-one")
        bad=copy.deepcopy(tx);bad["ids"].pop()
        with self.assertRaisesRegex(ValueError,"changed"):b.replay(base,o,bad)
        with self.assertRaises(ValueError):b.replay(base,o,signed(bad))
    def test_stale_result_rejected(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"direct-one");a[0,0,0]=True
        with self.assertRaisesRegex(ValueError,"stale"):b.rollback(a,tx)
    def test_staleEvidence_rejected(self):
        o=obs();base=b.base_grid();a,tx=b.propose(base,o,"direct-one");o.available[0,0,0]=False
        with self.assertRaisesRegex(ValueError,"stale"):b.replay(base,o,tx)
    def test_disconnect_and_scope_gates(self):
        o=obs();base=b.base_grid();a=base.copy();a[:,7,:]=False
        reasons=b.gate(base,a,o,m.observed_empty(o))
        self.assertIn("new_solid_disconnection",reasons);self.assertIn("out_of_scope",reasons)
    def test_unsupported_through_path_veto(self):
        o=obs("paint",("side_z",));base=b.base_grid();a,_=m.geometry(m.Hypothesis("through",6.,0.,0,10))
        self.assertIn("unsupported_through_path",b.gate(base,a,o,m.observed_empty(o)))
    def test_conflicting_foreground_new_loss(self):
        o=obs("paint",("top","bottom"))
        # Top mask lies, bottom still has real foreground. Full cut loses it.
        fake=obs("through",("top",));o.mask[0]=fake.mask[0];o.rgb[0]=fake.rgb[0]
        base=b.base_grid();after,_=b.propose(base,o,"direct-one")
        self.assertEqual(b.new_loss(base,after,o),0)
        robust,_=b.propose(base,o,"direct-two")
        self.assertFalse(m.connected_path(~robust));self.assertEqual(b.metrics(base,robust,base,o)["false"],0)
        # Single-view corruption can still create a path invisible from the other ray direction.
        self.assertGreater(b.metrics(base,after,base,o)["false"],0)
    def test_holdout_can_veto_but_not_promote(self):
        o=obs("through",("top",));base=b.base_grid();after,tx=b.propose(base,o,"direct-one")
        self.assertEqual(b.holdout_gate(base,after,obs("paint",("bottom",))),"holdout_foreground_loss")
        self.assertEqual(b.holdout_gate(base,base,obs("through",("bottom",))),"no_edit")
        self.assertEqual(b.rollback(after,tx).tobytes(),base.tobytes())
    def test_unavailable_holdout_veto(self):
        o=obs("through",("top",));base=b.base_grid();a,tx=b.propose(base,o,"direct-one")
        self.assertEqual(b.holdout_gate(base,a,obs("through",("bottom",),available=False)),"holdout_unavailable")
    def test_coherent_wrong_masks_not_safe(self):
        o=obs("through");base=b.base_grid();a,tx=b.propose(base,o,"direct-two")
        true=b.base_grid()
        self.assertGreater(b.metrics(base,a,true,o)["false"],0)
        # An occluded side image may preserve the same silhouettes.
        self.assertEqual(b.holdout_gate(base,a,obs("flat",("side_x",))),"accepted")

class Variants(unittest.TestCase):
    def test_shape_not_promoted_from_unknown(self):
        self.assertIsNone(b.choose_shape({"decision":"unknown"},obs()))
    def test_taper_removes_less_than_straight(self):
        h=m.Hypothesis("through",6.,0.,0,10)
        a,_=b.variant_geometry(h,False,"straight");d,_=b.variant_geometry(h,False,"taper")
        self.assertGreater(int(d.sum()),int(a.sum()));self.assertTrue(m.connected_path(~d))
    def test_asym_not_identical_to_straight(self):
        h=m.Hypothesis("pocket",6.,0.,0,6)
        a,_=b.variant_geometry(h,False,"straight");d,_=b.variant_geometry(h,False,"asymmetric")
        self.assertFalse(np.array_equal(a,d))
    def test_refined_variant_selected_when_evidence(self):
        h=m.Hypothesis("pocket",6.,0.,0,6);o=obs("pocket",variant="taper")
        p={"decision":"pocket","winner":{"hypothesis":b.asdict(h)}}
        self.assertEqual(b.choose_shape(p,o)["variant"],"taper")
    def test_freeze_hash_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pub=p/"public";pred=p/"pred";pub.mkdir();pred.mkdir()
            for f in (pub/"packet.json",pub/"observations.npz",pred/"predictions.json"):f.write_bytes(b"test")
            freeze=dict(schema="ns3-receipt-v1",packet=m.digest(pub/"packet.json"),arrays=m.digest(pub/"observations.npz"),predictions=m.digest(pred/"predictions.json"),code=trial.code_hashes(),protocol=b.obj_digest(trial.freeze_protocol()))
            t.write_json(pred/"freeze.json",freeze);receipt=m.digest(pred/"freeze.json")
            (pred/"predictions.json").write_text("altered")
            with self.assertRaisesRegex(ValueError,"changed"):trial.validate(pub,pred,receipt)

if __name__=="__main__":unittest.main()
