"""NS.2 synthetic math, abstention and freeze contracts (no answer-key files)."""
from pathlib import Path
import json,sys,tempfile,unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import negative_space_ns2 as m
import negative_space_ns2_trial as trial


def obs(h,views,rig="light_a",handle=False,available=True):
    f=m.render_features(h,handle,rig,views)
    a=np.array([[.7,.51,.43],[.23,.16,.2]])
    return m.Observation(m.rgb_image(f,a,[217,210,201]),f.mask,np.full_like(f.mask,available),views,rig,handle)


class Geometry(unittest.TestCase):
    def test_bank_fine_radii_and_depths_matched(self):
        hs=list(m.bank())
        self.assertEqual(len(hs),694)
        self.assertEqual(len(set(hs)),len(hs))
        circle={(h.kind,h.radius,h.depth) for h in hs if not h.stretch and h.kind!="flat"}
        complex_={(h.kind,h.radius,h.depth) for h in hs if h.stretch}
        self.assertEqual(circle,complex_)

    def test_invalid_hypothesis(self):
        for args in [("through",6.,0.,0,9),("pocket",6.,0.,0,10),("paint",6.,0.,0,1),
                     ("groove",6.,0.,0,3),("paint",1.,1.5,0,0),("flat",5.,0.,0,0)]:
            with self.assertRaises(ValueError):m.Hypothesis(*args)

    def test_axis_ray_visits_full_column(self):
        idx,face=m.trace([[12.5,30,14.5]],[0,-1,0])
        q=idx[0][idx[0]!=m.N]
        points=np.stack(np.unravel_index(q,m.GRID),axis=1)
        np.testing.assert_array_equal(points[:,0],np.full(16,12))
        np.testing.assert_array_equal(points[:,1],np.arange(15,-1,-1))
        np.testing.assert_array_equal(points[:,2],np.full(16,14))
        np.testing.assert_array_equal(face[0][:len(q)],np.full(16,3))

    def test_exact_diagonal_no_zero_length_touches(self):
        idx,_=m.trace([[-1,-1,-1]],[1,1,1])
        q=idx[0][idx[0]!=m.N];points=np.array(np.unravel_index(q,m.GRID)).T
        np.testing.assert_array_equal(points,np.repeat(np.arange(16)[:,None],3,axis=1))

    def test_ray_outside_parallel_bounds(self):
        idx,_=m.trace([[-1,30,14]],[0,-1,0])
        self.assertTrue((idx==m.N).all())

    def test_closed_pocket_and_handle_no_local_path(self):
        h=m.Hypothesis("pocket",6.,0.,0,9)
        grid,_=m.geometry(h,True)
        self.assertFalse(m.connected_path(~grid))
        o=obs(h,("side_z","top"),handle=True)
        self.assertFalse(m.connected_path(m.observed_empty(o)))

    def test_through_has_actual_and_observed_path(self):
        h=m.Hypothesis("through",6.,1.5,45,10)
        grid,_=m.geometry(h,False)
        self.assertTrue(m.connected_path(~grid))
        o=obs(h,("top",))
        self.assertTrue(m.connected_path(m.observed_empty(o)))

    def test_single_empty_slice_not_through(self):
        empty=np.zeros(m.GRID,bool);empty[:,:,18]=True;empty[:,m.BOTTOM,:]=False
        self.assertFalse(m.connected_path(empty))

    def test_handle_outside_body_does_not_count(self):
        from scipy import ndimage
        a=obs(m.Hypothesis("flat"),("side_z",),handle=True)
        enclosed=ndimage.binary_fill_holes(a.mask[0]) & ~a.mask[0]
        self.assertGreater(int(enclosed.sum()),0)
        self.assertFalse(m.connected_path(m.observed_empty(a)))

    def test_unavailable_background_not_evidence(self):
        h=m.Hypothesis("through",6.,0.,0,10)
        o=obs(h,("top",),available=False)
        self.assertFalse(m.observed_empty(o).any())

    def test_shadow_ablates_darkening_not_geometry(self):
        h=m.Hypothesis("pocket",6.,0.,0,7)
        a=m.render_features(h,False,"light_a",("top","east"))
        b=m.render_features(h,False,"light_a",("top","east"),cast_shadows=False)
        np.testing.assert_array_equal(a.mask,b.mask)
        np.testing.assert_array_equal(a.inner,b.inner)
        self.assertTrue((b.shade>=a.shade).all())
        self.assertTrue((b.shade>a.shade).any())


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.views=trial.TRAIN
        cls.h=[m.Hypothesis("paint",6.,0.,0,0),m.Hypothesis("through",6.,1.,45,10),m.Hypothesis("pocket",6.,0.,0,6)]
        cls.obs=[obs(h,cls.views) for h in cls.h]
        cls.full=m.fit_group(cls.obs)
        cls.mask=m.fit_group(cls.obs,arm="mask-only")

    def test_full_paint_pocket_through(self):
        self.assertEqual([p["decision"] for p in self.full],["paint","through","pocket"])
        self.assertTrue(self.full[1]["path"])
        self.assertFalse(self.full[2]["path"])

    def test_masks_only_cannot_decide_paint_or_cavity(self):
        self.assertEqual(self.mask[0]["decision"],"unknown")
        self.assertEqual(self.mask[2]["decision"],"unknown")
        self.assertEqual(self.mask[1]["decision"],"through")
        self.assertEqual([p["tested"] for p in self.full],[p["tested"] for p in self.mask])

    def test_top_ambient_exact_ambiguity_same_predictions(self):
        a=obs(m.Hypothesis("paint",6.,1.5,45,0),("top",),"ambient")
        b=obs(m.Hypothesis("pocket",6.,1.5,45,7),("top",),"ambient")
        self.assertEqual(m.signature(a),m.signature(b))
        p,q=m.fit_group([a,b])
        self.assertEqual(p,q);self.assertEqual(p["decision"],"unknown")

    def test_holdout_veto_not_reselection(self):
        te=obs(self.h[1],trial.TEST)
        a=m.holdout_veto(self.full[0],te)
        self.assertEqual(a["decision"],"unknown")
        self.assertEqual(a["reason"],"heldout_veto")
        b=m.holdout_veto(self.full[1],te)
        self.assertEqual(b["decision"],"through")

    def test_unknown_not_promoted_by_new_view(self):
        result=m.holdout_veto({"decision":"unknown","reason":"competing_explanations"},obs(self.h[1],trial.TEST))
        self.assertEqual(result["decision"],"unknown")

    def test_frozen_through_requires_path(self):
        p=dict(self.full[1],path=False)
        with self.assertRaises(ValueError):m.holdout_veto(p,obs(self.h[1],trial.TEST))

    def test_unknown_input_all_unavailable(self):
        a=obs(self.h[0],("top",),available=False)
        p=m.fit_group([a])[0]
        self.assertEqual(p["reason"],"no_available_local_rays")
        self.assertFalse(p["path"])

    def test_unavailable_rgb_does_not_change_signature(self):
        a=obs(self.h[0],("top",),available=False)
        b=m.Observation(255-a.rgb,~a.mask,a.available,a.views,a.rig,a.handle)
        self.assertEqual(m.signature(a),m.signature(b))

    def test_invalid_observation_shape(self):
        a=obs(self.h[0],("top",))
        with self.assertRaises(ValueError):m.Observation(a.rgb,a.mask,a.available.astype(int),a.views,a.rig,a.handle)

    def test_fit_albedo_holdout_not_refitted(self):
        o=self.obs[0];f=m.render_features(self.h[0],False,o.rig,o.views)
        s,a=m.score_features(f,o)
        wrong=np.zeros_like(a);t,frozen=m.score_features(f,o,wrong)
        self.assertGreater(t,s+.1);np.testing.assert_array_equal(frozen,wrong)

    def test_mask_path_not_rgb_color(self):
        a=obs(self.h[0],("top",));a.rgb[:]=0
        self.assertFalse(m.connected_path(m.observed_empty(a)))


class Freeze(unittest.TestCase):
    def test_tampering_rejected_before_private_read(self):
        with tempfile.TemporaryDirectory() as root:
            d=Path(root);pub=d/"pub";pred=d/"pred";pub.mkdir();pred.mkdir()
            (pub/"packet.json").write_text("packet")
            (pub/"observations.npz").write_bytes(b"data")
            trial.write_json(pred/"predictions.json",{"schema":"ns2-frozen-predictions-v1","arm":"full","cases":{}})
            trial.write_json(pred/"freeze.json",dict(schema="ns2-freeze-v1",arm="full",packet_sha256=m.digest(pub/"packet.json"),
                arrays_sha256=m.digest(pub/"observations.npz"),predictions_sha256=m.digest(pred/"predictions.json"),
                protocol_sha256=trial.hashlib_sha(m.canonical(m.PROTOCOL)),inference_sha256=m.digest(Path(m.__file__)),
                trial_sha256=m.digest(Path(trial.__file__))))
            receipt=m.digest(pred/"freeze.json")
            self.assertEqual(trial.validate_freeze(pub,pred,receipt),({},"full"))
            (pred/"predictions.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed"):trial.score(pub,d/"nonexistent-private",pred,d/"score",receipt)
            trial.write_json(pred/"freeze.json",{})
            with self.assertRaisesRegex(ValueError,"receipt changed"):trial.validate_freeze(pub,pred,receipt)


if __name__=="__main__":unittest.main()
