import json,tempfile,unittest,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
from negative_space_ns8 import *
from negative_space_ns8_cli import *
from negative_space_ns8_trial import fixture,prepare
from negative_space_ns8_operator import choose,predict
from negative_space_ns8_score import score

class RepairTests(unittest.TestCase):
    def f(self,g):return fixture(g,np.random.default_rng(1344))
    def proposal(self,group,mode=None,margin=0):
        p,e,t,c=self.f(group);m=mode or choose(p);g,r,j=propose(p,m,margin);return p,e,t,c,g,r,j
    def test_solid_restore_exact(self):
        p,e,t,c,g,r,j=self.proposal("solid_restore");np.testing.assert_array_equal(g,t);self.assertFalse(j["authorized"]);self.assertEqual(j["state"],"proposal_only")
    def test_comb_restores_and_carves(self):
        p,e,t,c,g,r,j=self.proposal("comb");np.testing.assert_array_equal(g,t);self.assertGreater(len(j["add"]),0);self.assertGreater(len(j["remove"]),0)
    def test_margin_rejected_visible_excess(self):
        p,e,t,c,g,r,j=self.proposal("comb","reconcile",1);self.assertIn("new_background_excess",j["guards"]);self.assertEqual(j["state"],"rejected");np.testing.assert_array_equal(g,p.grid)
    def test_handle_silhouette_wrong_depth(self):
        p,e,t,c,g,r,j=self.proposal("handle","reconcile");self.assertGreater(count(g&~t),0);self.assertFalse(j["authorized"])
    def test_handle_semantic_exact_in_control(self):
        p,e,t,c,g,r,j=self.proposal("handle");self.assertEqual(j["policy"]["mode"],"semantic_add");np.testing.assert_array_equal(g,t)
    def test_false_semantic_is_not_permission(self):
        p,e,t,c,g,r,j=self.proposal("misleading_material");self.assertGreater(count(g&~t),0);self.assertFalse(j["authorized"]);rev=independent_review(p,j,e);self.assertFalse(rev["authorized"]);self.assertFalse(rev["new_addition_veto"])
    def test_printed_handle_no_relief(self):
        p,e,t,c,g,r,j=self.proposal("painted_arc");self.assertEqual(j["policy"]["mode"],"paint");np.testing.assert_array_equal(g,p.grid);self.assertGreater(len(j["paint"]),0)
    def test_appearance_no_geometry_edit(self):
        p,e,t,c,g,r,j=self.proposal("appearance");np.testing.assert_array_equal(g,p.grid);self.assertGreater(len(j["paint"]),0)
    def test_hidden_cavity_abstains(self):
        p,e,t,c,g,r,j=self.proposal("hidden");self.assertGreater(count(g&~t),0);np.testing.assert_array_equal(g,p.grid);self.assertFalse(j["add"] or j["remove"])
    def test_conflict_opposite_views_quarantined(self):
        p,e,t,c,g,r,j=self.proposal("conflict");self.assertGreater(j["quarantined_editable_cells"],0);self.assertFalse(j["add"]);self.assertGreater(len(j["remove"]),0)
    def test_unknown_cannot_add(self):
        p,e,t,c,g,r,j=self.proposal("unknown");np.testing.assert_array_equal(g,p.grid);self.assertFalse(j["add"])
    def test_protection(self):
        p,e,t,c,g,r,j=self.proposal("protected");np.testing.assert_array_equal(g[p.protected],p.grid[p.protected]);self.assertFalse(np.any((g!=p.grid)&~p.roi))
    def test_noop_clean(self):
        p,e,t,c,g,r,j=self.proposal("clean");np.testing.assert_array_equal(g,p.grid);np.testing.assert_array_equal(r,p.color)
    def test_semantic_requires_2_axes(self):
        p,e,t,c=self.f("handle");views=tuple(v if v.axis==0 else replace(v,semantic=None) for v in p.views)
        with self.assertRaises(ValueError):propose(replace(p,views=views),"semantic_add")
    def test_duplicate_direction_not_two_axes(self):
        p,e,t,c=self.f("solid_restore");v=p.views[0];q=replace(p,views=(v,replace(v,id="copy",family="B")))
        g,r,j=propose(q,"add");self.assertFalse(j["add"])
    def test_bad_label_rejected(self):
        p,e,t,c=self.f("solid_restore");v=p.views[0]
        with self.assertRaises(ValueError):validate(replace(p,views=(replace(v,labels=np.full_like(v.labels,7)),)))
    def test_bad_semantic_rejected(self):
        p,e,t,c=self.f("solid_restore");v=p.views[0]
        with self.assertRaises(ValueError):validate(replace(p,views=(replace(v,semantic=np.ones(v.labels.shape,bool)),)))
    def test_duplicate_id_rejected(self):
        p,e,t,c=self.f("clean")
        with self.assertRaises(ValueError):validate(replace(p,views=(p.views[0],p.views[0])))
    def test_replay_and_rollback_shape(self):
        p,e,t,c,g,r,j=self.proposal("comb");a,b=verify(p,j);np.testing.assert_array_equal(a,g);a,b=rollback(p,g,r,j);np.testing.assert_array_equal(a,p.grid);np.testing.assert_array_equal(b,p.color)
    def test_replay_and_rollback_paint(self):
        p,e,t,c,g,r,j=self.proposal("appearance");a,b=rollback(p,g,r,j);np.testing.assert_array_equal(a,p.grid);np.testing.assert_array_equal(b,p.color)
    def test_tamper_journal(self):
        p,e,t,c,g,r,j=self.proposal("comb");j["add"].append(0)
        with self.assertRaises(ValueError):verify(p,j)
    def test_rehash_does_not_forge(self):
        p,e,t,c,g,r,j=self.proposal("comb");j["add"].append(0);j.pop("sha256");j["sha256"]=digest(j)
        with self.assertRaises(ValueError):verify(p,j)
    def test_changed_grid_rejected(self):
        p,e,t,c,g,r,j=self.proposal("comb");z=p.grid.copy();z.flat[0]=not z.flat[0]
        with self.assertRaises(ValueError):verify(replace(p,grid=z),j)
    def test_changed_roi_rejected(self):
        p,e,t,c,g,r,j=self.proposal("comb");z=p.roi.copy();z.flat[0]=not z.flat[0]
        with self.assertRaises(ValueError):verify(replace(p,roi=z),j)
    def test_changed_rgb_rejected(self):
        p,e,t,c,g,r,j=self.proposal("appearance");v=p.views[0];z=v.rgb.copy();z.flat[0]^=1
        with self.assertRaises(ValueError):verify(replace(p,views=(replace(v,rgb=z),)+p.views[1:]),j)
    def test_rollback_rejects_changed_candidate(self):
        p,e,t,c,g,r,j=self.proposal("comb");g.flat[0]=not g.flat[0]
        with self.assertRaises(ValueError):rollback(p,g,r,j)
    def test_external_same_family_ignored(self):
        p,e,t,c,g,r,j=self.proposal("solid_restore");rev=independent_review(p,j,p);self.assertEqual(rev["eligible_views"],0);self.assertFalse(rev["authorized"])
    def test_external_background_veto(self):
        p,e,t,c,g,r,j=self.proposal("solid_restore");v=e.views[0];q=replace(e,views=(replace(v,labels=np.full_like(v.labels,BG)),))
        z=independent_review(p,j,q);self.assertEqual(len(z["new_addition_veto"]),len(j["add"]));self.assertFalse(z["authorized"])
    def test_external_art_ignored(self):
        p,e,t,c,g,r,j=self.proposal("solid_restore");q=replace(e,views=tuple(replace(v,modality="art") for v in e.views));self.assertEqual(independent_review(p,j,q)["eligible_views"],0)
    def test_color_disagreement_abstains(self):
        p,e,t,c=self.f("appearance");v=p.views[0];q=replace(p,views=(v,replace(v,id="duplicate",rgb=255-v.rgb)))
        g,r,j=propose(q,"paint");self.assertGreater(j["appearance"]["appearance_conflicts"],0);np.testing.assert_array_equal(r,p.color)
    def test_cli_round_trip_and_no_overwrite(self):
        p,e,t,c=self.f("comb")
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);inp=d/"packet.npz";j=d/"j.json";v=d/"preview.npz";b=d/"back.npz";write_packet(inp,p);self.assertEqual(packet_digest(p),packet_digest(read_packet(inp)))
            main(["propose","--packet",str(inp),"--mode","reconcile","--out",str(j)])
            main(["preview","--packet",str(inp),"--journal",str(j),"--out",str(v)])
            main(["rollback","--packet",str(inp),"--journal",str(j),"--preview",str(v),"--out",str(b)])
            with np.load(b,allow_pickle=False) as z:np.testing.assert_array_equal(z["grid"],p.grid)
            with self.assertRaises(FileExistsError):main(["propose","--packet",str(inp),"--mode","reconcile","--out",str(j)])
    def test_score_rejects_bad_expected_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);prepare(d/"batch",1981,1);predict(d/"batch/public",d/"pred")
            with self.assertRaises(ValueError):score(d/"batch",d/"pred",d/"score.json","wrong")
if __name__=="__main__":unittest.main()
