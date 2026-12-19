"""NS.5 sparse source, independent direction, pose/shape and freeze tests."""
import copy,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import negative_space_ns2 as m
import negative_space_ns2_trial as t
import negative_space_ns3 as b
import negative_space_ns5 as a
import negative_space_ns5_trial as trial

def shape(face="xp",size=12,kind="pocket",tilt=.20):
    return (kind,face,size*.31,0 if kind in ("paint","flat","hidden") else size if kind=="through" else 6,tilt,.8)
def observation(face="xp",size=12,kind="pocket"):
    occ,inner=a.geometry(size,shape(face,size,kind))
    v=("ns5_initial_a",);f=m.render_geometry(occ,inner,"light_a",v)
    return m.Observation(m.rgb_image(f,[[.67,.5,.4],[.25,.2,.15]],[211,215,222]),f.mask,np.ones_like(f.mask),v,"light_a",False)
def reading(occ,size,v,p,margin=0,available=True):
    code=int(a.code_grid(occ,v)[p]);n=int((m.camera(v).idx[p]!=m.N).sum())
    lo,hi=(-2,-2) if not available else (-1,-1) if code<0 else (max(0,code-margin),min(n-1,code+margin))
    return dict(view=v,pixel=int(p),lo=lo,hi=hi,available=available)
def targeted(size,o,q=24,arm="adaptive"):
    g,_=a.geometry(size,shape())
    p=a.plan(size,o,list(a.ACQUIRE),q,arm,1,[]);r=[reading(g,size,p["view"],i) for i in p["pixels"]]
    z=a.plan(size,o,list(a.ACQUIRE),q,arm,2,r);r += [reading(g,size,z["view"],i) for i in z["pixels"]]
    return r
class Base(unittest.TestCase):
    def setUp(self):
        self.ctx=a.registered();self.ctx.__enter__()
    def tearDown(self):self.ctx.__exit__(None,None,None)

class Geometry(Base):
    def test_sizes(self):
        for s in (10,12,14):self.assertEqual(int(a.prior(s).sum()),s**3)
    def test_six_opening_faces(self):
        for f in a.FACES:
            g,_=a.geometry(12,shape(f));self.assertLess(int(g.sum()),12**3)
    def test_tilt_changes_geometry(self):
        g,_=a.geometry(12,shape(tilt=.2));z,_=a.geometry(12,shape(tilt=0));self.assertFalse(np.array_equal(g,z))
    def test_sealed_void_has_identical_first_hit(self):
        g,_=a.geometry(12,shape(kind="hidden"));base=a.prior(12)
        self.assertLess(int(g.sum()),int(base.sum()))
        for v in a.ACQUIRE:self.assertTrue(np.array_equal(a.code_grid(g,v),a.code_grid(base,v)))
    def test_true_path_all_axes(self):
        for j,f in enumerate(a.FACES):
            g,_=a.geometry(12,shape(f,kind="through",tilt=0));self.assertTrue(a.spans(a.prior(12),~g,j//2))
    def test_pocket_no_through_path(self):
        g,_=a.geometry(12,shape());self.assertFalse(a.component_spans(a.prior(12),~g))

class Evidence(Base):
    def test_prefix_only(self):
        g,_=a.geometry(12,shape());v="ns5_xp_a"
        for p in a.legal_pixels(12,v)[::7]:
            r=reading(g,12,v,p);e,h=a.ray_cells(12,r);self.assertFalse(g.ravel()[e].any())
            if r["lo"]>=0:self.assertTrue(g.ravel()[h].all())
    def test_uncertainty_protects_more(self):
        g,_=a.geometry(12,shape());v="ns5_xp_a";p=int(a.legal_pixels(12,v)[50])
        r=reading(g,12,v,p);s=reading(g,12,v,p,1);e,h=a.ray_cells(12,r);f,k=a.ray_cells(12,s)
        self.assertTrue(set(f)<=set(e));self.assertTrue(set(h)<=set(k))
    def test_unavailable_no_evidence(self):
        g=a.prior(12);v="ns5_xp_a";p=int(a.legal_pixels(12,v)[0])
        e,h=a.ray_cells(12,reading(g,12,v,p,available=False));self.assertFalse(len(e) or len(h))
    def test_outside_ray_rejected(self):
        v="ns5_xp_a";p=int(a.legal_pixels(12,v)[0]);r=dict(view=v,pixel=p,lo=1000,hi=1000,available=True)
        with self.assertRaises(ValueError):a.validate_read(12,r)
    def test_repeat_ray_rejected(self):
        o=observation();g=a.prior(12);v="ns5_xp_a";p=int(a.legal_pixels(12,v)[0]);r=reading(g,12,v,p)
        with self.assertRaises(ValueError):a.evid(12,o,[r,r])
    def test_exact_opposite_axis_counted_once(self):
        d=a.axis("ns5_initial_top");self.assertEqual(d,(0.,1.,0.))
        self.assertNotEqual(a.axis("ns5_yp_a"),a.axis("ns5_yp_b"))
    def test_initial_and_fresh_no_missing_prefix(self):
        o=observation();count,fresh,protected=a.evid(12,o,[])
        self.assertFalse(fresh.any());self.assertFalse(protected.any())

class Plan(Base):
    def test_equal_view_ray_budget(self):
        o=observation();legal=list(a.ACQUIRE)
        for arm in a.ARMS:
            z=a.plan(12,o,legal,24,arm,1,[])
            self.assertEqual(len(z["pixels"]),24);self.assertEqual(len(set(z["pixels"])),24);self.assertIn(z["view"],legal)
    def test_shared_targeted_first_request(self):
        o=observation();legal=list(a.ACQUIRE)
        self.assertEqual(a.plan(12,o,legal,24,"static",1,[]),a.plan(12,o,legal,24,"adaptive",1,[]))
    def test_known_blocked_not_requested(self):
        o=observation();legal=[v for v in a.ACQUIRE if "_xp_" not in v]
        p=a.plan(12,o,legal,24,"adaptive",1,[]);self.assertIn(p["view"],legal);self.assertIn(p["planned_second"],legal)
    def test_review_not_selectable(self):
        o=observation()
        with self.assertRaises(ValueError):a.plan(12,o,list(a.REVIEW),24,"adaptive",1,[])
    def test_invalid_budget(self):
        o=observation()
        with self.assertRaises(ValueError):a.plan(12,o,list(a.ACQUIRE),25,"adaptive",1,[])
    def test_wrong_first_reply(self):
        o=observation();g=a.prior(12);v="ns5_xn_a"
        r=[reading(g,12,v,int(i)) for i in a.legal_pixels(12,v)[:24]]
        with self.assertRaises(ValueError):a.plan(12,o,list(a.ACQUIRE),24,"adaptive",2,r)
    def test_deterministic(self):
        o=observation();x=a.plan(12,o,list(a.ACQUIRE),24,"adaptive",1,[]);y=a.plan(12,o,list(a.ACQUIRE),24,"adaptive",1,[]);self.assertEqual(x,y)

class Brush(Base):
    def test_no_unwitnessed_or_protected_edits(self):
        o=observation();rs=targeted(12,o);after,tx=a.propose(12,o,rs,24,"adaptive")
        count,fresh,protected=a.evid(12,o,rs);removed=a.prior(12).ravel()&~after.ravel()
        self.assertFalse((removed&((count<2)|~fresh|protected)).any())
        self.assertFalse(a.new_lost(a.prior(12),after,o,rs))
    def test_rollback_exact_and_stale_rejected(self):
        o=observation();r=targeted(12,o);x,tx=a.propose(12,o,r,24,"adaptive")
        self.assertEqual(a.rollback(x,tx).tobytes(),a.prior(12).tobytes());x[0,0,0]=True
        with self.assertRaisesRegex(ValueError,"stale"):a.rollback(x,tx)
    def test_tampered_journal_rejected(self):
        o=observation();r=targeted(12,o);x,tx=a.propose(12,o,r,24,"adaptive");tx["allowed"]+=1
        with self.assertRaisesRegex(ValueError,"changed"):a.rollback(x,tx)
    def test_missing_acquisition_cannot_invent(self):
        o=observation();r=targeted(12,o)
        for z in r:z.update(lo=-2,hi=-2,available=False)
        x,tx=a.propose(12,o,r,24,"adaptive");self.assertFalse(tx["ids"])
    def test_review_budget_includes_two_independent_directions(self):
        o=observation();r=targeted(12,o);x,tx=a.propose(12,o,r,24,"adaptive")
        p=a.review_plan(12,tx,24,list(a.REVIEW))
        self.assertEqual(len(p),2);self.assertEqual(sum(len(z["pixels"]) for z in p),24)
        self.assertNotEqual(a.axis(p[0]["view"]),a.axis(p[1]["view"]))
    def test_review_missing_veto_if_edit(self):
        o=observation();r=targeted(12,o);x,tx=a.propose(12,o,r,24,"adaptive");p=a.review_plan(12,tx,24,list(a.REVIEW))
        if not tx["ids"]:self.skipTest("planner made no edit in this fixture")
        rr=[reading(a.prior(12),12,z["view"],i,available=False) for z in p for i in z["pixels"]]
        self.assertEqual(a.review_veto(12,tx,rr,24),"review_unavailable")
    def test_review_protects_measured_surface(self):
        base=a.prior(12);v="ns5_review_xp_a";p=int(a.legal_pixels(12,v)[50]);r=reading(base,12,v,p);_,hit=a.ray_cells(12,r)
        self.assertGreater(len(hit),0);tx={"ids":hit.tolist()}
        plan=[r]
        for x in a.legal_pixels(12,v):
            if x!=p and len(plan)<12:plan.append(reading(base,12,v,int(x)))
        w="ns5_review_xp_b";plan.extend(reading(base,12,w,int(x)) for x in a.legal_pixels(12,w)[:12])
        self.assertEqual(a.review_veto(12,tx,plan,24),"review_surface_conflict")

class Protocol(Base):
    def test_receipt_changed_before_private_read(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"request.json";p.write_text("{}");h=m.digest(p);p.write_text("altered")
            with self.assertRaisesRegex(ValueError,"receipt"):trial.validate_req(Path(d),{},p,h)
    def test_private_key_groups_no_pose_metadata(self):
        rows,_=trial.case_rows(1234)
        self.assertEqual(len(rows),33);self.assertEqual(set(r["h"][1] for r in rows if r["group"]=="oriented"),set(a.FACES))
    def test_corrected_code_does_not_touch_old_protocol(self):
        self.assertFalse(set(a.ACQUIRE)&set(m.PROTOCOL["views"]));self.assertFalse(set(a.REVIEW)&set(a.ACQUIRE))
if __name__=="__main__":unittest.main()
