import json,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from fixture_views import N,project,images,save_views,write,calibration
from fixture_edits import constraints,make_proposal,verify_proposal,rollback
from agent_trial import verify,context
from observation_policy import legal,choose,validate_choices,simulate_constraints,alternatives
from witness_preflight import verify_v2,commit_v2,replay_v2

class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.base=np.zeros((N,)*3,bool);self.base[10,10,11]=True
        self.target=np.zeros_like(self.base);self.target[10,10,10]=True
        self.obs={v:images(project(self.target,v)) for v in ('z+','z-')}
        self.doc=dict(version=1,kind='exact_calibrated_synthetic_first_hit',samples=[dict(camera='z+',pixel_xy=[10,53],code=11)])
        self.ev=constraints('z',self.base,self.obs,self.doc,'preflight')
    def test_atomic_measured_replacement(self):
        p=make_proposal(self.base,self.target,self.ev,'replacement')
        self.assertEqual(verify_proposal(self.base,p,self.ev)[1]['reasons'],['protected_witness_removed'])
        a,v=verify_v2(self.base,p,self.ev,None);self.assertTrue(v['eligible'])
        self.assertTrue(np.array_equal(a,self.target))
        a,j=commit_v2(self.base,p,self.ev,None)
        self.assertTrue(np.array_equal(rollback(a,j),self.base))
        self.assertTrue(np.array_equal(replay_v2(self.base,j,self.ev,None),a))
    def test_removed_foreground_no_replacement(self):
        a=np.zeros_like(self.base)
        v=verify_v2(self.base,make_proposal(self.base,a,self.ev,'loss'),self.ev,None)[1]
        self.assertFalse(v['eligible']);self.assertIn('new_observation_regression',v['reasons'])
    def test_unmeasured_replacement(self):
        a=np.zeros_like(self.base);a[10,10,9]=True
        v=verify_v2(self.base,make_proposal(self.base,a,self.ev,'guess'),self.ev,None)[1]
        self.assertIn('addition_without_measured_hit',v['reasons'])
    def test_measured_hit_protection(self):
        a=np.zeros_like(self.target);a[10,10,9]=True
        ev=constraints('z',self.target,self.obs,self.doc,'measured')
        v=verify_v2(self.target,make_proposal(self.target,a,ev,'bad'),ev,None)[1]
        self.assertIn('protected_witness_removed',v['reasons'])
    def test_contradiction_blocks_atomic(self):
        ev=replace(self.ev,conflicts=1)
        v=verify_v2(self.base,make_proposal(self.base,self.target,ev,'mixed'),ev,None)[1]
        self.assertIn('conflicting_source_evidence',v['reasons'])
    def test_additional_mask_preserved(self):
        # Side mask sees old singleton; replacement at different z would
        # lose observed old ray, so v2 must still reject.
        fg=self.base.any(0);bg=np.zeros_like(fg)
        v=verify_v2(self.base,make_proposal(self.base,self.target,self.ev,'mixed'),self.ev,(0,fg,bg))[1]
        self.assertIn('additional_mask_regression',v['reasons'])

class PolicyTests(unittest.TestCase):
    def test_exact_quotas(self):
        g={'group':'A','availability':['mask:y+','range:z+','range:z-']}
        validate_choices([g],{'A':{'mask':'mask:y+','range':'range:z-'}})
        for c in [{'A':{'mask':'none','range':'range:z-'}},{'A':{'mask':'range:z-','range':'none'}},{}]:
            with self.assertRaises(ValueError):validate_choices([g],c)
        validate_choices([{'group':'A','availability':[]}],{'A':{'mask':'none','range':'none'}})
    def test_signed_range_simulation(self):
        with TemporaryDirectory() as d:
            p=Path(d);a=np.zeros((N,)*3,bool);a[10:15,20:24,25:30]=True
            save_views(p/'packet',a,'x');np.save(p/'packet/candidate.npy',a)
            write(p/'range.json',dict(version=1,kind='exact_calibrated_synthetic_first_hit',samples=[]))
            opts=['range:z+','range:z-','mask:z+'];write(p/'availability.json',dict(options=opts,semantic_note=''))
            b,e,_=context(p)
            for opt in opts:
                s,v=opt.split(':');d=project(a,v)
                reply=dict(choice=opt,status='fulfilled',calibration=calibration(v),
                    kind='trusted_binary_mask' if s=='mask' else 'exact_calibrated_synthetic_first_hit',
                    values=(d if s=='range' else (d>0).astype('u1')).tolist())
                actual,ev,extra=context(p,reply)
                sim,se=simulate_constraints(b,e,v,project(a,v),s)
                self.assertTrue(np.array_equal(ev.free,sim.free))
                self.assertTrue(np.array_equal(ev.occupied,sim.occupied))
                self.assertTrue(np.array_equal(ev.protected,sim.protected))
                self.assertEqual(ev.conflicts,sim.conflicts)
    def test_frontier_uses_gain_before_area(self):
        opts=['mask:y+','mask:z+']
        row=dict(simulated_actionable_gain_sum=0,simulated_positive_worlds=0,simulated_changed_pixels_sum=0,
                 candidate_depth_discontinuities=0,candidate_boundary_pixels=100)
        g=dict(group='a',availability=opts,semantic_note='',public_option_features={opts[0]:row,opts[1]:row|dict(simulated_actionable_gain_sum=1,candidate_boundary_pixels=1)})
        self.assertEqual(choose(g,'mask','frontier'),'mask:z+')
        self.assertEqual(choose(g,'mask','random'),choose(g,'mask','random'))

if __name__=='__main__':unittest.main()
