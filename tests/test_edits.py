"""09A.5 acceptance, rollback, and evidence boundary tests."""
import copy
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from fixture_views import N,images,project,save_views,write
from fixture_edits import (constraints,make_proposal,verify_proposal,commit,rollback,replay,
                           hash_grid,range_ray,dry_run,OPS)
from check_edits import sample_line,score
from fixture_hypotheses import inspect as hypotheses_inspect
from fixture_clearance import inspect as clearance_inspect
from fixture_edits import inspect as edit_inspect


def doc(samples=()):
    return dict(version=1,kind='exact_calibrated_synthetic_first_hit',samples=list(samples))


def observation(truth,axis='z'):
    return {v:images(project(truth,v)) for v in (axis+'+',axis+'-')}


def build():
    truth=np.zeros((N,)*3,bool);truth[20:25,20:25,20:25]=True
    base=truth.copy();base[25,20:25,20:25]=True
    return truth,base


class EvidenceJournal(unittest.TestCase):
    def test_subtract_exact_rollback_and_replay(self):
        truth,base=build();ev=constraints('z',base,observation(truth),doc(),'fixture')
        before=base.copy();p=make_proposal(base,truth,ev,'subtract')
        result,e=commit(base,p,ev)
        self.assertTrue(np.array_equal(result,truth))
        self.assertTrue(np.array_equal(rollback(result,e),base))
        self.assertTrue(np.array_equal(rollback(result,e),base))
        self.assertTrue(np.array_equal(replay(base,e,ev),result))
        self.assertTrue(np.array_equal(base,before))
        self.assertEqual(e['verdict']['removed_cells'],25)

    def test_sequential_journal_reverse_order(self):
        truth,base=build();ev=constraints('z',base,observation(truth),doc(),'fixture')
        mid=base.copy();mid[25,20:22,20:25]=False
        state,e1=commit(base,make_proposal(base,mid,ev,'first'),ev)
        last,e2=commit(state,make_proposal(state,truth,ev,'second'),ev)
        with self.assertRaises(ValueError):rollback(last,e1)
        self.assertTrue(np.array_equal(rollback(rollback(last,e2),e1),base))
        self.assertTrue(np.array_equal(replay(replay(base,e1,ev),e2,ev),truth))

    def test_score_refuses_changed_range_before_private_access(self):
        from check_clearance import freeze as pf
        from check_hypotheses import freeze as hf
        from check_edits import freeze as ef
        with TemporaryDirectory() as d:
            root=Path(d);folder=root/'inspect'/'anonymous';measure=root/'measurements';measure.mkdir()
            t,b=build();save_views(folder,t,'z');np.save(folder/'candidate.npy',b)
            write(measure/'anonymous.json',doc())
            ps=pf(root/'inspect',root/'prior')
            hs=hf(root/'inspect',root/'prior',ps,root/'hyp')
            es=ef(root/'inspect',root/'prior',ps,root/'hyp',hs,measure,root/'frozen')
            # No evaluator folder exists. Any private read would fail differently.
            write(measure/'anonymous.json',doc([dict(camera='z+',pixel_xy=[1,1],code=0)]))
            with self.assertRaisesRegex(ValueError,'Input changed after freeze'):
                score(root,root/'prior',ps,root/'hyp',hs,root/'frozen',es)
            with self.assertRaisesRegex(ValueError,'Freeze receipt has changed'):
                score(root,root/'prior',ps,root/'hyp',hs,root/'frozen','0'*64)

    def test_mask_perfect_wrong_depth_rejected(self):
        truth,base=build();base=truth.copy();base[24,24,:]=False
        ev=constraints('z',base,observation(truth),doc(),'fixture')
        wrong=base.copy();wrong[24,24,1]=True
        _,verdict=verify_proposal(base,make_proposal(base,wrong,ev,'wrong_depth'),ev)
        self.assertEqual(verdict['after']['missing_rays'],0)
        self.assertIn('addition_without_measured_hit',verdict['reasons'])
        self.assertFalse(verdict['eligible'])
        self.assertFalse(np.array_equal(wrong,truth))

    def test_localized_add_only_exact_measured_hit(self):
        truth,base=build();base=truth.copy();base[21,21,24]=False
        samples=[dict(camera='z+',pixel_xy=[21,N-1-21],code=25)]
        ev=constraints('z',base,observation(truth),doc(samples),'fixture')
        self.assertEqual(int(ev.occupied.sum()),1)
        result,e=commit(base,make_proposal(base,truth,ev,'restore'),ev)
        self.assertEqual(e['verdict']['added_cells'],1)
        self.assertTrue(np.array_equal(result,truth))
        self.assertTrue(np.array_equal(rollback(result,e),base))
        wrong=truth.copy();wrong[21,21,23]=False
        self.assertFalse(verify_proposal(base,make_proposal(base,wrong,ev,'bad'),ev)[1]['eligible'])
        ev2=constraints('z',base,observation(truth),doc(),'without')
        self.assertFalse(verify_proposal(base,make_proposal(base,truth,ev2,'unmeasured'),ev2)[1]['eligible'])

    def test_single_witness_and_unchanged_masks(self):
        t,b=build();b=t.copy();b[20,20,21:25]=False
        ev=constraints('z',b,observation(t),doc(),'f')
        self.assertTrue(ev.protected[20,20,20])
        bad=b.copy();bad[20,20,20]=False
        v=verify_proposal(b,make_proposal(b,bad,ev,'erase_last_hit'),ev)[1]
        self.assertIn('protected_witness_removed',v['reasons'])
        self.assertIn('new_observation_regression',v['reasons'])

    def test_bad_hashes_and_roi_stale_base(self):
        t,b=build();ev=constraints('z',b,observation(t),doc(),'f')
        p=make_proposal(b,t,ev,'ok');out,e=commit(b,p,ev)
        for key,value in [('base_sha256','0'*64),('evidence_sha256','bad'),('result_sha256','bad'),('roi',[[0,1]]*3)]:
            bad=copy.deepcopy(p);bad[key]=value
            with self.assertRaises(ValueError):dry_run(b,bad,ev)
        with self.assertRaises(ValueError):replay(t,e,ev)
        with self.assertRaises(ValueError):rollback(b,e)
        bad=copy.deepcopy(e);bad['proposal']['operations'][0]['cells'].pop()
        with self.assertRaises(ValueError):rollback(out,bad)
        bad=copy.deepcopy(e);bad['verdict']['added_cells']=123
        with self.assertRaises(ValueError):replay(b,bad,ev)

    def test_exact_range_camera_orientation(self):
        t,b=build()
        for v in ('x+','x-','y+','y-','z+','z-'):
            depth=project(t,v)
            row,col=np.argwhere(depth>0)[0]
            s=dict(camera=v,pixel_xy=[int(col),int(row)],code=int(depth[row,col]))
            free,hit=range_ray(s);line=sample_line(s)
            self.assertTrue(t[hit]);self.assertFalse(t[free].any())
            self.assertEqual(tuple(x[s['code']-1] for x in line),hit)

    def test_conflicting_masks_and_range_block(self):
        t,b=build();obs=observation(t)
        # Same world location, mirrored opposite pixel; conflicting masks.
        obs['z-']['mask'][N-1-20,N-1-20]=0
        ev=constraints('z',b,obs,doc(),'f')
        self.assertGreater(ev.conflicts,0)
        self.assertIn('conflicting_source_evidence',verify_proposal(b,make_proposal(b,t,ev,'base'),ev)[1]['reasons'])
        # A positive range hit on a source-background ray also conflicts.
        ev=constraints('z',b,observation(t),doc([dict(camera='z+',pixel_xy=[0,0],code=20)]),'f')
        self.assertGreater(ev.conflicts,0)
        self.assertFalse(verify_proposal(b,make_proposal(b,t,ev,'base'),ev)[1]['eligible'])

    def test_unavailable_is_not_free(self):
        t,b=build();obs=observation(t)
        for v,xx in [('z+',25),('z-',N-1-25)]:
            obs[v]['mask'][N-1-20,xx]=128
            obs[v]['clay'][N-1-20,xx]=0
        ev=constraints('z',b,obs,doc(),'f')
        self.assertFalse(ev.free[25,20].any())
        self.assertIn('subtraction_without_observed_empty_evidence',verify_proposal(b,make_proposal(b,t,ev,'base'),ev)[1]['reasons'])

    def test_budget_and_duplicates_and_precondition(self):
        t,b=build();ev=constraints('z',b,observation(t),doc(),'f')
        p=make_proposal(b,t,ev,'ok')
        bad=copy.deepcopy(p);bad['operations'][0]['cells'].append(bad['operations'][0]['cells'][0])
        with self.assertRaises(ValueError):dry_run(b,bad,ev)
        bad=copy.deepcopy(p);bad['operations'][0]['kind']=OPS[1]
        with self.assertRaises(ValueError):dry_run(b,bad,ev)
        bigger=b.copy();bigger[0:20,0:20,0:20]=True
        with self.assertRaisesRegex(ValueError,'budget'):dry_run(b,make_proposal(b,bigger,ev,'big'),ev)

    def test_disconnected_restoration_refused(self):
        t,b=build();b=t.copy();s=[dict(camera='z+',pixel_xy=[40,N-1-40],code=20)]
        # Use only x mask for the original shape, allow the ray conflict to be
        # detected; separately test a source truth with real disconnected point.
        t[40,40,19]=True;ev=constraints('z',b,observation(t),doc(s),'f')
        v=verify_proposal(b,make_proposal(b,t,ev,'disconnected'),ev)[1]
        self.assertIn('new_disconnected_component_or_empty_model',v['reasons'])

    def test_unchanged_shading_not_authorization(self):
        t,b=build();b=t.copy();obs=observation(t);obs['z+']['clay'][N-1-20,20]=80
        ev=constraints('z',b,obs,doc(),'f')
        self.assertFalse(verify_proposal(b,make_proposal(b,b,ev,'nothing'),ev)[1]['eligible'])

    def test_prior_outputs_verified_and_no_change_control(self):
        with TemporaryDirectory() as d:
            p=Path(d);t,b=build();save_views(p/'packet',t,'z');np.save(p/'packet/candidate.npy',b)
            clearance_inspect(p/'packet',p/'prior');hypotheses_inspect(p/'packet',p/'prior',p/'hyp')
            write(p/'range.json',doc())
            r=edit_inspect(p/'packet',p/'prior',p/'hyp',p/'range.json',p/'out')
            self.assertEqual(r['decision'],'commit_supported_patch')
            self.assertTrue(np.array_equal(np.load(p/'out/result.npy'),t))
            report=json.loads((p/'hyp/hypotheses.json').read_bytes());report['hypotheses'][0]['geometry_sha256']='bad'
            write(p/'hyp/hypotheses.json',report)
            with self.assertRaises(ValueError):edit_inspect(p/'packet',p/'prior',p/'hyp',p/'range.json',p/'out2')


if __name__=='__main__':unittest.main()
