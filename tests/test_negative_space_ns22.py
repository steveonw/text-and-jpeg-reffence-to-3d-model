import sys,unittest,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns21_trial import plates,load_bytes
from negative_space_ns21 import discover,image_digest,UNKNOWN
from negative_space_ns22 import *
from negative_space_ns22_trial import shape,Oracle,response_scout,response_gate

class TestRangeHandoff(unittest.TestCase):
    def setup(self,family='rect_through',target='through',floor=-.16):
        raw,p,a,b,g,t=plates(family,2204026);s=load_bytes(raw)
        d=discover(s,p,a,b,g)
        sc=make_scout(s,p,a,b,g,d,d['sha256'],d['components'][0]['index'])
        t.update(target=target,floor_z=floor)
        o=Oracle(shape(s,p,t)[0]);return s,p,a,b,g,t,d,sc,o
    def make(self,family='rect_through',target='through',floor=-.16,mode='honest'):
        s,p,a,b,g,t,d,sc,o=self.setup(family,target,floor)
        sr=response_scout(o,p,sc,mode)
        pl=plan(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr))
        return s,p,a,b,g,t,d,sc,o,sr,pl
    def complete(self,family='rect_through',target='through',floor=-.16,mode='honest'):
        s,p,a,b,g,t,d,sc,o,sr,pl=self.make(family,target,floor,mode)
        q=request(s,pl,pl['sha256']) if pl['proposal'] else None
        rs=response_gate(o,p,q,t,mode) if q else None
        r,raw=decide(s,pl,pl['sha256'],q,rs,digest(q) if q else None,digest(rs) if rs else None)
        self.assertFalse(r['authorized']);self.assertFalse(r['physical_evidence'])
        return r,raw,(s,p,a,b,g,t,d,sc,o,sr,pl,q,rs)
    def test_scout_through(self):
        *_,pl=self.make();self.assertEqual(pl['scout_mode'],'through');self.assertEqual(pl['floor_provenance'],'control_only_midpoint')
    def test_floor_estimate(self):
        *_,pl=self.make('pocket','pocket',.19);self.assertEqual(pl['scout_mode'],'pocket');self.assertAlmostEqual(pl['floor_z'],.19);self.assertEqual(pl['floor_provenance'],'axial_range_estimate')
    def test_floor_estimate_other(self):
        *_,pl=self.make('pocket','pocket',-.23);self.assertAlmostEqual(pl['floor_z'],-.23)
    def test_paint_source(self):
        *_,pl=self.make('paint','unchanged');self.assertEqual(pl['scout_mode'],'unchanged')
    def test_false_mask(self):
        *_,pl=self.make('shared_false_mask','unchanged');self.assertTrue(pl['mask_disagreement']);self.assertEqual(pl['scout_mode'],'unchanged')
    def test_missing_scout(self):
        *_,pl=self.make(mode='missing_scout');self.assertIsNone(pl['proposal']);self.assertEqual(pl['reason'],'scout unavailable')
    def test_slanted_floor(self):
        *_,pl=self.make('pocket','slanted_floor');self.assertIsNone(pl['proposal']);self.assertIn('nonplanar',pl['reason'])
    def test_double_pocket(self):
        *_,pl=self.make('pocket','double_pocket');self.assertIsNone(pl['proposal']);self.assertIn('lower surface',pl['reason'])
    def test_wrong_floor_scout(self):
        *_,pl=self.make('pocket','pocket',-.16,'wrong_floor_scout');self.assertAlmostEqual(pl['floor_z'],-.07)
    def test_candidate_auto_binding(self):
        s,p,a,b,g,t,d,sc,o,sr,pl=self.make()
        z=d['components'][0]['interface'];self.assertEqual(pl['proposal']['upper_faces'],z['upper_faces']);self.assertEqual(pl['proposal']['lower_faces'],z['lower_faces'])
        self.assertEqual(pl['proposal']['normal_scope'],z['proposed_normal_scope'])
        self.assertEqual(len(set(pl['proposal']['families']+[sc['lineage']])),3)
    def test_external_pin(self):
        s,p,a,b,g,t,d,sc,o,sr,pl=self.make()
        with self.assertRaisesRegex(ValueError,'pin'):plan(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,'wrong')
    def test_discovery_mutated(self):
        s,p,a,b,g,t,d,sc,o=self.setup();d['components'][0]['interface']['upper_faces'].pop()
        with self.assertRaisesRegex(ValueError,'replay'):make_scout(s,p,a,b,g,d,d['sha256'],sc['component'])
    def test_scout_mutated(self):
        s,p,a,b,g,t,d,sc,o,sr,pl=self.make();sc['rows'][0]['point'][0]+=.1
        with self.assertRaisesRegex(ValueError,'replay'):plan(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr))
    def test_response_wrong_state(self):
        s,p,a,b,g,t,d,sc,o,sr,pl=self.make();sr['rows'][0]['value']=0
        with self.assertRaisesRegex(ValueError,'null'):plan(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr))
    def test_response_wrong_family(self):
        s,p,a,b,g,t,d,sc,o,sr,pl=self.make();sr['rows'][0]['family']='oblique-B'
        with self.assertRaisesRegex(ValueError,'identity'):plan(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr))
    def test_missing_mask_no_scout(self):
        raw,p,a,b,g,t=plates('unknown_upper',2204026);s=load_bytes(raw);d=discover(s,p,a,b,g)
        with self.assertRaisesRegex(ValueError,'no discovered interface'):make_scout(s,p,a,b,g,d,d['sha256'],1)
    def test_through_preview_and_replay(self):
        r,raw,x=self.complete();self.assertEqual(r['selected'],'through');self.assertIsNotNone(raw)
        s,p,a,b,g,t,d,sc,o,sr,pl,q,rs=x
        self.assertEqual(verify(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr),pl,pl['sha256'],q,rs,digest(q),digest(rs),r,r['sha256'],raw),s.raw)
        r['authorized']=True
        with self.assertRaisesRegex(ValueError,'decision replay'):verify(s,p,a,b,g,d,d['sha256'],sc,sc['sha256'],sr,digest(sr),pl,pl['sha256'],q,rs,digest(q),digest(rs),r,r['sha256'],raw)
    def test_pocket_preview(self):
        r,raw,_=self.complete('pocket','pocket',.19);self.assertEqual(r['selected'],'pocket');self.assertIsNotNone(raw)
    def test_paint_no_edit(self):
        r,raw,_=self.complete('paint','unchanged');self.assertEqual(r['selected'],'unchanged');self.assertIsNone(raw)
    def test_false_mask_no_edit(self):
        r,raw,_=self.complete('shared_false_mask','unchanged');self.assertIn('mask contradiction',r['reason']);self.assertIsNone(raw)
    def test_two_false_oblique_blocked(self):
        r,raw,_=self.complete(mode='both_false_gate');self.assertEqual(r['status'],'overlay_only');self.assertIsNone(raw)
    def test_all_false_can_pass(self):
        r,raw,_=self.complete('shared_false_mask','unchanged',mode='all_false');self.assertEqual(r['selected'],'through');self.assertIsNotNone(raw)
    def test_wrong_floor_blocked(self):
        r,raw,_=self.complete('pocket','pocket',-.16,'wrong_floor_scout');self.assertEqual(r['status'],'overlay_only');self.assertIsNone(raw)
    def test_one_false_blocked(self):
        r,raw,_=self.complete(mode='one_false_gate');self.assertEqual(r['status'],'overlay_only');self.assertIsNone(raw)
    def test_missing_gate(self):
        r,raw,_=self.complete(mode='missing_gate');self.assertEqual(r['status'],'overlay_only');self.assertIsNone(raw)
    def test_missing_scout_decision(self):
        r,raw,_=self.complete(mode='missing_scout');self.assertEqual(r['status'],'scout_withheld');self.assertIsNone(raw)
    def test_modified_plan(self):
        s,p,a,b,g,t,d,sc,o,sr,pl=self.make();pl['proposal']['floor_z']+=.1
        with self.assertRaisesRegex(ValueError,'sealed record pin'):request(s,pl,pl['sha256'])
if __name__=='__main__':unittest.main()
