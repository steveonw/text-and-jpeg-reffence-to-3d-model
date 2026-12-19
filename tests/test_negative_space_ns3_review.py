import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"kit"))
import negative_space_ns2 as m
import negative_space_ns3 as b
import negative_space_ns3_review as r

class Review(unittest.TestCase):
    def test_view_protocol_not_mutated(self):
        original=m.VIEWS;protocol=b.obj_digest(m.PROTOCOL)
        with r.extra_views():
            self.assertEqual(len(set(r.VIEWS)&set(original)),0)
            self.assertEqual(b.obj_digest(m.PROTOCOL),protocol)
            self.assertTrue(all(m.camera(v).idx.size for v in r.VIEWS))
        self.assertIs(m.VIEWS,original)
        self.assertEqual(b.obj_digest(m.PROTOCOL),protocol)
    def test_hidden_shallow_damage_can_survive_silhouette(self):
        base=b.base_grid();after,_=m.geometry(m.Hypothesis("groove",6.,0.,0,1))
        with r.extra_views():
            f=m.render_geometry(base,np.zeros((m.N,6),bool),"light_a",tuple(r.VIEWS))
            o=m.Observation(np.zeros(f.mask.shape+(3,),np.uint8),f.mask,np.ones_like(f.mask),tuple(r.VIEWS),"light_a",False)
            self.assertEqual(b.holdout_gate(base,after,o),"accepted")
            self.assertTrue(((base&~after)&~m.observed_empty(o)).any())
    def test_wrong_through_cut_detected_by_near_axis_view(self):
        base=b.base_grid();after,_=m.geometry(m.Hypothesis("through",7.,0.,0,10))
        with r.extra_views():
            f=m.render_geometry(base,np.zeros((m.N,6),bool),"light_a",tuple(r.VIEWS))
            o=m.Observation(np.zeros(f.mask.shape+(3,),np.uint8),f.mask,np.ones_like(f.mask),tuple(r.VIEWS),"light_a",False)
            self.assertEqual(b.holdout_gate(base,after,o),"holdout_foreground_loss")
