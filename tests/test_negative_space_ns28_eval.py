import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'kit'))
import unittest
from negative_space_ns28_eval import screen
S=dict(minimum_rgb_gain=.05,minimum_line_gain=.05,max_rgb_view_regression=.75,max_line_view_regression=1.5,max_quiet_view_regression=.5)
C=dict(minimum_line_gain=.03,max_rgb_aggregate_regression=.75,max_rgb_view_regression=.75,max_line_view_regression=1.5,max_quiet_view_regression=.5)
def sample(rgb,line,quiet):
    return {'v':{'rgb':[20,20*rgb],'line':[10,10*line],'quiet':[5,5*quiet],'line_sign':[10,0.]}}
class TestGates(unittest.TestCase):
    def test_pass_never_authorizes(self):
        a=screen(sample(25,30,4),sample(19,23,3.8),sample(18.5,22,3.7),S,C)
        self.assertTrue(a['passes_both']);self.assertFalse(a['authorized'])
    def test_color_cannot_hide_line_loss(self):
        a=screen(sample(25,30,4),sample(19,23,3.8),sample(15,31,3.7),S,C)
        self.assertFalse(a['passes_both']);self.assertFalse(a['source_gates']['line_gain'])
    def test_false_edges_block(self):
        a=screen(sample(25,30,4),sample(19,23,3.8),sample(18.5,22,4.4),S,C)
        self.assertFalse(a['passes_comparator']);self.assertFalse(a['comparator_gates']['quiet_view'])
    def test_missing_line_evidence(self):
        a=sample(25,30,4); b=sample(19,23,3.8); c=sample(18.5,22,3.7)
        for v in (a,b,c):v['v']['line']=[0,0.]
        self.assertFalse(screen(a,b,c,S,C)['passes_both'])
    def test_no_gain_against_comparator(self):
        a=screen(sample(25,30,4),sample(19,23,3.8),sample(18.5,23,3.7),S,C)
        self.assertTrue(a['passes_source']);self.assertFalse(a['passes_comparator'])
if __name__=='__main__':unittest.main()
