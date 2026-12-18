"""Public policy smoke tests with hand-authored generic numerical inputs."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'kit'))
from agent_trial import deterministic_view, choose_edits

class PolicySmoke(unittest.TestCase):
    def group(self):
        return dict(conflict_count=0, availability=['mask:y+', 'range:y+', 'mask:z+'],
                    initial_supported_patch_fixes_residuals=False, semantic_note='',
                    recommendation={'axis':'y','primary_camera':'y+'},
                    source_status='silhouette_disagreement')
    def test_mask_or_range(self):
        self.assertEqual(deterministic_view(self.group()),'range:y+')
    def test_conflict(self):
        g=self.group();g['conflict_count']=1
        self.assertEqual(deterministic_view(g),'none')
    def test_already_resolved(self):
        g=self.group();g['initial_supported_patch_fixes_residuals']=True
        self.assertEqual(deterministic_view(g),'none')
    def test_gate_and_tie_break(self):
        rows=[dict(id='bad',eligible=False,improvement=99,changed_cells=1),
              dict(id='a',eligible=True,improvement=5,changed_cells=3),
              dict(id='b',eligible=True,improvement=5,changed_cells=2)]
        self.assertEqual(choose_edits(rows),'b')
        self.assertEqual(choose_edits(rows[:1]),'none')

if __name__=='__main__': unittest.main()
