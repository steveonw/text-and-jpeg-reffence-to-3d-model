import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest
from pathlib import Path
import numpy as np
from fixture_views import N,save_views,write
from comparative_brush import read
from brush_cli import run,undo
from test_comparative_brush import simple,stroke

class Tool(unittest.TestCase):
    def test_run_undo_and_obj(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case=root/'case';case.mkdir();t=simple();b=t.copy();b[26:39,30:35,30:33]=True
            save_views(case/'packet',t,'z');np.save(case/'packet/candidate.npy',b);write(case/'stroke.json',stroke())
            out=root/'out';r=run(case,out,'caliper',objs=True)
            self.assertEqual(r['status'],'experimental_review_only');np.testing.assert_array_equal(np.load(out/'verified.npy'),t)
            self.assertTrue((out/'verified.obj').is_file());self.assertGreater(r['mesh_review']['verified']['triangles'],0)
            np.testing.assert_array_equal(undo(out,'verified',root/'undone.npy'),b);np.testing.assert_array_equal(np.load(case/'packet/candidate.npy'),b)
            with self.assertRaises(ValueError):undo(out,'verified',root/'undone.npy')
    def test_inferred_preview_undo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case=root/'case';case.mkdir();t=simple();b=t.copy();b[26:39,30:35,30:33]=True
            save_views(case/'packet',t,'x');np.save(case/'packet/candidate.npy',b);write(case/'stroke.json',stroke())
            out=root/'out';r=run(case,out)
            self.assertEqual(r['preview']['status'],'inferred_preview_not_commit');np.testing.assert_array_equal(np.load(out/'verified.npy'),b)
            np.testing.assert_array_equal(undo(out,'inferred_preview',root/'undone.npy'),b)
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case=root/'case';case.mkdir();b=simple();save_views(case/'packet',b,'z');np.save(case/'packet/candidate.npy',b);write(case/'stroke.json',stroke())
            with self.assertRaises(FileExistsError):run(case,case)

if __name__=='__main__':unittest.main()
