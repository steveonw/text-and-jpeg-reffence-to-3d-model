import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest
from pathlib import Path
import numpy as np
from fixture_views import AXES,write
from brush_certify_cli import start,follow,export
from test_brush_disagreement import simple,case,reply,doc

class CLI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.t=simple();self.b=self.t.copy();self.b[26:39,30:35,30:33]=True;self.case=case(self.p/'case',self.t,self.b)
    def tearDown(self):self.tmp.cleanup()
    def test_matched_stage_and_export(self):
        r=start(self.case,'certify',list(AXES),self.p/'initial.json');z=reply(self.t,r['rays'][:4]);write(self.p/'prefix.json',doc(z))
        r=follow(self.case,self.p/'initial.json',self.p/'prefix.json',self.p/'follow.json');write(self.p/'replies.json',doc(reply(self.t,r['rays'])))
        export(self.case,self.p/'initial.json',self.p/'replies.json',self.p/'out',self.p/'follow.json',self.p/'prefix.json')
        a=np.load(self.p/'out/verified.npy');self.assertTrue((self.p/'out/ghost_layers.npz').is_file());self.assertFalse(((self.b==self.t)&(a!=self.t)).any());np.testing.assert_array_equal(np.load(self.case/'packet/candidate.npy'),self.b)
    def test_missing_followup_rejected(self):
        r=start(self.case,'certify',list(AXES),self.p/'initial.json');write(self.p/'source.json',doc(reply(self.t,r['rays'])))
        with self.assertRaises(ValueError):export(self.case,self.p/'initial.json',self.p/'source.json',self.p/'out')
    def test_changed_request_rejected(self):
        r=start(self.case,'weighted',list(AXES),self.p/'initial.json');write(self.p/'source.json',doc(reply(self.t,r['rays'])));r['rays'].reverse();write(self.p/'initial.json',r)
        with self.assertRaises(ValueError):export(self.case,self.p/'initial.json',self.p/'source.json',self.p/'out')
    def test_unrequested_reply_rejected(self):
        r=start(self.case,'weighted',list(AXES),self.p/'initial.json');z=reply(self.t,r['rays']);z.reverse();write(self.p/'source.json',doc(z))
        with self.assertRaises(ValueError):export(self.case,self.p/'initial.json',self.p/'source.json',self.p/'out')
    def test_no_overwrite(self):
        start(self.case,'weighted',list(AXES),self.p/'initial.json')
        with self.assertRaises(FileExistsError):start(self.case,'weighted',list(AXES),self.p/'initial.json')
if __name__=='__main__':unittest.main()
