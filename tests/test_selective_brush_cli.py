import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import tempfile,unittest
from pathlib import Path
import numpy as np
from fixture_views import AXES,write
from brush_certify_cli import start,follow
from selective_brush_cli import export
from test_brush_disagreement import simple,case,reply,doc
class CLI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.t=simple();self.b=self.t.copy();self.b[26:39,30:35,30:33]=True;self.case=case(self.p/'case',self.t,self.b)
        self.initial=self.p/'initial.json';self.prefix=self.p/'prefix.json';self.follow=self.p/'follow.json';self.source=self.p/'source.json';self.out=self.p/'out'
    def tearDown(self):self.tmp.cleanup()
    def setup_plan(self):
        r=start(self.case,'certify_no_ghost',list(AXES),self.initial);write(self.prefix,doc(reply(self.t,r['rays'][:4])));q=follow(self.case,self.initial,self.prefix,self.follow);write(self.source,doc(reply(self.t,q['rays'])));return q
    def test_export(self):
        self.setup_plan();r=export(self.case,self.initial,self.source,self.out,self.follow,self.prefix)
        a=np.load(self.out/'verified.npy');self.assertFalse(np.any((self.b==self.t)&(a!=self.t)));self.assertTrue((self.out/'selective_layers.npz').exists());np.testing.assert_array_equal(np.load(self.case/'packet/candidate.npy'),self.b)
    def test_requires_followup(self):
        r=start(self.case,'certify_no_ghost',list(AXES),self.initial);write(self.source,doc(reply(self.t,r['rays'])))
        with self.assertRaises(ValueError):export(self.case,self.initial,self.source,self.out)
    def test_changed_prefix(self):
        self.setup_plan();import json
        z=json.loads(self.prefix.read_text());z['samples'][0]['code']=(z['samples'][0]['code']+1)%64;write(self.prefix,z)
        with self.assertRaises(ValueError):export(self.case,self.initial,self.source,self.out,self.follow,self.prefix)
    def test_refuses_existing_output(self):
        self.setup_plan();self.out.mkdir()
        with self.assertRaises(FileExistsError):export(self.case,self.initial,self.source,self.out,self.follow,self.prefix)
    def test_refuses_output_inside_packet(self):
        self.setup_plan()
        with self.assertRaises(ValueError):export(self.case,self.initial,self.source,self.case/'result',self.follow,self.prefix)
if __name__=='__main__':unittest.main()
