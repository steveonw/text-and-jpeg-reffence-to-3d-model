import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from action_acquisition_cli import start, follow, export, read, read_source
from comparative_brush import context
from fixture_views import AXES, write, packet_digest
from fixture_edits import json_hash, rollback
from selective_brush import search, CAP
from test_brush_disagreement import case, doc, reply
from test_comparative_brush import simple


class CLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t = simple()
        cls.b = cls.t.copy()
        cls.b[26:39, 30:35, 30:33] = True
        cls.case = case(cls.root / 'case', cls.t, cls.b)
        cls.initial = cls.root / 'initial.json'
        cls.prefix = cls.root / 'prefix.json'
        cls.follow = cls.root / 'follow.json'
        cls.source = cls.root / 'source.json'
        cls.i = start(cls.case, 'action', list(AXES), cls.initial)
        write(cls.prefix, doc(reply(cls.t, cls.i['rays'][:4])))
        cls.f = follow(cls.case, cls.initial, cls.prefix, cls.follow)
        write(cls.source, doc(reply(cls.t, cls.f['rays'])))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(dir=self.root))
        self.out = self.folder / 'out'

    def run_export(self, initial=None, source=None, followup=None, prefix=None):
        return export(self.case, initial or self.initial, source or self.source, self.out,
                      followup or self.follow, prefix or self.prefix)

    def test_export_matches_real_evidence_only(self):
        original = packet_digest(self.case / 'packet')
        rec = self.run_export()
        b, e, s = context(self.case, read(self.source))
        expected, direct = search(b, e, s, 'split', CAP)
        a = np.load(self.out / 'verified.npy')
        np.testing.assert_array_equal(a, expected)
        self.assertEqual(rec, direct)
        self.assertEqual(rec['cap'], CAP)
        self.assertEqual(rec['policy'], 'split')
        self.assertEqual(read(self.out / 'review.json')['source_sha256'], json_hash(read(self.source)))
        self.assertFalse(np.any((b == self.t) & (a != self.t)))
        if rec['journal'] is not None:
            np.testing.assert_array_equal(rollback(a, rec['journal']), b)
        self.assertEqual(packet_digest(self.case / 'packet'), original)
        np.testing.assert_array_equal(np.load(self.case / 'packet/candidate.npy'), b)
        self.assertTrue((self.out / 'selective_layers.npz').exists())

    def test_requires_followup_for_full_source(self):
        with self.assertRaises(ValueError):
            export(self.case, self.initial, self.source, self.out)

    def test_mask_only_and_actual_prefix(self):
        for n, src in [('empty', doc()), ('prefix', read(self.prefix))]:
            source = self.folder / (n + '.json')
            out = self.folder / n
            write(source, src)
            rec = export(self.case, self.initial, source, out)
            b, e, s = context(self.case, src)
            expected, direct = search(b, e, s, 'split', CAP)
            self.assertEqual(rec, direct)
            np.testing.assert_array_equal(np.load(out / 'verified.npy'), expected)

    def test_rejects_changed_source_coordinates(self):
        z = read(self.source)
        z['samples'][-1]['pixel_xy'][0] = (z['samples'][-1]['pixel_xy'][0]+1)%64
        path = self.folder/'source.json'
        write(path, z)
        with self.assertRaises(ValueError):
            self.run_export(source=path)

    def test_rejects_changed_prefix(self):
        z = read(self.prefix)
        z['samples'][0]['code'] = (z['samples'][0]['code']+1)%64
        path = self.folder/'prefix.json'
        write(path, z)
        with self.assertRaises(ValueError):
            self.run_export(prefix=path)

    def test_rejects_changed_initial_plan(self):
        z = copy.deepcopy(self.i)
        z['rays'][0]['pixel_xy'][0] = (z['rays'][0]['pixel_xy'][0]+1)%64
        path = self.folder/'initial.json'
        write(path, z)
        with self.assertRaises(ValueError):
            self.run_export(initial=path)

    def test_rejects_changed_hypothetical_rank(self):
        z = copy.deepcopy(self.f)
        z['action_schedule'][0]['shortlist'][0]['rank_score'] += 1
        path = self.folder/'follow.json'
        write(path, z)
        with self.assertRaises(ValueError):
            self.run_export(followup=path)

    def test_rejects_non_actual_source_schema(self):
        z = dict(read(self.source), hypothetical_only=True)
        path = self.folder/'source.json'
        write(path, z)
        with self.assertRaises(ValueError):
            read_source(path)
        z = read(self.source)
        z['samples'][0]['code'] = True
        write(path, z)
        with self.assertRaises(ValueError):
            read_source(path)

    def test_refuses_existing_output(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_export()

    def test_refuses_output_inside_input(self):
        with self.assertRaises(ValueError):
            start(self.case, 'contact', list(AXES), self.case / 'oops.json')
        with self.assertRaises(ValueError):
            follow(self.case, self.initial, self.prefix, self.case / 'oops.json')
        with self.assertRaises(ValueError):
            export(self.case, self.initial, self.prefix, self.case / 'oops')
        self.assertEqual({p.name for p in self.case.iterdir()}, {'packet', 'stroke.json'})

    def test_refuses_overwriting_existing_plans(self):
        b = self.initial.read_bytes()
        with self.assertRaises(FileExistsError):
            start(self.case, 'action', list(AXES), self.initial)
        self.assertEqual(self.initial.read_bytes(), b)


if __name__ == '__main__':
    unittest.main()
