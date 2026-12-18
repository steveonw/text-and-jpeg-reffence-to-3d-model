import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from comparative_brush import context
from fixture_edits import json_hash, rollback
from fixture_views import AXES, write, packet_digest
from response_acquisition_cli import (start, follow, export, read, read_source,
                                      check_chain)
from selective_brush import CAP, search
from test_brush_disagreement import case, doc, reply
from test_comparative_brush import simple


def last_request(chain):
    return chain['stages'][-1]['request']


def write_history(case_path, truth, root, policy):
    p = root / f'{policy}-4.json'
    chain = start(case_path, policy, list(AXES), p)
    paths, sources = {4: p}, {}
    while True:
        rays = last_request(chain)['rays']
        n = len(rays)
        z = doc(reply(truth, rays))
        s = root / f'{policy}-source-{n}.json'
        write(s, z)
        sources[n] = s
        if n == 16:
            return paths, sources, chain
        out = root / f"{policy}-{16 if policy == 'frozen' else n+4}.json"
        chain = follow(case_path, p, s, out)
        p = out
        paths[len(last_request(chain)['rays'])] = p


class CLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t = simple()
        cls.b = cls.t.copy()
        cls.b[26:39, 30:35, 30:33] = True
        cls.case = case(cls.root / 'case', cls.t, cls.b)
        cls.history, cls.sources, cls.chain = write_history(
            cls.case, cls.t, cls.root, 'sequential')
        cls.fhistory, cls.fsources, cls.fchain = write_history(
            cls.case, cls.t, cls.root, 'frozen')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(dir=self.root))
        self.out = self.folder / 'out'

    def run_export(self, chain=None, source=None):
        return export(self.case, chain or self.history[16],
                      source or self.sources[16], self.out)

    def bad_chain(self, mutate):
        path = self.folder / 'changed.json'
        q = copy.deepcopy(self.chain)
        mutate(q)
        write(path, q)
        with self.assertRaises(ValueError):
            self.run_export(chain=path)
        self.assertFalse(self.out.exists())

    def assert_direct(self, folder, source, rec):
        b, e, s = context(self.case, read(source))
        expected, direct = search(b, e, s, 'split', CAP)
        verified = np.load(folder / 'verified.npy')
        np.testing.assert_array_equal(verified, expected)
        self.assertEqual(rec, direct)
        self.assertEqual(rec['cap'], CAP)
        self.assertEqual(rec['policy'], 'split')
        self.assertFalse(np.any((b == self.t) & (verified != self.t)))
        if rec['journal'] is not None:
            np.testing.assert_array_equal(rollback(verified, rec['journal']), b)

    def test_validate_all_stages_and_hash_links(self):
        check_chain(self.case, self.chain)
        check_chain(self.case, self.fchain)
        self.assertEqual(len(self.chain['stages']), 4)
        self.assertEqual(len(self.fchain['stages']), 2)
        q = self.chain
        for index, n in enumerate((4, 8, 12, 16)):
            stage = q['stages'][index]
            self.assertEqual(len(stage['request']['rays']), n)
            self.assertEqual(len(stage['prefix_source']['samples']), n-4)
            self.assertEqual(stage['request_sha256'], json_hash(stage['request']))
            self.assertEqual(stage['prefix_sha256'], json_hash(stage['prefix_source']))
            prefix = dict(q, stages=q['stages'][:index])
            self.assertEqual(stage['parent_sha256'],
                             json_hash(prefix) if index else None)
        self.assertEqual(last_request(self.chain)['rays'][:8],
                         last_request(self.fchain)['rays'][:8])

    def test_export_matches_real_evidence_only_and_rollback(self):
        original = packet_digest(self.case / 'packet')
        rec = self.run_export()
        self.assert_direct(self.out, self.sources[16], rec)
        manifest = read(self.out / 'review.json')
        self.assertEqual(manifest['chain_sha256'], json_hash(self.chain))
        self.assertEqual(manifest['request_sha256'],
                         self.chain['stages'][-1]['request_sha256'])
        self.assertEqual(manifest['source_sha256'], json_hash(read(self.sources[16])))
        self.assertEqual(manifest['measured_rays'], 16)
        self.assertEqual(packet_digest(self.case / 'packet'), original)
        np.testing.assert_array_equal(np.load(self.case / 'packet/candidate.npy'), self.b)
        self.assertTrue((self.out / 'selective_layers.npz').exists())
        layers = np.load(self.out / 'selective_layers.npz')
        a = np.load(self.out / 'verified.npy')
        np.testing.assert_array_equal(layers['remove_committed'], self.b & ~a)
        np.testing.assert_array_equal(layers['add_committed'], ~self.b & a)

    def test_match_mask_and_shared_prefix(self):
        for n, src in [(0, doc()), (4, read(self.sources[4]))]:
            s = self.folder / f'source-{n}.json'
            write(s, src)
            out = self.folder / f'out-{n}'
            rec = export(self.case, self.history[4], s, out)
            self.assert_direct(out, s, rec)

    def test_frozen_can_review_checkpoint_without_replanning(self):
        z = read(self.fsources[16])
        for n in (8, 12):
            source = self.folder / f'source-{n}.json'
            write(source, doc(z['samples'][:n]))
            out = self.folder / f'out-{n}'
            rec = export(self.case, self.fhistory[16], source, out)
            self.assert_direct(out, source, rec)

    def test_rejects_disordered_stage(self):
        def swap(q):
            q['stages'][1], q['stages'][2] = q['stages'][2], q['stages'][1]
        self.bad_chain(swap)

    def test_rejects_missing_stage(self):
        self.bad_chain(lambda q: q['stages'].pop(1))

    def test_rejects_injected_stage(self):
        self.bad_chain(lambda q: q['stages'].append(copy.deepcopy(q['stages'][-1])))

    def test_rejects_parent_receipt_change(self):
        self.bad_chain(lambda q: q['stages'][1].update(parent_sha256='0' * 64))

    def test_rejects_tampered_initial_even_with_updated_request_hash(self):
        def change(q):
            stage = q['stages'][0]
            stage['request']['rays'][0]['pixel_xy'][0] ^= 1
            stage['request_sha256'] = json_hash(stage['request'])
        self.bad_chain(change)

    def test_rejects_tampered_prediction_even_with_updated_request_hash(self):
        def change(q):
            stage = q['stages'][-1]
            stage['request']['certification_schedule'][0]['estimated_priority'] += 1
            stage['request_sha256'] = json_hash(stage['request'])
        self.bad_chain(change)

    def test_rejects_edited_earlier_receipt_even_with_updated_source_hash(self):
        def change(q):
            stage = q['stages'][2]
            first = stage['prefix_source']['samples'][0]
            first['code'] = (first['code'] + 1) % 65
            stage['prefix_sha256'] = json_hash(stage['prefix_source'])
        self.bad_chain(change)

    def test_rejects_changed_policy(self):
        self.bad_chain(lambda q: q.update(policy='frozen'))

    def test_rejects_changed_availability(self):
        self.bad_chain(lambda q: q.update(available=['x+']))

    def test_rejects_changed_final_source_prefix(self):
        z = read(self.sources[16])
        z['samples'][0]['code'] = (z['samples'][0]['code'] + 1) % 65
        p = self.folder / 'source.json'
        write(p, z)
        with self.assertRaises(ValueError):
            self.run_export(source=p)

    def test_rejects_duplicate_or_out_of_order_source(self):
        z = read(self.sources[16])
        for samples in (z['samples'][:-1] + z['samples'][:1],
                        z['samples'][:-2] + z['samples'][-2:][::-1]):
            p = self.folder / 'source.json'
            write(p, doc(samples))
            with self.assertRaises(ValueError):
                self.run_export(source=p)

    def test_review_rejects_unrequested_full_source(self):
        with self.assertRaises(ValueError):
            self.run_export(chain=self.history[4])
        with self.assertRaises(ValueError):
            self.run_export(chain=self.history[12])

    def test_follow_requires_complete_cumulative_source(self):
        with self.assertRaises(ValueError):
            follow(self.case, self.history[8], self.sources[4],
                   self.folder / 'next.json')

    def test_follow_rejects_changed_earlier_real_values(self):
        z = read(self.sources[8])
        z['samples'][0]['code'] = (z['samples'][0]['code'] + 1) % 65
        p = self.folder / 'source.json'
        write(p, z)
        with self.assertRaises(ValueError):
            follow(self.case, self.history[8], p, self.folder / 'next.json')

    def test_follow_refuses_round_after_budget(self):
        for chain, source in ((self.history[16], self.sources[16]),
                              (self.fhistory[16], self.fsources[16])):
            with self.assertRaises(ValueError):
                follow(self.case, chain, source, self.folder / 'next.json')

    def test_non_actual_or_bad_source_schema(self):
        z = read(self.sources[16])
        forms = [dict(z, hypothetical_only=True),
                 dict(z, version=True),
                 doc([dict(z['samples'][0], code=True)]),
                 doc([dict(z['samples'][0], prediction_only=True)])]
        for bad in forms:
            p = self.folder / 'bad-source.json'
            write(p, bad)
            with self.assertRaises(ValueError):
                read_source(p)

    def test_no_camera_mask_only(self):
        chain = self.folder / 'empty.json'
        z = start(self.case, 'sequential', [], chain)
        self.assertEqual(last_request(z)['rays'], [])
        s = self.folder / 'source.json'
        write(s, doc())
        self.assert_direct(self.out, s, export(self.case, chain, s, self.out))
        with self.assertRaises(ValueError):
            follow(self.case, chain, s, self.folder / 'next.json')

    def test_unchanged_intentional_control(self):
        p = case(self.folder / 'control', self.b, self.b)
        history, sources, _ = write_history(p, self.b, self.folder, 'sequential')
        r = export(p, history[16], sources[16], self.out)
        self.assertEqual(r['committed_cells'], 0)
        self.assertIsNone(r['journal'])
        np.testing.assert_array_equal(np.load(self.out / 'verified.npy'), self.b)

    def test_refuses_output_inside_candidate_packet(self):
        with self.assertRaises(ValueError):
            start(self.case, 'sequential', list(AXES), self.case / 'oops.json')
        with self.assertRaises(ValueError):
            follow(self.case, self.history[4], self.sources[4],
                   self.case / 'oops.json')
        with self.assertRaises(ValueError):
            export(self.case, self.history[4], self.sources[4],
                   self.case / 'oops')
        self.assertEqual({p.name for p in self.case.iterdir()}, {'packet', 'stroke.json'})

    def test_refuses_existing_plans_and_output(self):
        before = self.history[4].read_bytes()
        with self.assertRaises(FileExistsError):
            start(self.case, 'sequential', list(AXES), self.history[4])
        self.assertEqual(self.history[4].read_bytes(), before)
        before = self.history[8].read_bytes()
        with self.assertRaises(FileExistsError):
            follow(self.case, self.history[4], self.sources[4], self.history[8])
        self.assertEqual(self.history[8].read_bytes(), before)
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_export()


if __name__ == '__main__':
    unittest.main()
