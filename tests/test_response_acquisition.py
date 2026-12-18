import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from brush_certification import plan as certification
from brush_disagreement import hypotheses, sample_key
from comparative_brush import context
from fixture_edits import json_hash, rollback
from fixture_views import AXES, packet_digest
from response_acquisition import (POLICIES, PREFIX, WAVE, BUDGET, initial,
                                  extend, validate_history)
from selective_brush import CAP, search
from test_brush_disagreement import case, doc, reply
from test_comparative_brush import simple, stroke


class Planning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t = simple()
        cls.b = cls.t.copy()
        cls.b[26:39, 30:35, 30:33] = True
        cls.case = case(cls.root / 'case', cls.t, cls.b)
        cls.v, cls.i = hypotheses(cls.b, stroke())
        cls.r0 = initial(cls.case, list(AXES), cls.v, cls.i)
        cls.rays4 = cls.r0['rays']
        cls.z4 = reply(cls.t, cls.rays4)
        cls.frozen = extend(cls.case, list(AXES), 'frozen', cls.v, cls.i,
                            cls.rays4, cls.z4)
        cls.waves = {4: cls.r0}
        for n in (4, 8, 12):
            r = cls.waves[n]['rays']
            cls.waves[n+4] = extend(cls.case, list(AXES), 'sequential',
                                    cls.v, cls.i, r, reply(cls.t, r))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_initial_budget_and_old_prefix(self):
        old = certification(self.case, list(AXES), 'certify_no_ghost',
                            self.v, self.i)
        self.assertEqual(POLICIES, ('frozen', 'sequential'))
        self.assertEqual((PREFIX, WAVE, BUDGET), (4, 4, 16))
        self.assertEqual(len(self.rays4), 4)
        self.assertEqual(self.rays4, old['rays'][:4])
        self.assertEqual(self.r0['observed_count'], 0)
        self.assertEqual(self.r0['requested_count'], 4)
        self.assertEqual(self.r0['source_prefix_sha256'], json_hash([]))
        self.assertNotIn('certification_schedule', self.r0)

    def test_frozen_ranking_matches_previous(self):
        old = certification(self.case, list(AXES), 'certify_no_ghost',
                            self.v, self.i, self.rays4, self.z4)
        self.assertEqual(self.frozen['rays'], old['rays'])
        self.assertEqual(self.frozen['certification_schedule'],
                         old['certification_schedule'])
        self.assertEqual(self.frozen['observed_count'], 4)
        self.assertEqual(self.frozen['requested_count'], 12)

    def test_common_first_eight_rays(self):
        self.assertEqual(self.waves[8]['rays'], self.frozen['rays'][:8])
        self.assertEqual(self.waves[8]['certification_schedule'],
                         self.frozen['certification_schedule'][:4])
        self.assertEqual(self.waves[8]['source_prefix_sha256'],
                         json_hash(self.z4))

    def test_unique_waves_bounded_and_only_requested_rays(self):
        for n in (8, 12, 16):
            with self.subTest(n=n):
                q = self.waves[n]
                self.assertEqual(len(q['rays']), n)
                self.assertEqual(len(set(map(sample_key, q['rays']))), n)
                self.assertEqual(q['rays'][:n-4], self.waves[n-4]['rays'])
                self.assertEqual(q['requested_count'], 4)
                self.assertEqual(q['observed_count'], n-4)
                self.assertEqual(len(q['certification_schedule']), 4)
                self.assertTrue(q['estimated_only'])
                self.assertTrue(q['unknown_alternative'])
                for ray, rec in zip(q['rays'][n-4:], q['certification_schedule']):
                    self.assertEqual({k: rec[k] for k in ray}, ray)
                    self.assertNotIn('code', rec)
                    self.assertNotIn('code', ray)

    def test_each_wave_binds_exact_actual_prefix(self):
        for n in (8, 12, 16):
            source = reply(self.t, self.waves[n-4]['rays'])
            self.assertEqual(self.waves[n]['source_prefix_sha256'],
                             json_hash(source))

    def test_actual_evidence_only_enters_later_context(self):
        rays = self.waves[8]['rays']
        z = reply(self.t, rays)
        with patch('response_acquisition.context', wraps=context) as real:
            q = extend(self.case, list(AXES), 'sequential', self.v, self.i,
                       rays, z)
        self.assertEqual(q, self.waves[12])
        real.assert_called_once_with(self.case, doc(z))

    def test_repeated_later_wave_is_deterministic(self):
        p = self.waves[12]['rays']
        z = reply(self.t, p)
        q = extend(self.case, list(AXES), 'sequential', self.v, self.i, p, z)
        self.assertEqual(q, self.waves[16])

    def test_inputs_and_variants_remain_immutable(self):
        p = self.waves[8]['rays']
        z = reply(self.t, p)
        packet = packet_digest(self.case / 'packet')
        oldp, oldz = copy.deepcopy(p), copy.deepcopy(z)
        v = {k: a.copy() for k, a in self.v.items()}
        i = copy.deepcopy(self.i)
        extend(self.case, list(AXES), 'sequential', self.v, self.i, p, z)
        self.assertEqual(p, oldp)
        self.assertEqual(z, oldz)
        self.assertEqual(self.i, i)
        self.assertEqual(packet_digest(self.case / 'packet'), packet)
        for k, a in v.items():
            np.testing.assert_array_equal(self.v[k], a)

    def test_changed_real_reply_changes_source_receipt(self):
        p = self.waves[8]['rays']
        z = reply(self.t, p)
        modified = copy.deepcopy(z)
        modified[-1]['code'] = (modified[-1]['code']+1) % 65
        q = extend(self.case, list(AXES), 'sequential', self.v, self.i, p,
                   modified)
        self.assertEqual(q['source_prefix_sha256'], json_hash(modified))
        self.assertNotEqual(q['source_prefix_sha256'],
                            self.waves[12]['source_prefix_sha256'])

    def test_no_camera_initial(self):
        q = initial(self.case, [])
        self.assertEqual(q['rays'], [])
        self.assertEqual(q['status'], 'no_camera')
        self.assertEqual(q['requested_count'], 0)

    def test_available_camera_only_all_rounds(self):
        views = ['y-']
        q = initial(self.case, views, self.v, self.i)
        for n in (4, 8, 12):
            q = extend(self.case, views, 'sequential', self.v, self.i,
                       q['rays'], reply(self.t, q['rays']))
            self.assertEqual(len(q['rays']), n+4)
            self.assertTrue(all(r['camera'] == 'y-' for r in q['rays']))

    def test_frozen_replanning_forbidden(self):
        p = self.waves[8]['rays']
        with self.assertRaises(ValueError):
            extend(self.case, list(AXES), 'frozen', self.v, self.i, p,
                   reply(self.t, p))

    def test_no_extension_beyond_total_budget(self):
        p = self.waves[16]['rays']
        with self.assertRaises(ValueError):
            extend(self.case, list(AXES), 'sequential', self.v, self.i, p,
                   reply(self.t, p))

    def test_bad_history_size_and_quota(self):
        for n in (0, 1, 3, 5, 7, 9, 13, 16):
            with self.subTest(n=n), self.assertRaises(ValueError):
                p = self.waves[16]['rays'][:n]
                validate_history(p, reply(self.t, p), list(AXES))
        with self.assertRaises(ValueError):
            validate_history(self.rays4, self.z4[:-1], list(AXES))

    def test_bad_replies_duplicate_or_mismatched_coordinates(self):
        p = self.waves[8]['rays']
        z = reply(self.t, p)
        repeated = p[:-1] + p[:1]
        for badp, badz in [(repeated, reply(self.t, repeated)),
                           (p, z[:-1] + [dict(z[-1], code=65)]),
                           (p, z[:-1] + [dict(z[-1], code=True)]),
                           (p, z[:-2] + z[-2:][::-1]),
                           (p, z[:-1]+[dict(z[-1], predicted=True)])]:
            with self.subTest(badp=badp, badz=badz), self.assertRaises(ValueError):
                validate_history(badp, badz, list(AXES))

    def test_unavailable_ray_rejected(self):
        with self.assertRaises(ValueError):
            validate_history(self.rays4, self.z4, [])
        for views in (['x+', 'x+'], ['front']):
            with self.assertRaises(ValueError):
                initial(self.case, views)

    def test_altered_variant_rejected(self):
        v = {k: a.copy() for k, a in self.v.items()}
        v[next(iter(v))][0, 0, 0] ^= True
        with self.assertRaises(ValueError):
            initial(self.case, list(AXES), v, self.i)
        with self.assertRaises(ValueError):
            extend(self.case, list(AXES), 'sequential', v, self.i,
                   self.rays4, self.z4)

    def test_conflicting_sources_do_not_authorize_brush(self):
        q = case(self.root / 'conflict', self.t, self.b)
        mask = q / 'packet' / 'x+-mask.png'
        clay = q / 'packet' / 'x+-clay.png'
        m, c = np.array(Image.open(mask)), np.array(Image.open(clay))
        y, x = np.argwhere(m == 255)[0]
        m[y, x] = c[y, x] = 0
        Image.fromarray(m).save(mask)
        Image.fromarray(c).save(clay)
        p = initial(q, list(AXES))
        for n in (4, 8, 12):
            p = extend(q, list(AXES), 'sequential', prefix=p['rays'],
                       replies=reply(self.t, p['rays']))
            self.assertEqual(len(p['rays']), n+4)
            self.assertEqual(p['status'], 'conflicting_source_evidence_defer')
        b, e, s = context(q, doc(reply(self.t, p['rays'])))
        a, rec = search(b, e, s, 'split', CAP)
        self.assertTrue(e.conflicts)
        np.testing.assert_array_equal(a, b)
        self.assertIsNone(rec['journal'])


if __name__ == '__main__':
    unittest.main()
