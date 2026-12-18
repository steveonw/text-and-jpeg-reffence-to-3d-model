import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from action_acquisition import (POLICIES, SHORTLIST, CODE_CAP, SIM_CAP,
                                ACTION_WEIGHT, PREFIX, BUDGET, plan,
                                top_rays, possible_codes, simulate, action_value,
                                contact_maps)
from brush_certification import plan as prior_plan
from brush_disagreement import hypotheses, sample_key
from comparative_brush import context, load_case, stroke_mask
from fixture_views import AXES, N, packet_digest
from selective_brush import search, CAP
from test_brush_disagreement import case, doc, reply
from test_comparative_brush import simple, stroke


class Priorities(unittest.TestCase):
    def test_top_rays_stable(self):
        s = np.full((N, N), -np.inf)
        s[1, 3] = s[2, 1] = 2
        self.assertEqual(top_rays({'z-': s, 'z+': s}, 3),
                         [('z-', 3, 1, 2.), ('z-', 1, 2, 2.), ('z+', 3, 1, 2.)])

    def test_top_rays_empty(self):
        self.assertEqual(top_rays({}, 3), [])
        self.assertEqual(top_rays({'x+': np.full((N, N), -np.inf)}, 3), [])

    def test_codes_duplicate_mass_and_cap(self):
        codes = np.array([[[10]], [[11]], [[10]], [[12]], [[0]]])
        weights = np.array([[[.2]], [[.3]], [[.2]], [[.3]], [[0.]]])
        self.assertEqual(possible_codes(codes, weights, 'x+', 0, 0),
                         [(10, .4), (11, .3)])

    def test_action_value_is_signed_discount_minus_loss(self):
        r = np.array([1., .25])
        a = np.array([.5, 1.])
        self.assertEqual(action_value((np.array([1]), np.array([0]), 1, 0, 0), r, a), -.25)

    def test_contacts_are_priorities_not_authority(self):
        t = simple()
        with tempfile.TemporaryDirectory() as d:
            p = case(Path(d) / 'case', t, t)
            b, e, s = context(p, doc())
            rw, aw, diag = contact_maps(b, e, s, b)
            self.assertEqual(diag['authority'], 0)
            self.assertEqual(diag['blocked'], 0)
            self.assertGreater(diag['contact'], 0)
            self.assertTrue(np.all(rw == 1))
            self.assertTrue(np.all(aw[~stroke_mask(s)] == 1))
            self.assertEqual(int((aw > rw).sum()), diag['contact'])


class Planning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t = simple()
        cls.b = cls.t.copy()
        cls.b[26:39, 30:35, 30:33] = True
        cls.case = case(cls.root / 'case', cls.t, cls.b)
        cls.variants, cls.info = hypotheses(cls.b, stroke())
        cls.initial = {m: plan(cls.case, list(AXES), m, cls.variants, cls.info)
                       for m in POLICIES}
        cls.prefix = cls.initial[POLICIES[0]]['rays'][:PREFIX]
        cls.replies = reply(cls.t, cls.prefix)
        cls.follow = {m: plan(cls.case, list(AXES), m, cls.variants, cls.info,
                               cls.prefix, cls.replies) for m in POLICIES}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_shared_initial(self):
        self.assertEqual(self.initial[POLICIES[0]], prior_plan(
            self.case, list(AXES), POLICIES[0], self.variants, self.info))
        for m in POLICIES:
            self.assertEqual(self.initial[m]['rays'], self.initial[POLICIES[0]]['rays'])

    def test_baseline_follow_unchanged(self):
        self.assertEqual(self.follow[POLICIES[0]], prior_plan(
            self.case, list(AXES), POLICIES[0], self.variants, self.info,
            self.prefix, self.replies))

    def test_complete_matched_budget(self):
        for m in POLICIES:
            r = self.follow[m]['rays']
            self.assertEqual(r[:PREFIX], self.prefix)
            self.assertEqual(len(r), BUDGET)
            self.assertEqual(len(set(map(sample_key, r))), BUDGET)

    def test_only_available_cameras(self):
        for m in POLICIES:
            r = plan(self.case, ['y-'], m)
            self.assertTrue(all(x['camera'] == 'y-' for x in r['rays']))

    def test_no_cameras(self):
        for m in POLICIES:
            r = plan(self.case, [], m)
            self.assertEqual(r['rays'], [])
            self.assertEqual(r['status'], 'no_camera')

    def test_action_repeated_deterministic(self):
        self.assertEqual(self.follow['action'], plan(
            self.case, list(AXES), 'action', self.variants, self.info,
            self.prefix, self.replies))

    def test_action_bounded(self):
        q = self.follow['action']
        self.assertLessEqual(q['simulation_calls'], SHORTLIST * CODE_CAP * (BUDGET - PREFIX))
        self.assertLessEqual(q['simulation_gate_checks'], q['simulation_calls'] * SIM_CAP)
        self.assertEqual(len(q['action_schedule']), BUDGET - PREFIX)
        self.assertTrue(q['hypothetical_only'])
        self.assertTrue(q['unknown_alternative'])
        for slot, ray in zip(q['action_schedule'], q['rays'][PREFIX:]):
            ch = slot['shortlist']
            self.assertLessEqual(len(ch), SHORTLIST)
            self.assertEqual(slot['selected'], max(range(len(ch)), key=lambda i: ch[i]['rank_score']))
            pick = ch[slot['selected']]
            self.assertEqual({k: pick[k] for k in ray}, ray)
            self.assertNotIn('code', ray)
            for c in ch:
                codes = [r['code'] for r in c['simulations']]
                self.assertEqual(len(set(codes)), len(codes))
                self.assertLessEqual(len(codes), CODE_CAP)
                self.assertLessEqual(sum(r['mass'] for r in c['simulations']), 1.000001)

    def test_contact_no_simulation(self):
        q = self.follow['contact']
        self.assertEqual(q['simulation_calls'], 0)
        self.assertEqual(q['simulation_gate_checks'], 0)
        self.assertTrue(all(len(s['shortlist']) == 1 and not s['shortlist'][0]['simulations']
                            for s in q['action_schedule']))

    def test_prefix_and_inputs_unchanged(self):
        before = packet_digest(self.case / 'packet')
        pre, rep = copy.deepcopy(self.prefix), copy.deepcopy(self.replies)
        _, b, obs, s = load_case(self.case)
        _, e, _ = context(self.case, doc(rep))
        current, _ = search(b, e, s, 'split', CAP)
        saved = (b.copy(), current.copy(), e.free.copy(), e.occupied.copy())
        hyp = dict(**self.follow['action']['rays'][PREFIX], code=0)
        simulate(b, e.axis, obs, s, doc(rep), current, hyp)
        np.testing.assert_array_equal(saved[0], b)
        np.testing.assert_array_equal(saved[1], current)
        np.testing.assert_array_equal(saved[2], e.free)
        np.testing.assert_array_equal(saved[3], e.occupied)
        self.assertEqual(pre, self.prefix)
        self.assertEqual(rep, self.replies)
        self.assertEqual(packet_digest(self.case / 'packet'), before)

    def test_bad_prefix_rejected(self):
        for m in POLICIES:
            for p, z in [(self.prefix[:3], self.replies[:3]),
                         (self.prefix[:1] * 4, self.replies[:1] * 4),
                         (self.prefix, [dict(self.replies[0], code=65)] + self.replies[1:]),
                         (self.prefix, [dict(self.replies[0], pixel_xy=[0, 0])] + self.replies[1:])]:
                with self.assertRaises(ValueError):
                    plan(self.case, list(AXES), m, self.variants, self.info, p, z)

    def test_changed_variant_rejected(self):
        v = {k: a.copy() for k, a in self.variants.items()}
        v[next(iter(v))][0, 0, 0] ^= True
        for m in ('contact', 'action'):
            with self.assertRaises(ValueError):
                plan(self.case, list(AXES), m, v, self.info, self.prefix, self.replies)

    def test_conflict_fallback_no_simulation(self):
        q = case(self.root / 'conflict', self.t, self.b)
        mask = q / 'packet' / 'x+-mask.png'
        clay = q / 'packet' / 'x+-clay.png'
        m, c = np.array(Image.open(mask)), np.array(Image.open(clay))
        y, x = np.argwhere(m == 255)[0]
        m[y, x] = c[y, x] = 0
        Image.fromarray(m).save(mask)
        Image.fromarray(c).save(clay)
        initial = plan(q, list(AXES), POLICIES[0])
        pref = initial['rays'][:PREFIX]
        z = reply(self.t, pref)
        base = plan(q, list(AXES), POLICIES[0], prefix=pref, replies=z)
        for m in ('contact', 'action'):
            r = plan(q, list(AXES), m, prefix=pref, replies=z)
            self.assertEqual(r['rays'], base['rays'])
            self.assertEqual(r['simulation_calls'], 0)
            self.assertEqual(r['action_model'], 'conflict_fallback_no_simulation')


if __name__ == '__main__':
    unittest.main()
