"""Step 09A.0. No model, renderer, kit images or network required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'kit'))
from r2_depth import fit_samples, front_support


def direct(u, v, depth, flags, shape, radius):
    """Independent, slow enumeration of all contributors to each output pixel."""
    z = np.full(shape, -np.inf, 'f4')
    use = np.zeros(shape, bool)
    ties = np.zeros(shape, bool)
    for i, j in np.ndindex(shape):
        inside = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
        local = inside & (abs(u-j) <= radius) & (abs(v-i) <= radius)
        if local.any():
            z[i, j] = max(depth[local])
            top = flags[local & (depth == z[i, j])]
            use[i, j] = top.all()
            ties[i, j] = top.any() and not top.all()
    return z, use, ties


class DepthSupport(unittest.TestCase):
    def test_nearest_wins_independently_of_index(self):
        mask = np.ones((11, 11), bool)
        u, v = np.array([4, 6]), np.array([5, 5])
        d = np.array([.8, .3], 'f4')
        flags = np.array([True, False])
        audit = {}
        new = fit_samples(mask, u, v, d, flags, 1, audit=audit)
        old = fit_samples(mask, u, v, d, flags, 1, 'legacy')
        np.testing.assert_array_equal(new[0], old[0])
        self.assertEqual(new[0][5, 5], d[0])
        self.assertTrue(new[2][5, 5])
        self.assertFalse(old[2][5, 5])
        self.assertEqual(audit, dict(order_checks=2, core=15, wrong_owner=3,
                                     legacy=6, paired=9, disputed=0, removed=0, added=3))

    def test_farther_witness_cannot_authorize_a_nearer_point(self):
        z, use, ties = front_support([4, 6], [5, 5], [-.3, -.7], [False, True], (11, 11), 1)
        self.assertEqual(z[5, 5], np.float32(-.3))
        self.assertFalse(use[5, 5] or ties[5, 5])

    def test_dispute_before_and_after_spreading(self):
        for x, radius in (([1, 1], 0), ([0, 2], 1)):
            z, use, ties = front_support(x, [1, 1], [0, 0], [True, False], (3, 3), radius)
            self.assertTrue(ties[1, 1])
            self.assertEqual(z[1, 1], 0)
            self.assertFalse(use[1, 1])

    def test_agreement_at_front_and_hidden_disagreements(self):
        for agree in (True, False):
            z, use, ties = front_support([1]*4, [1]*4, [3, 3, 1, 1],
                                         [agree, agree, True, False], (3, 3), 0)
            self.assertEqual(z[1, 1], 3)
            self.assertEqual(use[1, 1], agree)
            self.assertFalse(ties.any())

    def test_outside_centers_and_empty_footprints(self):
        for x in (np.array([], dtype=int), np.array([-1, 4])):
            z, use, ties = front_support(x, x*0, x*0., x == x, (3, 4), 2)
            self.assertTrue(np.isneginf(z).all())
            self.assertFalse(use.any() or ties.any())

    def test_three_pixel_border_and_empty_mask(self):
        for val in (True, False):
            mask = np.full((8, 9), val)
            z, core, trust = fit_samples(mask, [4], [4], [1.], [True], 5)
            self.assertTrue((z == 1).all())
            self.assertEqual(core.sum(), 6 if val else 0)
            np.testing.assert_array_equal(core, trust)

    def test_order_and_duplicate_invariance_against_direct_enumeration(self):
        rng = np.random.default_rng(901)
        for n in range(48):
            size, r = (7, 9), n % 4
            u, v = rng.integers(-2, 11, (2, 75))
            d = rng.integers(-4, 5, len(u)).astype('f4')
            flags = rng.random(len(u)) > .5
            ref = direct(u, v, d, flags, size, r)
            for ix in (np.arange(len(u)), rng.permutation(len(u)), np.repeat(np.arange(len(u)), 2)):
                got = front_support(u[ix], v[ix], d[ix], flags[ix], size, r)
                for a, b in zip(got, ref, strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_default_avoids_legacy(self):
        with patch('r2_depth.legacy_support', side_effect=AssertionError('unnecessary legacy pass')):
            fit_samples(np.ones((8, 8), bool), [4], [4], [1.], [True], 1)

    def test_invalid_input(self):
        for x, d, r in (([1], [np.nan], 1), ([1], [np.inf], 1), ([1, 2], [1], 1),
                        ([1.2], [1], 1), ([1], [1], -1)):
            with self.assertRaises(ValueError):
                front_support(x, [0], d, [False], (4, 4), r)
        with self.assertRaises(ValueError):
            fit_samples(np.ones((8, 8), bool), [4], [4], [1.], [True], 1, 'misspelled')
