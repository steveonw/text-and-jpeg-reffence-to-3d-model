import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import json
import unittest
import numpy as np

from controlled_skinning import (
    skeleton, axis_angle, bind_transforms, transforms, skin, audit_weights,
)


def identity(n):
    return np.repeat(np.eye(3)[None], n, axis=0)


class ControlledSkinning(unittest.TestCase):
    def setUp(self):
        # Artificial branched tree, no fitted model or human measurements.
        self.joints = np.array([[.5, -.7, .2], [1.2, -.7, .2],
                                [2.8, -.7, .2], [.5, 1.1, .2]])
        self.parents = np.array([-1, 0, 1, 0], dtype=int)

    def test_neutral_exact(self):
        v = np.array([[.5, -.7, .2], [2.4, -.4, .5], [-1.1, 1.1, .2],
                      [3.3, -7.8, 9.1]])
        w = np.array([[1., 0., 0., 0.], [0., .2, .8, 0.],
                      [0., 0., 0., 1.], [.1, .2, .3, .4]])
        m, pos = transforms(self.joints, self.parents, identity(4))
        np.testing.assert_array_equal(m, np.repeat(np.eye(4)[None], 4, axis=0))
        np.testing.assert_array_equal(pos, self.joints)
        np.testing.assert_array_equal(skin(v, w, m), v)

    def test_bind_inverse(self):
        b, inv = bind_transforms(self.joints, self.parents)
        np.testing.assert_array_equal(b[:, :3, 3], self.joints)
        np.testing.assert_array_equal(inv[:, :3, 3], -self.joints)
        np.testing.assert_array_equal(b @ inv, np.repeat(np.eye(4)[None], 4, axis=0))
        for i in range(1, len(b)):
            offset = np.eye(4)
            offset[:3, 3] = self.joints[i]-self.joints[self.parents[i]]
            np.testing.assert_allclose(b[self.parents[i]] @ offset, b[i])

    def test_axis_angle_right_handed_and_scaled(self):
        r = axis_angle([0, 0, 2], np.pi/2)
        np.testing.assert_allclose(r @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r), 1.)
        np.testing.assert_allclose(axis_angle([0, 0, 1e-300], np.pi/2), r)
        np.testing.assert_allclose(axis_angle([0, 0, 1e300], np.pi/2), r)

    def test_rigid_point_and_pivot(self):
        j = np.array([[5., -2., 1.]])
        p = [-1]
        r = axis_angle([0, 0, 1], np.pi/2)[None]
        m, pos = transforms(j, p, r)
        np.testing.assert_allclose(pos, j)
        v = np.array([[6., -2., 1.], [5., -2., 1.], [5., -1., 1.]])
        out = skin(v, np.ones((3, 1)), m)
        np.testing.assert_allclose(out, [[5., -1., 1.], [5., -2., 1.], [4., -2., 1.]], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(out-j, axis=1), np.linalg.norm(v-j, axis=1))

    def test_child_inherits_parent_and_its_local_axes(self):
        j = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
        p = [-1, 0, 1]
        r = identity(3)
        r[0] = axis_angle([0, 0, 1], np.pi/2)
        r[1] = axis_angle([0, 1, 0], np.pi/2)
        m, pos = transforms(j, p, r)
        # Child's local y-axis rotates with parent rather than remaining global.
        np.testing.assert_allclose(pos, [[0, 0, 0], [0, 1, 0], [0, 1, -1]], atol=1e-12)
        out = skin([[3, 0, 0]], [[0, 0, 1]], m)
        np.testing.assert_allclose(out, [[0, 1, -2]], atol=1e-12)
        np.testing.assert_allclose(m[2, :3, :3], r[0] @ r[1])

    def test_root_translation_with_no_rotation(self):
        t = np.array([2., -6., 3.])
        v = np.array([[.5, -.7, .2], [2.4, -.4, .5], [-1.1, 1.1, .2]])
        w = np.array([[1., 0, 0, 0], [.2, 0, .8, 0], [.25, .25, .25, .25]])
        m, pos = transforms(self.joints, self.parents, identity(4), t)
        np.testing.assert_allclose(pos, self.joints+t, atol=1e-12)
        np.testing.assert_allclose(m[:, :3, 3], np.repeat(t[None], 4, axis=0))
        np.testing.assert_allclose(skin(v, w, m), v+t, atol=1e-12)

    def test_root_translation_not_rotated(self):
        r = identity(4)
        r[0] = axis_angle([1, 0, 0], .9)
        t = np.array([-2, 3, 4.])
        m0, p0 = transforms(self.joints, self.parents, r)
        m1, p1 = transforms(self.joints, self.parents, r, t)
        np.testing.assert_allclose(p1, p0+t)
        np.testing.assert_allclose(m1[:, :3, 3], m0[:, :3, 3]+t)
        np.testing.assert_allclose(m1[:, :3, :3], m0[:, :3, :3])

    def test_opposite_bends_and_untouched_branch(self):
        j = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [0., 1., 0.]])
        p = self.parents
        v = np.array([[0., 0., 0.], [1., 0., 0.], [1.5, 0., 0.],
                      [2.5, 0., 0.], [0., 1.8, .7], [-.7, .3, .9]])
        w = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [.25, .75, 0, 0],
                      [0, 0, 1, 0], [0, 0, 0, 1], [.4, 0, 0, .6]])
        results = []
        for angle in (np.pi/3, -np.pi/3):
            r = identity(4)
            r[1] = axis_angle([0, 0, 1], angle)
            m, pos = transforms(j, p, r)
            moved = skin(v, w, m)
            np.testing.assert_array_equal(moved[[0, 1, 4, 5]], v[[0, 1, 4, 5]])
            np.testing.assert_array_equal(pos[[0, 1, 3]], j[[0, 1, 3]])
            np.testing.assert_allclose(moved[2], [.25*1.5+.75*(1+.5*np.cos(angle)),
                                                   .75*.5*np.sin(angle), 0], atol=1e-12)
            results.append(moved)
        np.testing.assert_allclose(results[0][:, 0], results[1][:, 0])
        np.testing.assert_allclose(results[0][2:4, 1], -results[1][2:4, 1])
        self.assertGreater(results[0][3, 1], 0)
        self.assertLess(results[1][3, 1], 0)

    def test_weight_audit_valid_coverage(self):
        w = [[1, 0, 0], [.5, .5, 0], [.25, .75, 0]]
        a = audit_weights(w)
        self.assertTrue(a['valid'])
        self.assertEqual(a['invalid_rows'], 0)
        self.assertEqual(a['per_joint_influences'], [3, 2, 0])
        self.assertEqual(a['unused_joint_indices'], [2])
        self.assertEqual(a['min_influences'], 1)
        self.assertEqual(a['max_influences'], 2)
        self.assertEqual(a['max_row_sum_error'], 0)
        json.dumps(a, allow_nan=False)

    def test_weight_audit_invalid_rows_and_skin_rejection(self):
        w = np.array([[1, 0], [0, 0], [-.1, 1.1], [.6, .6], [np.nan, 1], [np.inf, 0]])
        a = audit_weights(w)
        self.assertFalse(a['valid'])
        self.assertEqual(a['invalid_row_indices'], [1, 2, 3, 4, 5])
        self.assertEqual(a['zero_row_indices'], [1])
        self.assertEqual(a['negative_row_indices'], [2])
        self.assertEqual(a['nonfinite_row_indices'], [4, 5])
        self.assertEqual(a['unnormalized_row_indices'], [1, 3, 4, 5])
        self.assertIsNone(a['max_row_sum_error'])
        json.dumps(a, allow_nan=False)
        m = np.repeat(np.eye(4)[None], 2, axis=0)
        for row in w[1:]:
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, 'weights'):
                    skin([[0, 0, 0]], row[None], m)

    def test_malformed_skeleton(self):
        for j, p in [
            ([], []), (self.joints[:, :2], self.parents), (self.joints*np.nan, self.parents),
            (self.joints, self.parents.astype(float)), (self.joints, [-1, 0, 0]),
            (self.joints, [-1, -1, 1, 0]), (self.joints, [0, 0, 1, 0]),
            (self.joints, [-1, 1, 1, 0]), (self.joints, [-1, 2, 1, 0]),
            (self.joints, [-1, -2, 1, 0]), (self.joints, [-1, 0, 1, 4]),
        ]:
            with self.subTest(j=j, p=p), self.assertRaises(ValueError):
                skeleton(j, p)

    def test_malformed_axis_angle(self):
        for a, theta in [
            ([0, 0, 0], 0), ([1, 0], 0), ([np.nan, 0, 0], 0),
            ([0, 1, 0], [0]), ([1, 0, 0], np.inf), ([1, 0, 0], "1"),
            ([1+1j, 0, 0], 0),
        ]:
            with self.subTest(a=a, theta=theta), self.assertRaises(ValueError):
                axis_angle(a, theta)

    def test_malformed_rotations_translation_and_matrices(self):
        for bad in [np.zeros((4, 3, 3)), identity(3), identity(4)*np.nan,
                    identity(4)*2, identity(4)*np.array([-1., 1, 1])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                transforms(self.joints, self.parents, bad)
        for bad in [[0, 0], [[0, 0, 0]], [np.inf, 0, 0]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                transforms(self.joints, self.parents, identity(4), bad)
        m = np.repeat(np.eye(4)[None], 4, axis=0)
        bad_affine = m.copy()
        bad_affine[0, 3, 0] = .1
        for bad in [m[:3], m*np.nan, m*2, bad_affine]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                skin([[0, 0, 0]], [[1, 0, 0, 0]], bad)

    def test_malformed_vertices_and_weights(self):
        m = np.eye(4)[None]
        for v, w in [
            ([[0, 0]], [[1]]), ([[0, 0, np.nan]], [[1]]), ([], []),
            ([[0, 0, 0]], [1]), ([[0, 0, 0]], [[1], [1]]),
            ([[0, 0, 0]], [["1"]]), ([[0, 0, 0]], [[1, 0]]),
        ]:
            with self.subTest(v=v, w=w), self.assertRaises(ValueError):
                skin(v, w, m)
        for bad in [[1], [[]], [["1"]], [[1+1j]], [[True]]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit_weights(bad)

    def test_no_mutation_or_aliases(self):
        j, p = self.joints.copy(), self.parents.copy()
        r = identity(4)
        r[1] = axis_angle([0, 0, 1], .7)
        t = np.array([.3, -.2, .1])
        v = np.array([[.5, -.7, .2], [2.4, -.4, .5]])
        w = np.array([[1., 0, 0, 0], [.2, 0, .8, 0]])
        inputs = (j, p, r, t, v, w)
        before = [a.copy() for a in inputs]
        for a in inputs:
            a.setflags(write=False)
        j_copy, p_copy = skeleton(j, p)
        m, pos = transforms(j, p, r, t)
        m_before = m.copy()
        m.setflags(write=False)
        out = skin(v, w, m)
        repeated = skin(v, w, m)
        np.testing.assert_array_equal(out, repeated)
        out[:] = 0
        pos[:] = 0
        j_copy[:] = 0
        p_copy[:] = 0
        for a, snap in zip(inputs, before):
            np.testing.assert_array_equal(a, snap)
        np.testing.assert_array_equal(m, m_before)


if __name__ == '__main__':
    unittest.main()
