"""Step 09A.1 construction and camera tests. No scoring code or Kai data."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'kit'))
from fixture_raster import mesh
from fixture_views import AXES, calibration, grid, images, manifest, observe, project
from make_fixtures import generate, hand, plate


class Solids(unittest.TestCase):
    def test_plate_dimensions(self):
        designs = plate(8, 7)
        for name, thickness in [('through', 0), ('blind', 7), ('solid', 20)]:
            a = designs[name]
            self.assertEqual(int(a[32, 32].sum()), thickness)
            self.assertEqual(int(a[41, 32].sum()), 20)
            np.testing.assert_array_equal(np.flatnonzero(a[32, 32]), np.arange(22, 22+thickness))

    def test_distinct_hand_failures(self):
        h = hand(14)
        self.assertTrue(np.all(h['missing-thumb'] <= h['intact']))
        self.assertTrue(np.all(h['intact'] <= h['bridge']))
        self.assertFalse(h['intact'][33, 38:53, 32].any())
        self.assertTrue(h['bridge'][33, 46, 32])
        self.assertTrue(h['intact'][7, 35, 32])
        self.assertFalse(h['missing-thumb'][7, 35, 32])

    def test_mesh_winding_and_volume(self):
        for a in [*plate(8, 7).values(), *hand(14).values()]:
            v, f = mesh(a)
            p, q, r = v[f].astype(float).transpose(1, 0, 2)
            self.assertAlmostEqual(np.sum(p*np.cross(q, r))/6, a.mean())
            edges = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
            pair = edges[:, 0]*len(v) + edges[:, 1]
            self.assertEqual(len(pair), len(np.unique(pair)))
            np.testing.assert_array_equal(np.sort(pair), np.sort(edges[:, 1]*len(v)+edges[:, 0]))

    def test_single_voxel_camera_axes(self):
        a = np.zeros((64,)*3, bool)
        a[3, 5, 9] = True
        expected = {'x+': (58, 54, 4), 'x-': (58, 9, 61), 'y+': (9, 3, 6),
                    'y-': (54, 3, 59), 'z+': (58, 3, 10), 'z-': (58, 60, 55)}
        for key, (row, col, code) in expected.items():
            d = project(a, key)
            self.assertEqual(int(d[row, col]), code)
            self.assertEqual(np.count_nonzero(d), 1)
            c = calibration(key)
            np.testing.assert_array_equal(np.cross(c['down'], c['right']), c['toward_camera'])

    def test_opposites_and_companions(self):
        a = hand(16)['intact']
        for view in AXES:
            layers = images(project(a, view))
            self.assertTrue(np.array_equal(layers['mask'] > 0, layers['clay'] > 0))
        for axis in 'xyz':
            forward, back = [project(a, axis+s) > 0 for s in '+-']
            np.testing.assert_array_equal(forward, np.flip(back, 0 if axis == 'y' else 1))

    def test_occluded_plate_sides(self):
        for direction in ('x+', 'x-', 'y+', 'y-'):
            sides = [project(a, direction) for a in plate(8, 7).values()]
            for other in sides[1:]:
                np.testing.assert_array_equal(sides[0], other)


class Packet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        space = TemporaryDirectory()
        cls.addClassCleanup(space.cleanup)
        cls.root = Path(space.name)
        cls.out = cls.root/'set'
        generate(cls.out)
        cls.index = json.loads((cls.out/'evaluate/index.json').read_bytes())

    def test_repeatable_and_fresh(self):
        other = self.root/'again'
        generate(other)
        def inventory(d):
            return {p.relative_to(d): sha256(p.read_bytes()).digest()
                    for p in d.rglob('*') if p.is_file()}
        self.assertEqual(inventory(self.out), inventory(other))
        with self.assertRaises(FileExistsError):
            generate(other)

    def test_new_seed_varies_geometry_and_ids(self):
        other = self.root/'variant'
        generate(other, 902)
        alt = json.loads((other/'evaluate/index.json').read_bytes())
        self.assertNotEqual(alt['parameters'], self.index['parameters'])
        self.assertTrue(set(alt['cases']).isdisjoint(self.index['cases']))

    def test_isolated_inputs_only(self):
        for key, row in self.index['cases'].items():
            self.assertRegex(key, r'^[0-9a-f]{16}$')
            src = self.out/'inspect'/key
            folder = self.root/'standalone'
            shutil.copytree(src, folder)
            c = json.loads((folder/'cameras.json').read_bytes())
            self.assertEqual(c, manifest(row['axes']['inspect']))
            self.assertEqual(len(list(folder.iterdir())), 6)
            self.assertEqual(grid(folder/'candidate.npy').shape, (64,)*3)
            self.assertEqual(observe(src), observe(folder))
            shutil.rmtree(folder)

    def test_reject_leaked_or_mixed_inputs(self):
        path = self.root/'invalid'
        shutil.copytree(next((self.out/'inspect').iterdir()), path)
        (path/'truth.npy').touch()
        with self.assertRaises(ValueError):
            observe(path)
        (path/'truth.npy').unlink()
        c = json.loads((path/'cameras.json').read_bytes())
        c['views'][1] = calibration('y-')
        (path/'cameras.json').write_text(json.dumps(c))
        with self.assertRaises(ValueError):
            observe(path)
