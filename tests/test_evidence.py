"""Public inspector tests built from tiny known solids, without the fixture answers."""
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'kit'))
from evidence_viewer import build, example
from fixture_views import digest, observe, save_views
from fixture_evidence import (CONFLICT, EMPTY, EXCESS, FOREGROUND, MISSING, UNSEEN,
                              inspect, trace)


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.packet = self.base/'packet'
        self.a = np.zeros((64,)*3, bool)
        self.a[5:15, 9:19, 21:31] = True

    def make(self, candidate=None, source=None, axis='z'):
        save_views(self.packet, self.a if source is None else source, axis)
        np.save(self.packet/'candidate.npy', self.a if candidate is None else candidate)

    def alter(self, view, x, y, mask, clay):
        for name, value in [('mask', mask), ('clay', clay)]:
            path = self.packet/f'{view}-{name}.png'
            with Image.open(path) as im:
                a = np.array(im)
            a[y, x] = value
            Image.fromarray(a).save(path)

    def test_hidden_foreground_depth_is_unknown(self):
        self.make()
        r, cells, _ = trace(self.packet, [6, 12, 0])
        self.assertEqual(r['status'], 'compatible_unresolved')
        self.assertFalse(r['findings'])
        self.assertFalse(r['probe']['candidate_occupied'])
        self.assertEqual(r['probe']['ray']['candidate_spans'], [[21, 31]])
        self.assertTrue((cells[6, 12] == FOREGROUND).all())
        self.assertTrue((cells[0, 0] == EMPTY).all())
        self.assertEqual(sum(r['rays'].values()), 4096)
        self.assertEqual(sum(r['cells'].values()), 64**3)

    def test_all_six_camera_pixels_and_separated_spans(self):
        expected = {'x': [(54, 58), (9, 58)], 'y': [(3, 9), (3, 54)], 'z': [(3, 58), (60, 58)]}
        for dim, axis in enumerate('xyz'):
            cell = [3, 5, 9]
            ray = cell.copy()
            ray[dim] = [0, 1, 60, 63]
            a = self.a.copy()
            a[tuple(ray)] = True
            path = self.packet
            if path.exists():
                shutil.rmtree(path)
            self.make(candidate=a, axis=axis)
            r, cells, _ = trace(path, cell)
            record = r['probe']['ray']
            self.assertEqual(record['constraint'], 'excess')
            self.assertEqual(record['candidate_spans'], [[0, 2], [60, 61], [63, 64]])
            for sign, pos in zip('+-', expected[axis]):
                vote = record['cameras'][axis+sign]
                self.assertEqual(vote['pixel_xy'], list(pos))
                self.assertIs(vote['foreground'], False)
            self.assertEqual(r['rays']['excess'], 1)
            self.assertEqual(r['cells']['excess'], 4)
            self.assertEqual(cells[tuple(cell)], EMPTY)
            self.assertTrue((cells[tuple(ray)] == EXCESS).all())

    def test_support_does_not_pin_missing_depth(self):
        b = self.a.copy()
        b[6, 11, 21:31] = False
        self.make(candidate=b)
        r, cells, _ = trace(self.packet)
        self.assertEqual(r['rays']['possible_missing'], 1)
        self.assertEqual(r['cells']['possible_missing'], 64)
        self.assertTrue((cells[6, 11] == MISSING).all())
        self.assertFalse((cells == EXCESS).any())

    def test_mirrored_votes_conflict_and_veto(self):
        self.make()
        self.alter('z+', 6, 52, 0, 0)
        r, cells, _ = trace(self.packet)
        self.assertEqual(r['status'], 'conflicting_observations')
        self.assertEqual(r['rays']['conflict'], 1)
        self.assertEqual(r['cells']['excess'], 0)
        self.assertTrue((cells[6, 11] == CONFLICT).all())
        votes = r['findings'][0]['cameras']
        self.assertFalse(votes['z+']['foreground'])
        self.assertTrue(votes['z-']['foreground'])
        self.assertEqual(votes['z-']['pixel_xy'], [57, 52])

    def test_conflict_cannot_imply_missing_material(self):
        self.make()
        self.alter('z-', 60, 58, 255, 220)
        r, cells, _ = trace(self.packet)
        self.assertEqual(r['rays']['possible_missing'], 0)
        self.assertTrue((cells[3, 5] == CONFLICT).all())

    def test_absent_observations_are_not_background(self):
        self.make()
        self.alter('z+', 6, 52, 128, 0)
        self.alter('z-', 57, 52, 128, 0)
        r, cells, _ = trace(self.packet)
        self.assertEqual(r['status'], 'incomplete_observation')
        self.assertEqual(r['rays']['unobserved'], 1)
        self.assertTrue((cells[6, 11] == UNSEEN).all())
        self.assertIsNone(r['findings'][0]['cameras']['z+']['foreground'])
        self.assertEqual(r['cells']['excess'], 0)
        with self.assertRaises(ValueError):
            observe(self.packet)  # 09A.1 still requires strictly binary masks

    def test_one_valid_side(self):
        self.make()
        self.alter('z+', 6, 52, 128, 0)
        self.alter('z-', 57, 52, 0, 0)
        r, cells, _ = trace(self.packet)
        self.assertEqual(r['single_view_rays'], 1)
        self.assertEqual(r['rays']['conflict'], 0)
        self.assertTrue((cells[6, 11, 21:31] == EXCESS).all())
        self.assertIsNone(r['findings'][0]['cameras']['z+']['source_clay'])

    def test_clay_disagreement_never_assigns_cells(self):
        self.make()
        _, before, _ = trace(self.packet)
        self.alter('z+', 6, 52, 255, 13)
        self.alter('z-', 57, 52, 255, 29)
        r, after, _ = trace(self.packet)
        self.assertEqual(r['status'], 'relief_disagreement')
        self.assertEqual(r['relief_rays'], 1)
        self.assertEqual(len(r['findings']), 1)
        self.assertTrue(all(v['relief_on_shared_rays'] == 1 for v in r['views'].values()))
        np.testing.assert_array_equal(before, after)

    def test_partial_agreement_preserves_other_findings(self):
        self.make()
        self.alter('z+', 6, 52, 0, 0)
        self.alter('z+', 8, 51, 0, 0)
        self.alter('z-', 55, 51, 0, 0)
        r, cells, _ = trace(self.packet)
        self.assertEqual((r['rays']['excess'], r['rays']['conflict']), (1, 1))
        self.assertEqual(cells[8, 12, 24], EXCESS)
        self.assertEqual(cells[6, 11, 24], CONFLICT)

    def test_different_hidden_interiors_give_identical_reports(self):
        self.make()
        first = trace(self.packet)
        b = self.a.copy()
        b[8, 15, 26] = False
        self.make(source=b)
        second = trace(self.packet)
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_reject_bad_mask_and_embedded_clay(self):
        self.make()
        for mask, clay in [(127, 0), (128, 10), (0, 5), (255, 0)]:
            self.alter('z+', 6, 52, mask, clay)
            with self.assertRaises(ValueError):
                trace(self.packet)

    def test_reject_extra_file_before_reading_pixels(self):
        self.make()
        (self.packet/'answer.json').write_text('{}')
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('read too soon')):
            with self.assertRaises(ValueError):
                trace(self.packet)

    def test_read_only_and_replay(self):
        self.make()
        fingerprint = digest(self.packet)
        report = inspect(self.packet, self.base/'first', [5, 12, 25])
        self.assertEqual(report['packet_sha256'], fingerprint)
        self.assertEqual(report['candidate_sha256'],
                         sha256((self.packet/'candidate.npy').read_bytes()).hexdigest())
        self.assertEqual(json.loads((self.base/'first/evidence.json').read_bytes()), report)
        with Image.open(self.base/'first/overlay.png') as image:
            self.assertEqual(image.size, (1260, 928))
        self.assertEqual(np.load(self.base/'first/states.npy').shape, (64,)*3)
        inspect(self.packet, self.base/'again', [5, 12, 25])
        self.assertEqual(digest(self.base/'first'), digest(self.base/'again'))
        self.assertEqual(digest(self.packet), fingerprint)
        with self.assertRaises(FileExistsError):
            inspect(self.packet, self.base/'first')
        with self.assertRaises(ValueError):
            inspect(self.packet, self.packet/'out')

    def test_invalid_coordinates(self):
        self.make()
        for bad in [[0, 0, -1], [64, 0, 0], [0, 0], [1., 2, 3]]:
            with self.assertRaises(ValueError):
                trace(self.packet, bad)

    def test_viewer_reverses_camera_without_reversing_world_spans(self):
        self.make(axis='y')
        item = example(self.packet)
        for name, row in [('y+', 23), ('y-', 40)]:
            v = item['views'][name]
            lines = np.unpackbits(np.frombuffer(b64decode(v['spans']), dtype='u1'))
            line = lines.reshape(64, 64, 64)[row, 7]
            np.testing.assert_array_equal(line, self.a[7, :, 23])
            coords = np.frombuffer(b64decode(v['coordinates']), dtype='u1')
            self.assertEqual(coords.reshape(64, 64, 2)[row, 7].tolist(), [7, 23])

    def test_standalone_viewer_has_no_input_paths_or_external_resources(self):
        self.make()
        path = self.base/'inspect.html'
        build([self.packet], path)
        page = path.read_text(encoding='utf-8')
        self.assertNotIn('/*PACKETS*/', page)
        self.assertNotIn(str(self.base), page)
        self.assertNotIn('://', page)
        self.assertIn('compatible_unresolved', page)
        with self.assertRaises(FileExistsError):
            build([self.packet], path)
