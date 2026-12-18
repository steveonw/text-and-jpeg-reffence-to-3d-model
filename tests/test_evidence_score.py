"""09A.2 supervisor checks. Keep answers away from the public worker."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'kit'))
from check_evidence import check_pixels, freeze, score, verify
from fixture_views import grid
from make_fixtures import generate


class Frozen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        home = Path(tmp.name)
        cls.root = home/'run'
        cls.out = home/'predictions'
        generate(cls.root, 9202)
        # Remove the entire scoring tree from the suite during the inspection.
        (cls.root/'evaluate').rename(home/'hidden')
        cls.seal = freeze(cls.root/'inspect', cls.out)
        (home/'hidden').rename(cls.root/'evaluate')
        # Even the evaluator only needs the index and source grid.
        for p in (cls.root/'evaluate').iterdir():
            if p.is_dir():
                for name in ('independent', 'sealed', 'delta.npy'):
                    (p/name).rename(home/(p.name+name))
        cls.report = score(cls.root, cls.out, cls.seal)
        cls.rows = cls.report['cases']

    def test_unseen_targets_and_controls(self):
        self.assertEqual(self.report['summary'], dict(
            cases=12, clean_controls=4, visible=2, unresolved_errors=6,
            identical_groups=3, checked_cells=3145728, distinct_rays=49152))
        for row in self.rows.values():
            if row['clean']:
                self.assertEqual(row['status'], 'compatible_unresolved')
                self.assertEqual(row['traced_excess_cells']+row['possible_missing_cells'], 0)

    def test_voxel_precision_and_depth_ambiguity(self):
        bridge = next(r for r in self.rows.values() if r['candidate'] == 'bridge')
        thumb = next(r for r in self.rows.values() if r['candidate'] == 'missing-thumb')
        self.assertEqual(bridge['extra_rays'], 16)
        self.assertEqual(bridge['traced_excess_cells'], 64)
        self.assertEqual(bridge['true_extra_cells'], bridge['traced_excess_cells'])
        self.assertEqual(thumb['possible_missing_cells'], 114*64)
        self.assertEqual((thumb['losses_inside_corridors'], thumb['losses_on_shared_rays']), (746, 16))
        self.assertEqual(thumb['true_missing_cells'], 762)

    def test_same_candidate_same_evidence(self):
        for name in ('solid', 'through', 'blind'):
            rows = [r for r in self.rows.values() if r['candidate'] == name]
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({r['output_sha256'] for r in rows}), 1)
            self.assertEqual(sum(r['clean'] for r in rows), 1)
            self.assertTrue(all(r['status'] == 'compatible_unresolved' for r in rows))

    def test_traces_verified_against_calibration(self):
        key = next(k for k, r in self.rows.items() if r['candidate'] == 'bridge')
        packet = self.root/'inspect'/key
        result = json.loads((self.out/key/'evidence.json').read_bytes())
        wrong = deepcopy(result)
        wrong['findings'][0]['cameras']['z+']['pixel_xy'][0] += 1
        with self.assertRaisesRegex(ValueError, 'Pixel trace'):
            check_pixels(wrong, packet, grid(packet/'candidate.npy'),
                         grid(self.root/'evaluate'/key/'truth.npy'), 'z')

    def test_require_original_freeze_hash(self):
        with self.assertRaisesRegex(ValueError, 'receipt'):
            score(self.root, self.out, '0'*64)

    def test_reject_tampered_prediction_and_source(self):
        key = next(iter(self.rows))
        for path in [self.out/key/'evidence.json', self.out/key/'overlay.png',
                     self.out/key/'states.npy', self.root/'inspect'/key/'candidate.npy']:
            data = path.read_bytes()
            try:
                path.write_bytes(data + b'changed')
                with self.assertRaisesRegex(ValueError, 'after freeze'):
                    verify(self.root/'inspect', self.out, self.seal)
            finally:
                path.write_bytes(data)

    def test_reference_grid_must_explain_constraints(self):
        key = next(k for k, r in self.rows.items() if r['candidate'] == 'bridge')
        path = self.root/'evaluate'/key/'truth.npy'
        data = path.read_bytes()
        try:
            a = grid(path)
            a[0, 0, 0] = True
            np.save(path, a)
            with self.assertRaisesRegex(ValueError, 'Cell constraints'):
                score(self.root, self.out, self.seal)
        finally:
            path.write_bytes(data)
