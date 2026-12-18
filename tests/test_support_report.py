"""Lightweight checks for the depth support audit and recorded Step 09A.0 data."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'kit'))
from r2_support_report import CASES, MODELS, compare_cells, read_support, view_delta


class SupportReport(unittest.TestCase):
    def test_cell_changes_are_not_net_delta(self):
        a, b = [np.packbits([1, 1, 0, 0]), np.packbits([1, 0, 1, 0])]
        result = compare_cells(a, b)
        self.assertEqual(result['added'], 1)
        self.assertEqual(result['removed'], 1)
        self.assertEqual(result['changed'], 2)
        with self.assertRaises(ValueError):
            compare_cells(a, b.astype('f4'))

    def test_before_and_after_keep_common_rays_and_report_lost_pixels(self):
        ref = np.array([1, 1, 1, np.nan])
        old = np.array([2, 4, np.nan, 6])
        new = np.array([1, np.nan, 3, 5])
        self.assertEqual(view_delta(ref, old, new), dict(shared=1, legacy_mae_pct=100.,
                         paired_mae_pct=0., lost=1, recovered=1))
        with self.assertRaises(ValueError):
            view_delta(ref, old, np.full(4, np.nan))

    def test_incomplete_or_inconsistent_support_fails(self):
        rows = [dict(camera=k, order_checks=2, core=5, wrong_owner=2, legacy=3,
                     paired=2, removed=1, added=0, disputed=0) for k in range(1, 9)]
        def parse():
            return read_support(['support '+json.dumps(r) for r in rows])
        self.assertEqual(parse()['total']['changed'], 8)
        for key, value in [('paired', 4), ('added', -1), ('disputed', 4),
                           ('order_checks', 1), ('camera', 2), ('wrong_owner', 6)]:
            previous = rows[0][key]
            rows[0][key] = value
            with self.assertRaises(ValueError):
                parse()
            rows[0][key] = previous
        rows.pop()
        with self.assertRaises(ValueError):
            parse()

    def test_saved_runs_and_no_evaluation_inputs(self):
        report = json.loads((ROOT/'results/round2/09a0/measurements.json').read_bytes())
        inputs = report['inputs']
        self.assertEqual(sorted(k for k in inputs if k.endswith('.png')),
                         [f'data/round2/images/R2-{i:02d}.png' for i in range(1, 27)])
        self.assertFalse(any('holdout' in k or '/depth/' in k for k in inputs))
        self.assertEqual(set(report['runs']), set(CASES))
        for name, run in report['runs'].items():
            data = run['support']
            self.assertEqual(read_support(['support '+json.dumps(r) for r in data['cameras']]), data)
            cells = run['cells']
            self.assertEqual(cells['added'] + cells['removed'], cells['changed'])
            self.assertEqual(cells['legacy'] + cells['added'], cells['paired'] + cells['removed'])
            hashes = run['occupancy_sha256']
            self.assertEqual(hashes['paired'] == hashes['legacy'], cells['changed'] == 0)
        self.assertEqual(report['runs']['voxel-slack']['cells']['changed'], 0)
        s = report['runs']['signed-slack']
        self.assertEqual(s['support']['total']['wrong_owner'], 250105)
        self.assertEqual(s['support']['total']['changed'], 19020)
        self.assertEqual(s['cells']['changed'], 435)

    def test_saved_evaluation(self):
        report = json.loads((ROOT/'results/round2/09a0/measurements.json').read_bytes())
        self.assertEqual(set(report['models']), set(MODELS))
        for name, model in report['models'].items():
            rows = model['views']
            self.assertEqual([v['id'] for v in rows], [f'holdout-{i}' for i in range(1, 9)])
            for v in rows:
                delta = v['common']
                self.assertEqual(v['legacy']['shared'], delta['shared']+delta['lost'])
                self.assertEqual(v['paired']['shared'], delta['shared']+delta['recovered'])
            for side in ('legacy', 'paired'):
                self.assertAlmostEqual(model[side]['common_mae_pct'],
                                       np.mean([v['common'][side+'_mae_pct'] for v in rows]))
                for metric in ('iou', 'mae_pct', 'mean_bias_pct'):
                    self.assertAlmostEqual(model[side]['summary'][metric],
                                           np.mean([v[side][metric] for v in rows]))
            if name.startswith('voxel-slack'):
                self.assertEqual(model['legacy'], model['paired'])
