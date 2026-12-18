"""Independent checks of the 09A.1 evaluator and the archived measurements."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'kit'))
from check_fixtures import case_score, clearance, coverage, evaluate, topology
from make_fixtures import generate


class Metrics(unittest.TestCase):
    def test_gauge_cannot_escape_or_stop_early(self):
        a = np.zeros((64,)*3, bool)
        a[10:54, 10:54, 22:42] = True
        a[29:35, 29:35, :] = False
        self.assertEqual(clearance(a, 'plate'), 6)
        a[32, 32, 22] = True
        self.assertEqual(clearance(a, 'plate'), 0)

    def test_connectivity_and_cavities(self):
        a = np.zeros((10,)*3, bool)
        a[2:8, 2:8, 2:8] = True
        a[4:6, 4:6, 4:6] = False
        self.assertEqual(topology(a), dict(components=1, cavities=1, euler=2, tunnels=0))
        a[4:6, 4:6, :] = False
        a[0, 0, 0] = True
        self.assertEqual(topology(a), dict(components=2, cavities=0, euler=1, tunnels=1))

    def test_common_depth_excludes_lost_and_recovered(self):
        self.assertEqual(coverage(np.array([1, 0, 3, 4]), np.array([0, 2, 3, 5])),
                         dict(missing=1, excess=1, shared=2, union=4, depth_changed=1))


class Evaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        space = TemporaryDirectory()
        cls.addClassCleanup(space.cleanup)
        cls.root = Path(space.name)/'suite'
        generate(cls.root)
        cls.report = evaluate(cls.root)
        cls.cases = cls.report['cases']

    def test_clean_controls_untouched(self):
        controls = [r for r in self.cases.values() if r['clean']]
        self.assertEqual(len(controls), 4)
        for row in controls:
            self.assertEqual(row['observed'], 'compatible')
            self.assertEqual(row['extra_cells']+row['missing_cells'], 0)
            self.assertEqual(row['truth_metrics'], row['candidate_metrics'])
            for group in row['views'].values():
                for view in group.values():
                    for metric in ('mask', 'clay', 'depth_changed', 'missing', 'excess'):
                        self.assertEqual(view[metric], 0)

    def test_identical_packets_with_conflicting_answers(self):
        self.assertEqual(len(self.report['ambiguous']), 3)
        for group in self.report['ambiguous']:
            rows = [self.cases[key] for key in group['cases']]
            self.assertEqual({r['clean'] for r in rows}, {False, True})
            self.assertEqual({r['design'] for r in rows}, {'through', 'blind', 'solid'})
            self.assertEqual({r['observed'] for r in rows}, {'compatible'})
            folders = [self.root/'inspect'/k for k in group['cases']]
            for item in folders[0].iterdir():
                self.assertEqual(len({(d/item.name).read_bytes() for d in folders}), 1)

    def test_new_reference_disambiguates_only_with_relief(self):
        for group in self.report['ambiguous']:
            self.assertEqual(group['independent_view'], 'z+')
            self.assertEqual(len(group['comparisons']), 3)
            for p in group['comparisons']:
                if 'through' in p['designs']:
                    self.assertEqual(p['mask'], 208)
                else:
                    self.assertEqual((p['mask'], p['clay']), (0, 92))

    def test_local_errors_and_topology(self):
        by_name = {r['candidate']: r for r in self.cases.values()}
        bridge, lost = by_name['bridge'], by_name['missing-thumb']
        self.assertEqual(bridge['observed'], 'disagreement')
        self.assertEqual(bridge['extra_cells'], 64)
        self.assertEqual(bridge['views']['inspect']['z+']['excess'], 16)
        self.assertEqual(bridge['truth_metrics']['clearance'], 4)
        self.assertEqual(bridge['candidate_metrics']['clearance'], 0)
        self.assertEqual(bridge['candidate_metrics']['tunnels'], 1)
        self.assertEqual(lost['missing_cells'], 762)
        self.assertEqual(lost['views']['inspect']['z+']['missing'], 114)
        self.assertEqual(lost['candidate_metrics']['tunnels'], 0)
        self.assertEqual(by_name['through']['candidate_metrics']['clearance'], 12)
        self.assertEqual(by_name['blind']['candidate_metrics']['clearance'], 0)

    def test_reject_overlap_or_relabeling(self):
        key, row = next(iter(self.cases.items()))
        with self.assertRaisesRegex(ValueError, 'groups'):
            case_score(self.root, key, dict(row, axes=dict(row['axes'], sealed='x')))
        label = row['candidate'] if not row['clean'] else 'other'
        with self.assertRaisesRegex(ValueError, 'label'):
            case_score(self.root, key, dict(row, design=label))

    def test_reject_damaged_evidence(self):
        key, row = next(iter(self.cases.items()))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('inspect', 'evaluate'):
                shutil.copytree(self.root/split/key, root/split/key)
            delta = root/'evaluate'/key/'delta.npy'
            np.save(delta, np.zeros((64,)*3, 'i1')+2)
            with self.assertRaisesRegex(ValueError, 'signed defect'):
                case_score(root, key, row)
            (root/'inspect'/key/'cameras.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'Packet changed'):
                case_score(root, key, row)

    def test_stored_report_matches_rebuild(self):
        stored = json.loads((ROOT/'results/round2/09a1/measurements.json').read_bytes())
        # Lossless PNG bytes may differ across Pillow and zlib versions.
        for key in self.cases:
            stored['cases'][key]['packet_sha256'] = self.cases[key]['packet_sha256']
        self.assertEqual(stored, self.report)

    def test_second_seed(self):
        alt = self.root.parent/'alt'
        generate(alt, 902)
        self.assertEqual(self.report['summary'], evaluate(alt)['summary'])
