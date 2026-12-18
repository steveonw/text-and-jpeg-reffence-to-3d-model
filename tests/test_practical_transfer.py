"""09A.16 safety and integration tests; these use only synthetic public fixtures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parent), str(_Path(__file__).resolve().parents[1]/'kit')]  # run alone or via discover
import copy
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from brush_disagreement import hypotheses, sample_key
from comparative_brush import candidates, context
from fixture_edits import hash_grid, json_hash, rollback
from fixture_views import AXES, packet_digest, write
from practical_transfer import (
    IMAGE, KNOWN, LIMITED, SCOPE_KIND, checked_review, digest, export,
    image_only, scope, verify_scope,
)
from response_acquisition_cli import (
    append_stage, initial_chain, next_request, read,
)
from selective_brush import CAP, search
from test_brush_disagreement import case, doc, reply
from test_comparative_brush import simple, stroke


OBSERVED = ['x+', 'x-', 'z+', 'z-']
RESERVED = ['y+', 'y-']
SOURCE = 'a' * 64
CALIBRATION = 'b' * 64
CLI = Path(__file__).resolve().parents[1] / 'kit/practical_transfer.py'


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t = simple()
        cls.b = cls.t.copy()
        cls.b[26:39, 30:35, 30:33] = True
        cls.case = case(cls.root / 'fixture', cls.t, cls.b)
        cls.q = scope(cls.case, OBSERVED, RESERVED, SOURCE, CALIBRATION)
        cls.scope_path = cls.root / 'scope.json'
        write(cls.scope_path, cls.q)
        cls.v, cls.i = hypotheses(cls.b, stroke())
        chain = initial_chain(cls.case, 'sequential', OBSERVED, cls.v, cls.i)
        cls.chains = {}
        cls.sources = {}
        for n in (4, 8, 12, 16):
            rays = chain['stages'][-1]['request']['rays']
            assert len(rays) == n
            p = cls.root / f'chain-{n}.json'
            write(p, chain)
            cls.chains[n] = p
            source = doc(reply(cls.t, rays))
            p = cls.root / f'source-{n}.json'
            write(p, source)
            cls.sources[n] = p
            if n != 16:
                request = next_request(cls.case, chain, source, cls.v, cls.i)
                chain = append_stage(chain, source, request)
        cls.chain = chain
        cls.rays = cls.chain['stages'][-1]['request']['rays']

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(dir=self.root))
        self.out = self.folder / 'output'

    def test_scope_canonical_frozen_identities(self):
        q = self.q
        self.assertEqual(verify_scope(self.case, q), q)
        self.assertEqual(scope(self.case, OBSERVED[::-1], RESERVED[::-1],
                               SOURCE, CALIBRATION), q)
        self.assertEqual(q['kind'], SCOPE_KIND)
        self.assertEqual(q['mode'], KNOWN)
        self.assertEqual(q['source_sha256'], SOURCE)
        self.assertEqual(q['calibration_sha256'], CALIBRATION)
        self.assertEqual(q['candidate_sha256'], hash_grid(self.b))
        self.assertEqual(q['stroke_sha256'], json_hash(stroke()))
        self.assertEqual(q['packet_sha256'], packet_digest(self.case / 'packet'))
        self.assertEqual(q['mask_axis'], 'x')
        self.assertEqual(set(q['available']), set(OBSERVED))
        self.assertEqual(set(q['heldout']), set(RESERVED))
        self.assertEqual(q['provenance'], 'caller_declared_not_authenticated')
        self.assertEqual(q['geometry_authority'], 'trusted_calibrated_source_only')

    def test_declared_provenance_not_external_authentication(self):
        # A syntactically valid different declaration may describe a new scope.
        # Only comparing a retained original receipt can establish replacement.
        for key in ('source_sha256', 'calibration_sha256'):
            with self.subTest(key=key):
                q = dict(self.q, **{key: 'f' * 64})
                self.assertEqual(verify_scope(self.case, q), q)
                self.assertNotEqual(json_hash(q), json_hash(self.q))

    def test_bad_hash_formats_rejected(self):
        for key in ('source_sha256', 'calibration_sha256'):
            for value in (None, 123, '', 'a' * 63, 'A' * 64, 'g' * 64):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    verify_scope(self.case, dict(self.q, **{key: value}))

    def test_scope_strict_schema(self):
        for key, value in [('version', True), ('version', 2), ('mode', IMAGE),
                           ('kind', 'other'), ('mask_axis', 'z'),
                           ('provenance', 'authenticated'), ('geometry_authority', 'all'),
                           ('candidate_sha256', 'd' * 64), ('packet_sha256', 'd' * 64),
                           ('stroke_sha256', 'd' * 64), ('extra', True)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                verify_scope(self.case, dict(self.q, **{key: value}))
        for key in self.q:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                verify_scope(self.case, {k: v for k, v in self.q.items() if k != key})

    def test_camera_split_is_disjoint_whole_axis_and_excludes_mask(self):
        for observed, reserved in [
            (OBSERVED, ['y+']),                             # incomplete
            (OBSERVED, ['x+', 'y-']),                       # overlap
            (['x+', 'x-', 'y+', 'z+'], ['y-', 'z-']),       # mixed signs
            (['y+', 'y-', 'z+', 'z-'], ['x+', 'x-']),       # mask leak
            (['x+', 'x+', 'z+', 'z-'], RESERVED),           # duplicate
            (['x+', 'x-', 'front', 'z-'], RESERVED),        # unknown
            (list(AXES), RESERVED),                         # overfull
        ]:
            with self.subTest(observed=observed, reserved=reserved), self.assertRaises(ValueError):
                scope(self.case, observed, reserved, SOURCE, CALIBRATION)

    def test_other_mask_axes(self):
        for axis, reserve in [('y', ['z+', 'z-']), ('z', ['x+', 'x-'])]:
            p = case(self.folder / axis, self.t, self.b, axis=axis)
            q = scope(p, [v for v in AXES if v not in reserve], reserve,
                      SOURCE, CALIBRATION)
            self.assertEqual(q['mask_axis'], axis)
            self.assertTrue(all(v[0] != axis for v in q['heldout']))

    def test_packet_and_grid_and_stroke_changes_rejected(self):
        for file in ('candidate.npy', 'x+-clay.png', 'stroke.json'):
            with self.subTest(file=file):
                p = self.folder / file.replace('.', '-')
                shutil.copytree(self.case, p)
                if file == 'candidate.npy':
                    b = self.b.copy()
                    b[0, 0, 0] ^= True
                    np.save(p / 'packet' / file, b)
                elif file == 'stroke.json':
                    s = dict(stroke(), start=31)
                    write(p / file, s)
                else:
                    # Valid PNG content with different bytes. The packet digest
                    # must bind even changes to non-geometric image information.
                    f = p / 'packet' / file
                    a = np.array(Image.open(f))
                    Image.fromarray(a).save(f, compress_level=0)
                with self.assertRaises(ValueError):
                    verify_scope(p, self.q)

    def test_frozen_request_validation_before_context(self):
        valid = self.rays
        bad = [
            tuple(valid),
            valid + [dict(camera='x+', pixel_xy=[0, 0])],
            valid[:-1] + valid[:1],
            valid[:-1] + [dict(camera='y+', pixel_xy=[0, 0])],
            valid[:-1] + [dict(camera='y-', pixel_xy=[0, 0])],
            valid[:-1] + [dict(camera='front', pixel_xy=[0, 0])],
            valid[:-1] + [dict(camera='x+', pixel_xy=[-1, 0])],
            valid[:-1] + [dict(camera='x+', pixel_xy=[0, True])],
            valid[:-1] + [dict(valid[-1], code=0)],
        ]
        with patch('practical_transfer.context') as real:
            for rays in bad:
                with self.subTest(rays=rays[-1]), self.assertRaises(ValueError):
                    checked_review(self.case, self.q, doc(), rays)
            real.assert_not_called()

    def test_measured_schema_and_quota_and_prefix_rejection(self):
        source4 = read(self.sources[4])
        z = source4['samples']
        bad = [dict(source4, version=True), dict(source4, extra=True)]
        for n in (1, 2, 3, 5, 15):
            bad.append(doc(reply(self.t, self.rays[:n])))
        for row in (dict(z[-1], code=65), dict(z[-1], code=True),
                    dict(z[-1], prediction=True), self.rays[3],
                    dict(z[-1], camera='y+'), dict(z[-1], camera='y-'),
                    dict(z[-1], pixel_xy=[0, 0]), z[0]):
            bad.append(doc(z[:-1] + [row]))
        bad.append(doc(z[::-1]))
        with patch('practical_transfer.context') as real:
            for source in bad:
                with self.subTest(source=source), self.assertRaises(ValueError):
                    checked_review(self.case, self.q, source, self.rays)
            with self.assertRaises(ValueError):
                checked_review(self.case, self.q, source4, self.rays[:3])
            with self.assertRaises(ValueError):
                checked_review(self.case, self.q, source4, self.rays, 'bogus')
            real.assert_not_called()

    def test_identical_direct_evidence_only_review_at_all_checkpoints(self):
        for n in (0, 4, 8, 12, 16):
            with self.subTest(n=n):
                z = doc(reply(self.t, self.rays[:n]))
                b, e, s = context(self.case, z)
                expected, direct = search(b, e, s, 'split', CAP)
                with patch('practical_transfer.context', wraps=context) as real:
                    a, rec, authority = checked_review(self.case, self.q, z, self.rays)
                real.assert_called_once_with(self.case, z)
                np.testing.assert_array_equal(a, expected)
                np.testing.assert_array_equal(authority, b != candidates(b, e, s)['all'])
                self.assertEqual(rec['review'], direct)
                self.assertEqual(rec['review']['cap'], CAP)
                self.assertEqual(rec['review']['policy'], 'split')
                self.assertEqual(rec['scope_sha256'], json_hash(self.q))
                self.assertEqual(rec['source_sha256'], json_hash(z))
                self.assertEqual(rec['request_sha256'], json_hash(self.rays))
                self.assertEqual(rec['verified_sha256'], hash_grid(a))
                self.assertFalse(np.any((a != b) & ~authority))
                self.assertFalse(np.any((b == self.t) & (a != b)))
                if n == 0:
                    np.testing.assert_array_equal(a, b)
                if direct['journal'] is not None:
                    np.testing.assert_array_equal(rollback(a, direct['journal']), b)
        self.assertGreater(int(np.count_nonzero(a != self.b)), 0)
        self.assertEqual(packet_digest(self.case / 'packet'), self.q['packet_sha256'])
        np.testing.assert_array_equal(np.load(self.case / 'packet/candidate.npy'), self.b)

    def test_declared_request_is_not_measurement(self):
        # Changing the unmeasured tail affects only the request receipt, not
        # the verifier's result from the identical four actual readings.
        z = read(self.sources[4])
        a, r, auth = checked_review(self.case, self.q, z, self.rays)
        b, s, aut2 = checked_review(self.case, self.q, z, self.rays[:4])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(auth, aut2)
        self.assertEqual(r['review'], s['review'])
        self.assertNotEqual(r['request_sha256'], s['request_sha256'])

    def test_image_only_scope_never_enters_geometry_verifier(self):
        with patch('practical_transfer.context') as real, patch('practical_transfer.search') as searcher:
            q = image_only(SOURCE, [CALIBRATION], ['Check outline and color.'])
            self.assertEqual(q['mode'], IMAGE)
            self.assertEqual(q['status'], LIMITED)
            self.assertEqual(q['committed_cells'], 0)
            self.assertEqual(q['range_measurements'], 0)
            self.assertEqual(q['geometry_authority'], 'none')
            self.assertEqual(q['verified_sha256'], SOURCE)
            self.assertEqual(q['notes'], ['Check outline and color.'])
            with self.assertRaises(ValueError):
                checked_review(self.case, q, doc(reply(self.t, self.rays)), self.rays)
            real.assert_not_called()
            searcher.assert_not_called()

    def test_bad_image_receipts(self):
        for candidate, refs, notes in [
            ('bad', [CALIBRATION], []), (SOURCE, [], []),
            (SOURCE, CALIBRATION, []), (SOURCE, ['bad'], []),
            (SOURCE, [CALIBRATION], 3), (SOURCE, [CALIBRATION], 'note'),
            (SOURCE, [CALIBRATION], ['x' * 2001]),
        ]:
            with self.subTest(candidate=candidate, refs=refs, notes=notes), self.assertRaises(ValueError):
                image_only(candidate, refs, notes)

    def test_image_cli_receipt_hash_and_no_overwrite(self):
        candidate = self.folder / 'candidate.obj'
        # Only a file identity is consumed: not mesh geometry, masks or depth.
        candidate.write_text('v 0 0 0\n')
        reference = self.folder / 'reference.png'
        Image.new('RGB', (2, 2), (23, 55, 123)).save(reference)
        cb, rb = candidate.read_bytes(), reference.read_bytes()
        out = self.folder / 'image-only.json'
        args = ('image-only', candidate, out, reference, '--note', 'inspect only')
        self.run_cli(*args)
        receipt = read(out)
        self.assertEqual(digest(candidate), hashlib.sha256(cb).hexdigest())
        self.assertEqual(receipt['candidate_sha256'], hashlib.sha256(cb).hexdigest())
        self.assertEqual(receipt['verified_sha256'], hashlib.sha256(cb).hexdigest())
        self.assertEqual(receipt['reference_sha256'], [hashlib.sha256(rb).hexdigest()])
        self.assertEqual(receipt['committed_cells'], 0)
        self.assertEqual(receipt['range_measurements'], 0)
        self.assertEqual(receipt['notes'], ['inspect only'])
        saved = out.read_bytes()
        self.run_cli(*args, ok=False)
        self.run_cli('image-only', candidate, candidate, reference, ok=False)
        self.run_cli('image-only', candidate, reference, reference, ok=False)
        self.assertEqual(candidate.read_bytes(), cb)
        self.assertEqual(reference.read_bytes(), rb)
        self.assertEqual(out.read_bytes(), saved)

    def run_cli(self, *args, ok=True):
        p = subprocess.run([sys.executable, str(CLI), *map(str, args)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p

    def test_review_cli_scope_full_chain_and_layers_and_no_overwrite(self):
        q_path = self.folder / 'cli-scope.json'
        args = ('scope', self.case, q_path, '--source-sha256', SOURCE,
                '--calibration-sha256', CALIBRATION, '--views', *OBSERVED,
                '--heldout', *RESERVED)
        self.run_cli(*args)
        self.assertEqual(read(q_path), self.q)
        q_bytes = q_path.read_bytes()
        self.run_cli(*args, ok=False)
        self.assertEqual(q_path.read_bytes(), q_bytes)
        args = ('review', self.case, q_path, self.chains[16],
                self.sources[16], self.out)
        chain_bytes = self.chains[16].read_bytes()
        source_bytes = self.sources[16].read_bytes()
        self.run_cli(*args)
        receipt = read(self.out / 'review.json')
        self.assertEqual(receipt['chain_sha256'], json_hash(self.chain))
        expected, rec, authority = checked_review(
            self.case, self.q, read(self.sources[16]), self.rays,
            json_hash(self.chain))
        self.assertEqual(receipt, rec)
        np.testing.assert_array_equal(np.load(self.out / 'verified.npy'), expected)
        with np.load(self.out / 'selective_layers.npz') as layers:
            self.assertEqual(set(layers.files), {
                'remove_committed', 'add_committed',
                'remove_supported_uncommitted', 'add_supported_uncommitted',
            })
            np.testing.assert_array_equal(layers['remove_committed'], self.b & ~expected)
            np.testing.assert_array_equal(layers['add_committed'], ~self.b & expected)
            np.testing.assert_array_equal(layers['remove_supported_uncommitted'],
                                          self.b & authority & (expected == self.b))
            np.testing.assert_array_equal(layers['add_supported_uncommitted'],
                                          ~self.b & authority & (expected == self.b))
        saved = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.run_cli(*args, ok=False)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, saved)
        self.assertEqual(self.chains[16].read_bytes(), chain_bytes)
        self.assertEqual(self.sources[16].read_bytes(), source_bytes)
        self.assertEqual(packet_digest(self.case / 'packet'), self.q['packet_sha256'])

    def test_export_zero_and_four_from_initial_chain(self):
        for n in (0, 4):
            with self.subTest(n=n):
                z = doc(reply(self.t, self.rays[:n]))
                path = self.folder / f'source-{n}.json'
                write(path, z)
                out = self.folder / f'out-{n}'
                rec = export(self.case, self.scope_path, self.chains[4], path, out)
                b, e, s = context(self.case, z)
                a, direct = search(b, e, s, 'split', CAP)
                self.assertEqual(rec['review'], direct)
                np.testing.assert_array_equal(np.load(out / 'verified.npy'), a)

    def test_export_rejects_tampered_chain_even_with_rehashed_request(self):
        for mut in ('request', 'request_rehash', 'parent', 'prefix', 'order'):
            with self.subTest(mut=mut):
                chain = copy.deepcopy(self.chain)
                first = chain['stages'][0]
                last = chain['stages'][-1]
                if mut in ('request', 'request_rehash'):
                    ray = first['request']['rays'][0]
                    ray['pixel_xy'][0] = (ray['pixel_xy'][0] + 1) % 64
                    if mut == 'request_rehash':
                        first['request_sha256'] = json_hash(first['request'])
                elif mut == 'parent':
                    last['parent_sha256'] = 'f' * 64
                elif mut == 'prefix':
                    z = last['prefix_source']['samples'][0]
                    z['code'] = (z['code'] + 1) % 65
                    last['prefix_sha256'] = json_hash(last['prefix_source'])
                else:
                    chain['stages'][1:3] = chain['stages'][1:3][::-1]
                p = self.folder / f'{mut}.json'
                write(p, chain)
                with self.assertRaises(ValueError):
                    export(self.case, self.scope_path, p, self.sources[16], self.out)
                self.assertFalse(self.out.exists())

    def test_export_rejects_changed_observed_prefix_and_heldout_injection(self):
        for injection in ('code', 'camera', 'short'):
            with self.subTest(injection=injection):
                z = read(self.sources[16])
                if injection == 'code':
                    z['samples'][0]['code'] = (z['samples'][0]['code'] + 1) % 65
                elif injection == 'camera':
                    z['samples'][-1]['camera'] = 'y+'
                else:
                    z['samples'] = z['samples'][:4]
                p = self.folder / f'{injection}.json'
                write(p, z)
                with self.assertRaises(ValueError):
                    export(self.case, self.scope_path, self.chains[16], p, self.out)
                self.assertFalse(self.out.exists())

    def test_valid_chain_with_different_views_rejected(self):
        views = ['x+', 'x-', 'y+', 'y-']
        chain = initial_chain(self.case, 'sequential', views, self.v, self.i)
        p = self.folder / 'different-views.json'
        z = self.folder / 'different-source.json'
        write(p, chain)
        write(z, doc())
        with self.assertRaises(ValueError):
            export(self.case, self.scope_path, p, z, self.out)
        self.assertFalse(self.out.exists())

    def test_export_rejects_output_inside_case_and_existing_path(self):
        for out in (self.case / 'output', self.scope_path, self.case):
            with self.subTest(out=out), self.assertRaises((ValueError, FileExistsError)):
                export(self.case, self.scope_path, self.chains[4], self.sources[4], out)
        self.assertFalse((self.case / 'output').exists())
        self.assertEqual(read(self.scope_path), self.q)
        self.assertEqual(packet_digest(self.case / 'packet'), self.q['packet_sha256'])


if __name__ == '__main__':
    unittest.main()
