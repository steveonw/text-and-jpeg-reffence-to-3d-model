"""Public measurement and private-score regression tests for 09A.3."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from fixture_clearance import atlas, query, inspect, evidence_link
from fixture_views import N, save_views, packet_digest
from fixture_evidence import trace
from check_clearance import freeze,score,independent_atlas,direct_profile
from make_clearance_fixtures import create


class Gauge(unittest.TestCase):
    def test_atlas_all_axes_asymmetric(self):
        a=np.zeros((N,)*3,bool)
        a[17:22,30:35,5:9]=True
        a[45,11,38]=True
        self.assertTrue(np.array_equal(atlas(a),independent_atlas(a)))

    def test_offset_thin_web_and_decoy(self):
        a=np.zeros((N,)*3,bool); a[8:56,8:56,20:44]=True
        a[36:44,21:29,20:44]=False; a[12:24,34:46,20:44]=False
        p=dict(axis='z',start=19,stop=45,center=[40,25],bounds=[[34,46],[19,31]])
        self.assertEqual(query(atlas(a),**p)['width_cells'],8)
        a[36:44,21:29,31]=True
        m=query(atlas(a),**p)
        self.assertEqual(m['width_cells'],0)
        self.assertEqual(m['bottleneck_indices'],[31])
        self.assertEqual(m['profile_cells'],direct_profile(a,p))
        self.assertEqual(query(atlas(a),axis='z',start=19,stop=45,center=[18,40],bounds=[[12,24],[34,46]])['width_cells'],12)

    def test_caps_and_grid_edges(self):
        a=np.zeros((N,)*3,bool); w=atlas(a)
        self.assertEqual(int(w[0,0,1,1]),2)
        self.assertEqual(int(w[0,0,0,20]),0)
        m=query(w,axis='x',start=1,stop=2,center=[32,32],bounds=[[31,40],[24,40]])
        self.assertEqual((m['width_cells'],m['capped']),(2,True))

    def test_invalid_ranges_fail_closed(self):
        w=atlas(np.zeros((N,)*3,bool))
        p=dict(axis='x',start=1,stop=2,center=[32,32],bounds=[[24,40],[24,40]])
        for changes in ({'axis':'xy'},{'start':-1},{'stop':1},{'center':[40,32]},
                        {'center':[32.1,32]},{'bounds':[[40,24],[24,40]]}):
            with self.assertRaises(ValueError):
                query(w,**(p|changes))

    def test_single_cell_wall_and_odd_width(self):
        a=np.zeros((N,)*3,bool); a[20:44,20:44,20:24]=True
        a[30:33,30:33,20:24]=False
        p=dict(axis='z',start=20,stop=24,center=[32,32],bounds=[[26,38],[26,38]])
        self.assertEqual(query(atlas(a),**p)['width_cells'],2)

    def test_conflict_does_not_change_measurement(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)/'packet';a=np.zeros((N,)*3,bool);a[30:34,30:34,30:34]=True
            save_views(p,a,'z');np.save(p/'candidate.npy',a)
            before=atlas(a)
            im=np.array(Image.open(p/'z+-mask.png')); im[32,32]=0;Image.fromarray(im).save(p/'z+-mask.png')
            im=np.array(Image.open(p/'z+-clay.png')); im[32,32]=0;Image.fromarray(im).save(p/'z+-clay.png')
            h=packet_digest(p)
            r=inspect(p,Path(temp)/'out')
            self.assertEqual(r['source_status'],'conflicting_observations')
            self.assertTrue(np.array_equal(before,np.load(Path(temp)/'out/atlas.npy')))
            self.assertEqual(h,packet_digest(p))
            with self.assertRaises(ValueError):inspect(p,p/'out')


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=TemporaryDirectory();cls.addClassCleanup(t.cleanup)
        home=Path(t.name);cls.root=home/'cases';cls.frozen=home/'frozen'
        create(cls.root,9303)
        (cls.root/'evaluate').rename(home/'private')
        cls.seal=freeze(cls.root/'inspect',cls.frozen)
        (home/'private').rename(cls.root/'evaluate')
        cls.result=score(cls.root,cls.frozen,cls.seal)

    def test_private_probes_and_ambiguous_controls(self):
        summary=self.result['summary']
        self.assertEqual((summary['cases'],summary['measured_profiles_matching'],summary['unresolved_errors']),(15,15,7))
        rows={r['candidate']:r for r in self.result['cases'].values()}
        for k,v in {'intact':4,'missing-thumb':4,'bridge':0,'blind':0,'offset-open':8,'offset-thin-web':0,'offset-throat':4}.items():
            self.assertEqual(rows[k]['measurement']['width_cells'],v)
        self.assertEqual(rows['offset-thin-web']['status'],'compatible_unresolved')
        self.assertEqual(rows['offset-thin-web']['source_width_cells_evaluator_only'],8)
        self.assertGreater(rows['bridge']['linked_excess_blockers'],0)
        self.assertEqual(rows['offset-thin-web']['linked_excess_blockers'],0)

    def test_tamper_rejects_before_private_index(self):
        key=next(iter(self.result['cases']))
        for path in (self.frozen/key/'atlas.npy',self.frozen/key/'sections.png',self.frozen/key/'evidence.json',self.root/'inspect'/key/'candidate.npy'):
            data=path.read_bytes()
            private=self.root/'evaluate';hidden=self.root/'hidden'
            try:
                private.rename(hidden)
                path.write_bytes(data+b'changed')
                with self.assertRaisesRegex(ValueError,'after freeze'):
                    score(self.root,self.frozen,self.seal)
            finally:
                path.write_bytes(data);hidden.rename(private)

    def test_receipt_and_packet_unchanged(self):
        with self.assertRaisesRegex(ValueError,'receipt'):
            score(self.root,self.frozen,'0'*64)
        for k,r in self.result['cases'].items():
            self.assertEqual(packet_digest(self.root/'inspect'/k),r['input_sha256'])
