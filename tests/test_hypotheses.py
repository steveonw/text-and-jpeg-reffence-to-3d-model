"""09A.4 provenance, ambiguity, camera selection and abstention regressions."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from fixture_views import save_views, packet_digest, digest
from fixture_clearance import inspect as measure
from fixture_hypotheses import inspect, rank_cameras, compare_public
from make_clearance_fixtures import create
from check_clearance import freeze as freeze_clearance
from check_hypotheses import freeze,score,independent_ranking


class Public(unittest.TestCase):
    def packet(self,root,a,axis='x'):
        packet=root/'packet';save_views(packet,a,axis);np.save(packet/'candidate.npy',a)
        return packet

    def test_orthographic_pairs_and_appearance_uncertainty(self):
        with TemporaryDirectory() as d:
            root=Path(d);a=np.zeros((64,)*3,bool);a[8:56,8:56,20:44]=True
            packet=self.packet(root,a);prior=root/'prior';measure(packet,prior)
            before=packet_digest(packet);prior_before=digest(prior)
            report=inspect(packet,prior,root/'out')
            self.assertEqual(report['hypotheses'][0]['id'],'no_change')
            self.assertEqual(report['appearance_alternative']['status'],'not_testable_with_mask_and_simulated_clay_only')
            self.assertEqual(report['recommendation']['primary_camera'],'z+')
            self.assertEqual(len(report['ranking']),2)
            self.assertGreater(report['ranking'][0]['mask_separated_pairs'],report['ranking'][1]['mask_separated_pairs'])
            self.assertEqual((packet_digest(packet),digest(prior)),(before,prior_before))
            self.assertFalse(any(report['claims'].values()))

    def test_axis_rank_independent_and_ties(self):
        a=np.zeros((64,)*3,bool);a[20:40,20:40,20:40]=True
        b=a.copy();b[25:35,25:35,20:40]=False
        c=a.copy();c[25:35,25:35,35:40]=False
        self.assertEqual(rank_cameras([a,b,c],'x'),independent_ranking([a,b,c],'x'))
        self.assertEqual(rank_cameras([a],'x'),[])

    def test_conflict_blocks_camera_request(self):
        with TemporaryDirectory() as d:
            root=Path(d);a=np.zeros((64,)*3,bool);a[8:56,8:56,20:44]=True
            p=self.packet(root,a)
            for kind in ('mask','clay'):
                f=p/f'x+-{kind}.png';x=np.array(Image.open(f));x[32,32]=0;Image.fromarray(x).save(f)
            measure(p,root/'prior');r=inspect(p,root/'prior',root/'out')
            self.assertEqual(r['action'],'reconcile_conflicting_observations')
            self.assertIsNone(r['recommendation'])
            self.assertEqual(r['public_observation']['conflict_rays'],1)

    def test_unavailable_pixel_not_background(self):
        with TemporaryDirectory() as d:
            root=Path(d);a=np.zeros((64,)*3,bool);a[30:34,30:34,30:34]=True
            p=self.packet(root,a)
            for kind,value in [('mask',128),('clay',0)]:
                f=p/f'x+-{kind}.png';x=np.array(Image.open(f));x[32,32]=value;Image.fromarray(x).save(f)
            measure(p,root/'prior');r=inspect(p,root/'prior',root/'out')
            self.assertEqual(r['public_observation']['single_view_rays'],1)
            self.assertEqual(r['public_observation']['excess_rays'],0)
            self.assertEqual(r['action'],'request_missing_observations_or_abstain')

    def test_prior_tampering_rejected(self):
        with TemporaryDirectory() as d:
            root=Path(d);a=np.zeros((64,)*3,bool);a[8:56,8:56,20:44]=True
            p=self.packet(root,a);measure(p,root/'prior')
            f=root/'prior'/'states.npy';s=np.load(f);s[0,0,0]=3;np.save(f,s)
            with self.assertRaisesRegex(ValueError,'Prior evidence'):
                inspect(p,root/'prior',root/'out')


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=TemporaryDirectory();cls.addClassCleanup(t.cleanup)
        home=Path(t.name);cls.root=home/'cases';cls.prior=home/'prior';cls.frozen=home/'frozen'
        create(cls.root,9404)
        (cls.root/'evaluate').rename(home/'hidden')
        cls.ps=freeze_clearance(cls.root/'inspect',cls.prior)
        cls.hs=freeze(cls.root/'inspect',cls.prior,cls.ps,cls.frozen)
        (home/'hidden').rename(cls.root/'evaluate')
        cls.report=score(cls.root,cls.prior,cls.ps,cls.frozen,cls.hs)

    def test_selected_views_and_outside_set(self):
        s=self.report['summary']
        self.assertEqual((s['cases'],s['camera_requests'],s['selected_view_reduced_mask_set'],s['edit_authorizations']),(15,13,13,0))
        self.assertGreaterEqual(s['selected_view_outside_proposed_set'],1)
        for r in self.report['cases'].values():
            if r['family'] in ('plate','offset'):self.assertEqual(r['recommendation']['axis'],'z')
            if r['candidate']=='missing-thumb':
                self.assertEqual(r['selected_source_evaluation']['outcome'],'outside_proposed_set')
                self.assertFalse(r['no_change_mask_compatible'])
            if r['candidate']=='bridge':
                self.assertEqual(r['action'],'observed_contradiction_no_edit')
                self.assertFalse(r['no_change_mask_compatible'])
            if r['candidate']=='intact':
                self.assertEqual(r['action'],'no_demonstrated_defect_abstain')
                self.assertTrue(r['no_change_mask_compatible'])

    def test_identical_public_packets_identical_hypotheses(self):
        groups={}
        for r in self.report['cases'].values():groups.setdefault(r['input_sha256'],[]).append(r)
        same=[v for v in groups.values() if len(v)>1]
        self.assertEqual(len(same),3)
        for v in same:
            self.assertEqual(len({r['output_sha256'] for r in v}),1)
            self.assertEqual(len({r['recommendation']['primary_camera'] for r in v}),1)
            self.assertEqual(len({r['design'] for r in v}),3)

    def test_tamper_blocks_before_private_tree_open(self):
        k=next(iter(self.report['cases']))
        for path in (self.frozen/k/'variants.npy',self.frozen/k/'hypotheses.json',self.prior/k/'atlas.npy',self.root/'inspect'/k/'candidate.npy'):
            original=path.read_bytes()
            hidden=self.root/'hidden';private=self.root/'evaluate'
            try:
                private.rename(hidden);path.write_bytes(original+b'changed')
                with self.assertRaisesRegex(ValueError,'after freeze'):
                    score(self.root,self.prior,self.ps,self.frozen,self.hs)
            finally:
                path.write_bytes(original);hidden.rename(private)

    def test_receipts_required(self):
        with self.assertRaisesRegex(ValueError,'receipt'):
            score(self.root,self.prior,'0'*64,self.frozen,self.hs)
        with self.assertRaisesRegex(ValueError,'receipt'):
            score(self.root,self.prior,self.ps,self.frozen,'0'*64)
