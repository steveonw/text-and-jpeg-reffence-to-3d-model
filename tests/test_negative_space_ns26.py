import sys,unittest,tempfile,contextlib,io,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
import negative_space_ns26 as n
from negative_space_ns26_trial import create_packet
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);create_packet(self.root)
    def tearDown(self):self.tmp.cleanup()
    def cli(self,*args):
        with contextlib.redirect_stdout(io.StringIO()):n.main(['--packet',str(self.root),*args])
    def test_manifest(self):self.assertEqual(n.Packet(self.root).views,['A','B'])
    def test_tamper(self):
        p=self.root/'inputs/art/A.png';p.write_bytes(p.read_bytes()+b'x')
        with self.assertRaises(ValueError):n.Packet(self.root)
    def test_camera_must_be_pinned(self):
        p=self.root/'packet.json';d=json.loads(p.read_text());del d['files']['inputs/cameras.json'];n.write_json(p,d)
        with self.assertRaises(ValueError):n.Packet(self.root)
    def test_rect(self):
        for r in ([0,0,33,32],[0,0,0,1],[0,1,2,0],[1.,2,3,4]):
            with self.assertRaises(ValueError):n.valid_rect(r,(32,32))
    def test_rect_full(self):self.assertEqual(n.valid_rect(None,(32,32)),(0,0,32,32))
    def test_extra_and_opposed(self):
        r=n.overview(n.Packet(self.root));self.assertEqual(r['axis_groups'],[['A','B']]);self.assertGreater(r['totals']['2']['excess'],0);self.assertEqual(r['totals']['2']['missing'],0)
        self.assertEqual(r['exact_opposite_mirrors'][0]['extra']['unique_lines']*2,r['totals']['2']['excess'])
        self.assertFalse(r['authorized'])
    def test_missing(self):
        create_packet(self.root,'missing');r=n.overview(n.Packet(self.root));self.assertGreater(r['totals']['2']['missing'],0);self.assertEqual(r['totals']['2']['excess'],0)
    def test_color(self):
        create_packet(self.root,'color');r=n.overview(n.Packet(self.root));self.assertEqual(r['totals']['2']['missing'],0);self.assertEqual(r['totals']['2']['excess'],0);self.assertGreater(r['rows'][0]['stats']['2']['rgb_mae'],0)
    def test_mirror_guard(self):
        p=n.Packet(self.root);a,b=p.cams['A'],p.cams['B'];self.assertTrue(n.exact_mirror(a,b,(32,32)));b=dict(b,centre_px=[15.,16.]);self.assertFalse(n.exact_mirror(a,b,(32,32)))
    def test_source_ray_not_target(self):
        r=n.ray(n.Packet(self.root),'A',15,15);self.assertIsNone(r['target_depth']);self.assertEqual(r['source_visible_depth'],.25);self.assertFalse(r['authorized'])
    def test_missing_depth_null(self):
        create_packet(self.root,'missing');r=n.ray(n.Packet(self.root),'A',15,15);self.assertEqual(r['diagnostic'],'provisional_missing');self.assertIsNone(r['source_visible_depth']);self.assertIsNone(r['target_depth'])
    def test_precision_no_edit(self):
        h=n.digest(self.root/'inputs/subject.glb');r=n.precision(n.Packet(self.root),True)
        self.assertEqual(h,n.digest(self.root/'inputs/subject.glb'));self.assertEqual(r['raw_topology']['boundary'],0);self.assertFalse(r['authorized']);self.assertEqual(len(r['quantization_sweep']),4)
    def test_receipt(self):
        self.cli('crop','A','3','3','29','29');p=self.root/'session';r=json.loads((p/'receipt-01.json').read_text())
        self.assertEqual(r['status'],'complete');self.assertEqual(len(r['outputs']),2)
        for x in r['outputs']:self.assertEqual(n.digest(p/x['name']),x['sha256'])
    def test_bad_crop_charged(self):
        with self.assertRaises(ValueError): self.cli('crop','A','0','0','33','32')
        self.assertEqual(json.loads((self.root/'session/receipt-01.json').read_text())['status'],'failed')
    def test_budget(self):
        for i in range(n.BUDGET):self.cli('ray','A','15','15')
        with self.assertRaises(ValueError):self.cli('ray','A','15','15')
        self.assertEqual(len(list((self.root/'session').glob('receipt-*.json'))),n.BUDGET)
    def test_lock(self):
        (self.root/'session/.lock').write_text('')
        with self.assertRaises(ValueError):self.cli('ray','A','15','15')
    def test_no_path_escape(self):
        p=n.Packet(self.root)
        with self.assertRaises(ValueError):p.path('../packet.json')
    def test_findings_not_preinstalled(self):
        self.assertFalse((self.root/'session/operator-report.json').exists())
if __name__=='__main__':unittest.main()
