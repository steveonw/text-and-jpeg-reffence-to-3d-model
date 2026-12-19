import copy,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kit'))
from negative_space_ns11 import load,sha
from negative_space_ns12 import digest,canonical
from negative_space_ns17 import Source,analyze,verify,clip,polygon_area,_sat_cells,validate_spec
from negative_space_ns17_trial import fixture,level_score,orientation_score,first_depths,request_range,range_overlay,oracle_points,grid_points
from negative_space_ns17_cli import main

class NS17(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.cache={}
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def case(self,name):
        if name not in self.cache:
            raw,ps,v,f=fixture(name,1701);p=self.root/(name+'.glb');p.write_bytes(raw)
            s=Source(load(p));r=analyze(s,ps[0]);self.cache[name]=(p,s,ps,r,v,f)
        return self.cache[name]
    def test_01_read_only(self):
        p,s,ps,r,*_=self.case('slanted_box')
        self.assertEqual(sha(p.read_bytes()),r['source_sha256']);self.assertFalse(r['authorized']);self.assertFalse(r['mesh_edit']);self.assertFalse(r['physical_evidence'])
    def test_02_nested(self):
        *_,r,v,f=self.case('slanted_box');self.assertEqual([(l['n'],l['h']) for l in r['levels']],[(6,1),(12,.5)])
    def test_03_guard(self):
        p,s,ps,r,*_=self.case('slanted_box')
        for l in r['levels']:
            q=level_score(s.s,r,l);self.assertGreater(q['naive_mixed'],0);self.assertEqual(q['guarded_mixed'],0);self.assertEqual(q['guarded_oracle_unknown'],0)
    def test_04_curve(self):
        p,s,ps,r,*_=self.case('curved_ellipsoid');self.assertTrue(s.valid);self.assertTrue(r['cross_scale']['stable'])
        self.assertEqual(level_score(s.s,r,r['levels'][1])['guarded_center_wrong'],0)
    def test_05_thin_wall(self):
        p,s,ps,r,*_=self.case('thin_wall');l=r['levels'][1]
        self.assertEqual(l['state'][np.ravel_multi_index((6,6,6),(12,)*3)],-1)
    def test_06_narrow_gap(self):
        p,s,ps,r,*_=self.case('narrow_gap');l=r['levels'][1]
        self.assertEqual(l['state'][np.ravel_multi_index((6,6,6),(12,)*3)],-1)
    def test_07_wide_gap(self):
        p,s,ps,r,*_=self.case('wide_gap');l=r['levels'][1]
        self.assertEqual(l['state'][np.ravel_multi_index((6,6,6),(12,)*3)],0)
    def test_08_roi_depth(self):
        p,s,ps,r,*_=self.case('interior_crop')
        for l in r['levels']:
            self.assertTrue(all(k==1 for k in l['state']));self.assertFalse(l['band'])
            self.assertTrue(any(abs(e['depth'])>3 for q in l['rays'] for e in q['events']))
    def test_09_open(self):
        p,s,ps,r,*_=self.case('open_mesh');self.assertFalse(s.valid);self.assertTrue(all(k==-1 for l in r['levels'] for k in l['state']))
    def test_10_split(self):
        p,s,ps,r,*_=self.case('split_seam');self.assertFalse(s.valid);self.assertTrue(r['attributes']['split_or_near_coincident_vertices']);self.assertTrue(r['levels'][1]['band'])
    def test_11_pinched(self):
        p,s,ps,r,*_=self.case('pinched_vertex');self.assertFalse(s.valid);self.assertGreater(s.audit['extra_vertex_link_cycles'],0)
    def test_12_protected(self):
        p,s,ps,r,*_=self.case('protected_face');self.assertIn(ps[0]['protected_faces'][0],r['attributes']['protected_faces'])
    def test_13_normal(self):
        p,s,ps,r,*_=self.case('authored_normal');self.assertTrue(r['attributes']['authored_or_non_area_normals'])
    def test_14_source_pin(self):
        p,s,ps,r,*_=self.case('slanted_box')
        with self.assertRaises(ValueError):validate_spec(s.s,ps[0]|dict(source_sha256='0'*64))
    def test_15_frame(self):
        p,s,ps,r,*_=self.case('slanted_box')
        with self.assertRaises(ValueError):validate_spec(s.s,ps[0]|dict(basis=[[1,0,0],[0,2,0],[0,0,1]]))
    def test_16_bound(self):
        p,s,ps,r,*_=self.case('slanted_box')
        with self.assertRaises(ValueError):validate_spec(s.s,ps[0]|dict(n=9))
    def test_17_pitch(self):
        p,s,ps,r,*_=self.case('slanted_box')
        with self.assertRaises(ValueError):validate_spec(s.s,ps[0]|dict(pitch=0))
    def test_18_source_ids(self):
        p,s,ps,r,*_=self.case('slanted_box');q=r['cross_scale']
        self.assertTrue(q['mapped_parents']);self.assertFalse(q['face_id_mismatch']);self.assertFalse(q['band_mismatch']);self.assertFalse(q['area_mismatch'])
    def test_19_clip(self):
        t=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        w=clip(t,np.zeros(3),np.ones(3));self.assertTrue(np.allclose(w.sum(1),1))
        self.assertAlmostEqual(polygon_area(w@t),1.,places=6)
    def test_20_sat(self):
        t=np.array([[.5,0,0],[.5,1,0],[.5,0,1]])
        self.assertEqual(_sat_cells(t,np.array([[0,0,0],[-1,0,0]]),.5).tolist(),[True,False])
    def test_21_coplanar_contact(self):
        p,s,ps,r,*_=self.case('aligned_contact')
        self.assertTrue(r['levels'][1]['band']);self.assertTrue(all(r['levels'][1]['state'][q['cell']]==-1 for q in r['levels'][1]['band']))
    def test_22_orientation(self):
        p,s,ps,r,*_=self.case('slanted_box');q=orientation_score(s.s,[r,analyze(s,ps[1])]);self.assertEqual(q['opposite'],0);self.assertGreater(q['both_known'],0)
    def test_23_tamper(self):
        p,s,ps,r,*_=self.case('slanted_box');bad=copy.deepcopy(r);bad['levels'][0]['state'][0]=99
        with self.assertRaises(ValueError):verify(s,ps[0],bad,r['sha256'])
    def test_24_external_pin(self):
        p,s,ps,r,*_=self.case('slanted_box')
        with self.assertRaises(ValueError):verify(s,ps[0],r,'0'*64)
    def test_25_cli(self):
        p,s,ps,r,*_=self.case('slanted_box');spec=self.root/'spec.json';out=self.root/'out.json';spec.write_bytes(canonical(ps[0]))
        args=['--mesh',str(p),'--spec',str(spec),'--expected-source',s.s.source_sha256]
        main(['inspect',*args,'--out',str(out)])
        self.assertEqual(out.read_bytes(),canonical(r)+b'\n')
        main(['verify',*args,'--receipt',str(out),'--expected-receipt',r['sha256']])
        with self.assertRaises(FileExistsError):main(['inspect',*args,'--out',str(out)])
    def range(self,name,mode):
        p,s,ps,r,v,f=self.case(name);q=request_range(r)
        val=first_depths(v,f,q['spec'],q['n'])
        _,_,fv,ff=fixture('extra_bridge',1701);false=first_depths(fv,ff,q['spec'],q['n'])
        blocks=[]
        for label in ('B','C'):
            src=false if mode=='shared' or (mode=='one' and label=='B') else val
            rows=[dict(x,state='empty' if x['first'] is None else 'hit') for x in src]
            if mode=='missing' and label=='C':rows=[dict(x,state='missing',first=None) for x in rows]
            blocks.append(dict(family=label,rows=rows))
        return r,q,dict(request=digest(q),blocks=blocks)
    def test_26_honest_range(self):
        r,q,res=self.range('extra_bridge','honest');o=range_overlay(r,q,res);self.assertTrue(o['crossed_empty_point_ids']);self.assertFalse(o['authorized'])
    def test_27_missing_range(self):
        self.assertFalse(range_overlay(*self.range('extra_bridge','missing'))['crossed_empty_point_ids'])
    def test_28_one_false(self):
        self.assertFalse(range_overlay(*self.range('intended_bridge','one'))['crossed_empty_point_ids'])
    def test_29_shared_false(self):
        self.assertTrue(range_overlay(*self.range('intended_bridge','shared'))['crossed_empty_point_ids'])
    def test_30_range_inventory(self):
        r,q,res=self.range('extra_bridge','honest');res['blocks'][0]['rows'].pop()
        with self.assertRaises(ValueError):range_overlay(r,q,res)
    def test_31_range_bad_value(self):
        r,q,res=self.range('extra_bridge','honest');res['blocks'][0]['rows'][0]['first']=float('nan')
        with self.assertRaises(ValueError):range_overlay(r,q,res)
    def test_32_hidden_cavity(self):
        a=self.case('hidden_target_cavity');b=self.case('hidden_target_solid')
        self.assertEqual(a[3],b[3]);q=request_range(a[3])
        self.assertEqual(first_depths(a[4],a[5],q['spec'],q['n']),first_depths(b[4],b[5],q['spec'],q['n']))
    def test_33_invalid_correspondence(self):
        p,s,ps,r,*_=self.case('split_seam');q=level_score(s.s,r,r['levels'][1]);self.assertGreater(q['clipped_cells'],0);self.assertEqual(q['guarded_known'],0)
    def test_34_axis_agreement(self):
        p,s,ps,r,*_=self.case('slanted_box')
        for l in r['levels']:
            st=np.asarray(l['state']);a=np.asarray(l['axes']);self.assertTrue(np.all(a[:,st>=0]==st[st>=0]))
